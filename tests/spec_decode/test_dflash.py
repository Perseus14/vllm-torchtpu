# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch
import torch._dynamo
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.token_padding import TokenPaddingState
from vllm_torchtpu.platforms.tpu_platform import _get_token_paddings
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID
from vllm_torchtpu.spec_decode import dflash as dflash_module
from vllm_torchtpu.spec_decode import utils as spec_decode_utils
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.eagle3 import DraftChunkInputs


def _make_proposer(
    draft_tp: int | None = 1,
    target_tp: int = 1,
    target_layer_ids: list[int] | None = None,
) -> DFlashProposer:
    hf_config_mock = mock.MagicMock()
    hf_config_mock.to_dict.return_value = {
        "dflash_config": {
            "mask_token_id": 0,
            "target_layer_ids": [1, 2]
            if target_layer_ids is None
            else target_layer_ids,
        }
    }

    speculative_config = SimpleNamespace(
        num_speculative_tokens=4,
        draft_tensor_parallel_size=draft_tp,
        draft_model_config=SimpleNamespace(hf_config=hf_config_mock),
    )
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        model_config=SimpleNamespace(max_model_len=2048),
        compilation_config=SimpleNamespace(
            static_forward_context={
                "model.layers.0.self_attn": mock.MagicMock(),
                "model.layers.1.self_attn": mock.MagicMock(),
            },
            fast_moe_cold_start=False,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=target_tp,
            is_moe_model=False,
            use_sequence_parallel_moe=False,
        ),
    )
    runner = mock.MagicMock()
    runner.device = torch.device("cpu")
    return DFlashProposer(runner=runner, vllm_config=vllm_config)


def _make_vocab_models():
    target_embed = torch.nn.Embedding(3, 2)
    target_embed.org_vocab_size = 3
    draft_embed = torch.nn.Embedding(3, 2)
    draft_embed.org_vocab_size = 3
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=target_embed),
        lm_head=torch.nn.Linear(2, 3, bias=False),
        set_aux_hidden_state_layers=lambda _: None,
    )
    draft = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=draft_embed, layers=[]),
        lm_head=torch.nn.Linear(2, 3, bias=False),
        get_draft_attn_causal=lambda: [],
        logits_processor=SimpleNamespace(_gather_logits=lambda logits: logits.clone()),
        has_own_embed_tokens=False,
        has_own_lm_head=False,
    )
    return draft, target


def _fake_gather_sharded_weight(module):
    weight = module.weight.detach().clone()
    return weight, weight.shape[0], weight.shape[1], weight.device


@pytest.mark.parametrize("draft_tp,target_tp", [(1, 1), (1, 8), (8, 8)])
def test_load_model_vocab_weights_follow_tp_layout(draft_tp, target_tp, monkeypatch):
    proposer = _make_proposer(draft_tp=draft_tp, target_tp=target_tp)
    draft, target = _make_vocab_models()

    def load_draft_model():
        proposer.draft_model = draft

    proposer._load_draft_model = load_draft_model
    monkeypatch.setattr(
        spec_decode_utils, "gather_sharded_weight", _fake_gather_sharded_weight
    )

    with mock.patch(
        "vllm_torchtpu.spec_decode.dflash.get_layers_from_vllm_config", return_value={}
    ):
        proposer.load_model(target)

    if draft_tp == target_tp:
        assert draft.model.embed_tokens is target.model.embed_tokens
        assert draft.lm_head is target.lm_head
    else:
        assert draft.model.embed_tokens is not target.model.embed_tokens
        assert torch.equal(
            draft.model.embed_tokens.weight, target.model.embed_tokens.weight
        )
        assert draft.lm_head is not target.lm_head
        assert torch.equal(draft.lm_head.weight, target.lm_head.weight)


@pytest.mark.parametrize(
    "draft_tp, target_tp, draft_filter",
    [
        (1, 8, False),
        (8, 8, True),
        (1, 1, True),
    ],
)
def test_replicated_draft_load_disables_ep_weight_filter(
    monkeypatch, draft_tp, target_tp, draft_filter
):
    """A draft replicated below target TP (draft_tp=1, target_tp>1) forces tp=1
    while parallel_config stays at target TP, so loading must disable
    enable_ep_weight_filter on the active draft config without mutating the
    target config. Sharded drafts and target_tp=1 drafts keep the filter."""
    proposer = _make_proposer(draft_tp=draft_tp, target_tp=target_tp)
    proposer.vllm_config.parallel_config.enable_ep_weight_filter = True
    proposer.vllm_config.load_config = object()
    active_config = [None]
    observed = {}

    @contextlib.contextmanager
    def _fake_set_current_vllm_config(cfg):
        prev = active_config[0]
        active_config[0] = cfg
        try:
            yield
        finally:
            active_config[0] = prev

    class _Loader:
        def load_model(self, *, vllm_config, model_config):
            observed["current_vllm_config"] = active_config[0]
            observed["arg_vllm_config"] = vllm_config
            return object()

    monkeypatch.setattr(dflash_module, "get_model_loader", lambda _cfg: _Loader())
    monkeypatch.setattr(
        dflash_module, "set_model_tag", lambda _tag: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        dflash_module, "set_current_vllm_config", _fake_set_current_vllm_config
    )
    monkeypatch.setattr(
        dflash_module,
        "set_vllm_model_wrapper_context",
        lambda **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        dflash_module, "_force_draft_tp1", lambda: contextlib.nullcontext()
    )

    proposer._load_draft_model()

    # Both model loaders read enable_ep_weight_filter via get_current_vllm_config().
    assert observed["current_vllm_config"] is not None
    assert observed["current_vllm_config"] is observed["arg_vllm_config"]
    assert (
        observed["current_vllm_config"].parallel_config.enable_ep_weight_filter
        is draft_filter
    )
    assert proposer.vllm_config.parallel_config.enable_ep_weight_filter is True


@pytest.mark.parametrize(
    "draft_kv_dtype, expected_cache_dtype",
    [
        ("bfloat16", "bfloat16"),
        ("auto", "auto"),
        (None, "fp8"),
    ],
)
def test_load_draft_model_overrides_kv_cache_dtype(
    monkeypatch, draft_kv_dtype, expected_cache_dtype
):
    """speculative_config.kv_cache_dtype overrides cache_dtype only for the draft."""
    proposer = _make_proposer(draft_tp=8, target_tp=8)
    proposer.vllm_config.cache_config = SimpleNamespace(cache_dtype="fp8")
    proposer.vllm_config.load_config = object()
    proposer.speculative_config.kv_cache_dtype = draft_kv_dtype
    observed = {}

    @contextlib.contextmanager
    def _fake_set_current_vllm_config(cfg):
        observed["current_cfg"] = cfg
        yield

    class _Loader:
        def load_model(self, *, vllm_config, model_config):
            observed["arg_cfg"] = vllm_config
            return object()

    monkeypatch.setattr(dflash_module, "get_model_loader", lambda _cfg: _Loader())
    monkeypatch.setattr(
        dflash_module, "set_model_tag", lambda _tag: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        dflash_module, "set_current_vllm_config", _fake_set_current_vllm_config
    )
    monkeypatch.setattr(
        dflash_module,
        "set_vllm_model_wrapper_context",
        lambda **_kw: contextlib.nullcontext(),
    )

    proposer._load_draft_model()

    assert observed["arg_cfg"] is observed["current_cfg"]
    assert observed["arg_cfg"].cache_config.cache_dtype == expected_cache_dtype
    assert proposer.vllm_config.cache_config.cache_dtype == "fp8"


def test_load_model_warns_when_dspark_uses_uncalibrated_fp8_kv_cache(caplog):
    import logging

    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl

    proposer = _make_proposer(draft_tp=8, target_tp=8)
    proposer.speculative_config.method = "dspark"
    proposer.vllm_config.cache_config = SimpleNamespace(cache_dtype="fp8")
    proposer.speculative_config.kv_cache_dtype = None

    attn_impl = object.__new__(PallasAttentionBackendImpl)
    attn_impl.kv_cache_quantized_dtype = torch.float8_e4m3fn
    attn_impl.initialize_kernel = lambda _obj: None
    attn_obj = SimpleNamespace(impl=attn_impl, _v_scale_float=1.0)
    draft_layer = SimpleNamespace(self_attn=SimpleNamespace(attn=attn_obj))
    draft_embed = torch.nn.Embedding(3, 2)
    draft_embed.org_vocab_size = 3
    target_embed = torch.nn.Embedding(3, 2)
    target_embed.org_vocab_size = 3
    draft = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=draft_embed, layers=[draft_layer]),
        lm_head=torch.nn.Linear(2, 3, bias=False),
        get_draft_attn_causal=lambda: [True],
    )
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=target_embed),
        lm_head=torch.nn.Linear(2, 3, bias=False),
        set_aux_hidden_state_layers=lambda _: None,
    )
    proposer._load_draft_model = lambda: setattr(proposer, "draft_model", draft)

    with (
        caplog.at_level(logging.WARNING),
        mock.patch(
            "vllm_torchtpu.spec_decode.dflash.get_layers_from_vllm_config",
            return_value={},
        ),
        mock.patch(
            "vllm_torchtpu.spec_decode.dflash.set_vllm_model_wrapper_context",
            return_value=contextlib.nullcontext(),
        ),
    ):
        proposer.load_model(target)

    assert any("uncalibrated v_scale=1.0" in rec.message for rec in caplog.records)


def test_propose_empty_batch():
    proposer = _make_proposer(draft_tp=1)
    proposer.runner = SimpleNamespace(input_batch=SimpleNamespace(num_reqs=0))
    assert proposer.propose([], [], None, None) == []


def _make_precompile_proposer(
    num_tokens_paddings: list[int], num_reqs_max_model_len: int
) -> DFlashProposer:
    """A K=7 (block_size 8) proposer whose precompile records the shapes."""
    proposer = _make_proposer(draft_tp=8, target_tp=8)
    proposer.speculative_config.num_speculative_tokens = 7
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(
            context_proj=SimpleNamespace(weight=torch.empty((1, 32))),
            embed_tokens=SimpleNamespace(weight=torch.empty((1, 1))),
        )
    )
    proposer.runner = SimpleNamespace(
        num_reqs_max_model_len=num_reqs_max_model_len,
        num_reqs_most_model_len=None,
        most_model_len=None,
        max_num_blocks_per_req=4,
        num_tokens_paddings=num_tokens_paddings,
        _precompile_timed=mock.MagicMock(
            return_value=mock.MagicMock(
                __enter__=mock.MagicMock(return_value=None),
                __exit__=mock.MagicMock(return_value=False),
            )
        ),
    )
    proposer._dummy_precompute_and_update_kv_cache = mock.MagicMock()
    proposer._dummy_draft_forward = mock.MagicMock()
    return proposer


def _precompiled_sizes(proposer: DFlashProposer) -> tuple[list[int], list[int]]:
    """(KV-update sizes, draft-forward sizes) precompile warmed."""
    return (
        [
            call.kwargs["num_tokens"]
            for call in proposer._dummy_precompute_and_update_kv_cache.call_args_list
        ],
        [
            call.kwargs["num_tokens"]
            for call in proposer._dummy_draft_forward.call_args_list
        ],
    )


def test_precompile_skips_sub_block_draft_forward():
    proposer = _make_precompile_proposer([1, 8, 16, 512], num_reqs_max_model_len=8)

    proposer.precompile()

    kv_sizes, draft_sizes = _precompiled_sizes(proposer)
    assert kv_sizes == [1, 8, 16, 512]
    # 1 is skipped (sub-block); 512 stays: _get_padded_len rounds the
    # 8-req * 8-token upper bound (64) up to the next runner bucket.
    assert draft_sizes == [8, 16, 512]


@pytest.mark.parametrize(
    ("num_tokens_paddings", "num_reqs_max_model_len", "draft_paddings"),
    [
        # A full chunk fits the target's buckets: nothing is added.
        ([16, 32, 64], 4, [16, 32, 64]),
        # 16 reqs * 8 tokens outgrows the largest target bucket.
        ([16, 32, 64], 16, [16, 32, 64, 128]),
        # Doubling stops at the bound, as the target's buckets stop at the
        # token budget.
        ([16, 32, 40], 7, [16, 32, 40, 56]),
        ([16, 32], 32, [16, 32, 64, 128, 256]),
    ],
)
def test_draft_buckets_cover_a_full_chunk(
    num_tokens_paddings, num_reqs_max_model_len, draft_paddings
):
    proposer = _make_precompile_proposer(num_tokens_paddings, num_reqs_max_model_len)

    assert proposer._draft_token_paddings() == draft_paddings
    with pytest.raises(RuntimeError, match="exceeds the largest draft bucket"):
        proposer._get_padded_len(draft_paddings[-1] + 1)


def test_precompile_warms_draft_only_buckets():
    proposer = _make_precompile_proposer([16, 32, 64], num_reqs_max_model_len=16)

    proposer.precompile()

    kv_sizes, draft_sizes = _precompiled_sizes(proposer)
    # The KV-update pass runs at the target's bucket; only the draft forward
    # runs at the draft-only bucket past it.
    assert kv_sizes == [16, 32, 64]
    assert draft_sizes == [16, 32, 64, 128]


@pytest.mark.parametrize(
    ("num_tokens_paddings", "num_reqs_max_model_len", "buckets"),
    [
        # The sub-block bucket drops out; a full chunk rounds up to 512.
        ([1, 8, 16, 512], 8, [8, 16, 512]),
        # The draft-only bucket past the largest target bucket stays.
        ([16, 32, 64], 16, [16, 32, 64, 128]),
    ],
)
def test_draft_forward_buckets_are_the_ones_precompile_warms(
    num_tokens_paddings, num_reqs_max_model_len, buckets
):
    proposer = _make_precompile_proposer(num_tokens_paddings, num_reqs_max_model_len)

    assert proposer.draft_forward_buckets() == buckets
    proposer.precompile()
    _, draft_sizes = _precompiled_sizes(proposer)
    assert draft_sizes == buckets


def test_profile_draft_ms_keeps_the_faster_run(monkeypatch):
    proposer = _make_precompile_proposer([16, 32, 64], num_reqs_max_model_len=4)
    draft_forward = mock.MagicMock()
    proposer._dummy_draft_forward = draft_forward
    # A 10 ms run that compiles, then a 4 ms one.
    clock = iter([0.0, 0.010, 1.0, 1.004])
    monkeypatch.setattr(
        dflash_module, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )

    assert proposer.profile_draft_ms(32) == pytest.approx(4.0)
    calls = draft_forward.call_args_list
    assert [(c.args, c.kwargs) for c in calls] == [
        ((32,), {"use_max_model_len": True, "sync": True})
    ] * 2


# Matches _make_precompile_proposer (K=7, block_size 8).
NUM_SPEC_TOKENS = 7


def _spec_config(method: str) -> SpeculativeConfig:
    """A real SpeculativeConfig for ``method`` without loading a drafter."""
    spec = SpeculativeConfig(
        model="ngram",
        num_speculative_tokens=NUM_SPEC_TOKENS,
        prompt_lookup_max=3,
        prompt_lookup_min=1,
    )
    spec.method = method
    spec.parallel_drafting = True
    return spec


def _build_scheduler(max_num_batched_tokens: int, method: str) -> Scheduler:
    kv_block_size = 16
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
        model_config=ModelConfig(
            model="facebook/opt-125m", dtype="float16", seed=42, max_model_len=2048
        ),
        cache_config=CacheConfig(
            block_size=kv_block_size,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=False,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
    )
    num_blocks = 32
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer0"],
                FullAttentionSpec(
                    block_size=kv_block_size,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float16,
                ),
            )
        ],
    )
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=kv_block_size,
    )
    # Scheduler.schedule() reads the drafting slots from the config every step.
    scheduler.vllm_config.speculative_config = _spec_config(method)
    return scheduler


def _add_request(scheduler: Scheduler, request_id: str, num_prompt_tokens: int):
    params = SamplingParams(max_tokens=8, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    scheduler.add_request(
        Request(request_id, list(range(num_prompt_tokens)), params, None)
    )


@pytest.mark.parametrize(
    ("method", "expected_prefill"),
    [
        # TPU block drafter: vLLM charges it no drafting slots.
        ("dspark", 40),
        # A draft model has no TPU block drafter and keeps vLLM's one-slot
        # charge for its unsliced input token.
        ("draft_model", 40 - 1),
    ],
)
def test_tpu_block_drafter_slots_go_to_prefill(method, expected_prefill):
    scheduler = _build_scheduler(max_num_batched_tokens=40, method=method)
    _add_request(scheduler, "prefill", 96)

    assert scheduler.schedule().num_scheduled_tokens == {"prefill": expected_prefill}


def test_uncharged_draft_stays_in_precompiled_buckets():
    """Without the charge a step's draft outgrows the token budget.

    Each scheduled request drafts a full block however few tokens it was
    scheduled, so short requests plus one cut off by the budget draft more
    tokens than max_num_batched_tokens. DFlash must still pad that draft to a
    bucket precompile warmed.
    """
    budget = 40
    scheduler = _build_scheduler(max_num_batched_tokens=budget, method="dflash")
    for i in range(6):
        _add_request(scheduler, f"short{i}", 5)
    _add_request(scheduler, "long", 96)

    scheduled = scheduler.schedule().num_scheduled_tokens
    # The budget ends partway through "long".
    assert scheduled["long"] == budget - 6 * 5
    proposer = _make_precompile_proposer(
        _get_token_paddings(16, budget),
        num_reqs_max_model_len=scheduler.vllm_config.scheduler_config.max_num_seqs,
    )
    draft_tokens = len(scheduled) * proposer.block_size
    assert draft_tokens > max(proposer.runner.num_tokens_paddings)

    proposer.precompile()

    _, draft_sizes = _precompiled_sizes(proposer)
    assert proposer._get_padded_len(draft_tokens) in draft_sizes


@pytest.mark.tpu_test
@pytest.mark.parametrize("has_upstream_hook", [False, True])
def test_tpu_precompute_context_kv(device, has_upstream_hook):
    # Setup dimension sizes
    L = 2  # layers
    nkv = 2  # KV heads
    hd = 8  # head dim
    target_hidden_size = 32
    num_ctx = 3  # token count

    proposer = _make_proposer(draft_tp=1)

    # Create random hidden states and positions
    hidden_states = torch.randn(
        (num_ctx, target_hidden_size), dtype=torch.float32, device=device
    )
    positions = torch.tensor([10, 11, 12], dtype=torch.int32, device=device)

    # Create draft model mock
    self_model = mock.MagicMock()

    # Initialize fused weight matrix
    fused_weight = torch.randn(
        (L * 2 * nkv * hd, target_hidden_size), dtype=torch.float32, device=device
    )
    self_model._fused_kv_weight = fused_weight
    del self_model.fc
    del self_model.hidden_norm
    self_model._fused_kv_bias = None

    # Split the fused weight to mock individual layers eagerly
    # all_kv shape: [num_ctx, L, 2, nkv, hd]
    # Weight shape: [L, 2, nkv, hd, target_hidden_size]
    weight_structured = fused_weight.view(L, 2, nkv, hd, target_hidden_size)

    # Define layers and their proj weights
    layers = []
    for i in range(L):
        layer = mock.MagicMock()
        layer.self_attn.head_dim = hd
        layer.self_attn.num_kv_heads = nkv
        layer.self_attn.num_heads = nkv
        del layer.self_attn.k_norm

        # Extract individual weights for assertion comparison
        k_w = weight_structured[i, 0].reshape(nkv * hd, target_hidden_size)
        v_w = weight_structured[i, 1].reshape(nkv * hd, target_hidden_size)

        layer.self_attn.k_proj = torch.nn.Linear(
            target_hidden_size, nkv * hd, bias=False
        ).to(device)
        layer.self_attn.k_proj.weight.data.copy_(k_w)

        layer.self_attn.v_proj = torch.nn.Linear(
            target_hidden_size, nkv * hd, bias=False
        ).to(device)
        layer.self_attn.v_proj.weight.data.copy_(v_w)

        layers.append(layer)

    self_model.layers = layers

    # Mock rotary_emb: adds positions to keys (or query-only arg when keys_flat is None)
    def mock_rotary_emb(positions_rep, dummy_q, keys_flat):
        # positions_rep has shape [L * num_ctx]
        if keys_flat is None:
            roped = dummy_q + positions_rep.view(-1, 1, 1).to(dummy_q.dtype)
            return roped, None
        roped_k = keys_flat + positions_rep.view(-1, 1, 1).to(keys_flat.dtype)
        return dummy_q, roped_k

    self_model.layers[0].self_attn.rotary_emb = mock_rotary_emb

    proposer.draft_model = SimpleNamespace(model=self_model)
    upstream_hook = mock.Mock(
        side_effect=AssertionError("The upstream context-KV hook must not run on TPU")
    )
    if has_upstream_hook:
        proposer.draft_model.precompute_and_store_context_kv = upstream_hook

    # Initialize mock forward implementations on the layers to record outputs
    for layer in layers:
        layer.self_attn.attn.impl = mock.MagicMock()
        layer.self_attn.attn.impl.forward = mock.MagicMock(
            side_effect=lambda **kwargs: kwargs["key"]
        )

    # 1. Run compiled/batched math eagerly inside test suite
    fn_eager = torch._dynamo.disable(DFlashProposer._tpu_precompute_and_update_kv_cache)
    dummy_md = mock.MagicMock()
    fn_eager(proposer, hidden_states, positions, tuple([dummy_md] * L))
    upstream_hook.assert_not_called()

    # Extract roped keys and values from the mocked layer forward calls
    roped_k_list = []
    all_v_list = []
    for layer in layers:
        call_kwargs = layer.self_attn.attn.impl.forward.call_args[1]
        roped_k_list.append(call_kwargs["key"])
        all_v_list.append(call_kwargs["value"])
    roped_k_all = torch.stack(roped_k_list, dim=0)
    all_v = torch.stack(all_v_list, dim=0)

    # 2. Compute expected values layer-by-layer eagerly
    expected_ks = []
    expected_vs = []

    for i in range(L):
        layer = self_model.layers[i]
        # Project target hidden to layer keys and values
        k_proj_out = layer.self_attn.k_proj(hidden_states).view(num_ctx, nkv, hd)
        v_proj_out = layer.self_attn.v_proj(hidden_states).view(num_ctx, nkv, hd)

        # Apply RoPE layer-by-layer
        dummy_q_i = torch.zeros_like(k_proj_out)
        _, k_roped_i = mock_rotary_emb(positions, dummy_q_i, k_proj_out)

        expected_ks.append(k_roped_i)
        expected_vs.append(v_proj_out)

    expected_k_all = torch.stack(expected_ks, dim=0)
    expected_v_all = torch.stack(expected_vs, dim=0)

    # 3. Assert exact equality
    assert torch.allclose(roped_k_all, expected_k_all, atol=1e-5)
    assert torch.allclose(all_v, expected_v_all, atol=1e-5)


@pytest.mark.tpu_test
def test_tpu_precompute_context_kv_uses_explicit_tpu_hook(device):
    proposer = _make_proposer(draft_tp=1)
    hidden_states = torch.randn(3, 32, device=device)
    positions = torch.arange(3, device=device)
    metadata = (SimpleNamespace(),)
    expected = torch.randn(3, 16, device=device)
    tpu_hook = mock.Mock(return_value=expected)
    upstream_hook = mock.Mock(
        side_effect=AssertionError("The upstream context-KV hook must not run on TPU")
    )
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(),
        tpu_precompute_and_store_context_kv=tpu_hook,
        precompute_and_store_context_kv=upstream_hook,
    )

    fn_eager = torch._dynamo.disable(DFlashProposer._tpu_precompute_and_update_kv_cache)
    result = fn_eager(proposer, hidden_states, positions, metadata)

    assert result is expected
    tpu_hook.assert_called_once_with(hidden_states, positions, metadata)
    upstream_hook.assert_not_called()


def _make_chunk(
    num_reqs,
    start_index,
    device,
    query_start_loc_np,
    position_ids,
    aux_hidden_states=None,
    seq_lens=None,
):
    query_start_loc = (
        torch.from_numpy(query_start_loc_np).to(device)
        if query_start_loc_np is not None
        else None
    )

    if aux_hidden_states is None:
        num_tokens = max(1, int(position_ids.shape[-1]))
        aux_hidden_states = [
            torch.zeros((num_tokens, 32), dtype=torch.float32, device=device)
        ]

    return DraftChunkInputs(
        input_ids=None,
        position_ids=position_ids,
        query_start_loc_np=query_start_loc_np,
        attn_ctx=SimpleNamespace(
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            use_max_model_len=True,
            position_ids_override=None,
            # [decode_end, prefill_end, num_reqs]: the compiled input builders
            # read the live request count from its last entry on device.
            request_distribution=torch.tensor(
                [0, 0, num_reqs], dtype=torch.int32, device=device
            ),
        ),
        start_index=start_index,
        num_reqs=num_reqs,
        aux_hidden_states=aux_hidden_states,
        attn_metadata={
            "dummy_layer": SimpleNamespace(
                block_tables=torch.ones(10, dtype=torch.int32, device=device),
                seq_lens=seq_lens,
            )
        },
    )


@pytest.mark.tpu_test
def test_prepare_dflash_inputs(device):
    proposer = _make_proposer(draft_tp=1)
    K = 3
    proposer.speculative_config.num_speculative_tokens = K
    proposer.runner = SimpleNamespace(
        device=device,
        num_tokens_paddings=[8, 16, 32],
        max_num_reqs=8,
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=None,
        _dp_lockstep_enabled=lambda: False,
    )
    chunk = _make_chunk(
        num_reqs=2,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 3, 5], dtype=np.int32),
        position_ids=torch.tensor(
            [10, 11, 12, 40, 41, 0, 0, 0], dtype=torch.int32, device=device
        ),
    )

    next_tokens_device = torch.tensor(
        [[101, 102, 103, -1], [201, 202, -1, -1]], dtype=torch.int32, device=device
    )

    input_ids, position_ids, seq_lens = proposer._prepare_dflash_inputs(
        chunk, next_tokens_device=next_tokens_device
    )

    assert input_ids.shape == (8,)
    assert position_ids.shape == (8,)
    assert torch.equal(
        input_ids,
        torch.tensor([103, 0, 0, 0, 202, 0, 0, 0], dtype=torch.int32, device=device),
    )
    assert torch.equal(
        position_ids,
        torch.tensor(
            [13, 14, 15, 16, 42, 43, 44, 45], dtype=torch.int32, device=device
        ),
    )


def test_missing_target_layer_ids():
    with pytest.raises(ValueError, match="target layer ids"):
        _make_proposer(target_layer_ids=[])


def test_update_draft_kv_cache_from_target_unit():
    device = torch.device("cpu")
    proposer = _make_proposer(draft_tp=1)
    proposer._tpu_precompute_and_update_kv_cache = mock.MagicMock(
        return_value=(None, [])
    )

    slot_mapping = torch.zeros(8, dtype=torch.int32, device=device)
    proposer._compute_slot_mapping = mock.MagicMock(return_value=slot_mapping)
    proposer._draft_attn_layer_names = {"dummy_layer"}
    proposer.runner = SimpleNamespace(
        device=device,
        kv_caches=[torch.zeros((1, 8, 2, 2, 16), dtype=torch.float32, device=device)],
        block_size=8,
        num_tokens_paddings=[8, 16, 32],
        mesh=None,
        _dp_lockstep_enabled=lambda: False,
    )

    draft_model = mock.MagicMock()
    layer_mock1 = mock.MagicMock()
    layer_mock1.self_attn.attn.impl = mock.MagicMock()
    layer_mock2 = mock.MagicMock()
    layer_mock2.self_attn.attn.impl = mock.MagicMock()
    # Draft layers resolve their metadata by name; an unnamed layer is an
    # error, not a cue to borrow another group's block table.
    layer_mock1.self_attn.attn.layer_name = "dummy_layer"
    layer_mock2.self_attn.attn.layer_name = "dummy_layer"
    draft_model.model.layers = [layer_mock1, layer_mock2]
    proposer.draft_model = draft_model
    proposer.num_target_layers = 2

    chunk = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 3]),
        position_ids=torch.zeros(3),
        aux_hidden_states=[torch.zeros((3, 32), dtype=torch.float32, device=device)],
    )

    proposer._update_draft_kv_cache_from_target(chunk)

    proposer._tpu_precompute_and_update_kv_cache.assert_called_once()

    # Empty aux_hidden_states is an invalid DFlash runtime state: fail fast
    # with RuntimeError (rather than IndexError or silently skipping the write
    # / dropping an EP-DP collective).
    proposer._tpu_precompute_and_update_kv_cache.reset_mock()
    empty = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 3]),
        position_ids=torch.zeros(3),
        aux_hidden_states=[],
    )
    with pytest.raises(RuntimeError, match="aux_hidden_states"):
        proposer._update_draft_kv_cache_from_target(empty)
    proposer._tpu_precompute_and_update_kv_cache.assert_not_called()

    # Multi-chunk steps validate every chunk before chunk 0 executes a KV update.
    with pytest.raises(RuntimeError, match="aux_hidden_states"):
        proposer._update_context_kv([chunk, empty])
    proposer._tpu_precompute_and_update_kv_cache.assert_not_called()


@pytest.mark.tpu_test
def test_propose_unit(device):
    proposer = _make_proposer(draft_tp=1)
    K = 3
    proposer.speculative_config.num_speculative_tokens = K
    proposer._draft_attn_layer_names = {"dummy_layer"}
    proposer.runner = SimpleNamespace(
        device=device,
        input_batch=SimpleNamespace(num_reqs=2),
        _attn_metadata_builder_ctx=None,
        max_num_blocks_per_req=2,
        _attn_layer_names={"dummy_layer"},
        build_attention_metadata_for_layers=mock.MagicMock(return_value={}),
        mesh=None,
        _is_async_drafter=True,
        _dp_lockstep_enabled=lambda: False,
        _dp_num_tokens_across_dp=lambda num_tokens: None,
        _dp_step_num_chunks=0,
    )

    chunk = _make_chunk(
        num_reqs=2,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 2, 4]),
        position_ids=torch.zeros(4),
    )
    proposer.draft_chunks = [chunk]

    proposer._prepare_dflash_inputs = mock.MagicMock(
        return_value=(
            torch.zeros(8, dtype=torch.int32, device=device),
            torch.zeros(8, dtype=torch.int32, device=device),
            torch.zeros(2, dtype=torch.int32, device=device),
        )
    )
    proposer._update_draft_kv_cache_from_target = mock.MagicMock()

    logits = torch.zeros((8, 1000), dtype=torch.float32, device=device)
    logits[1, 500] = 100.0
    logits[2, 501] = 100.0
    logits[3, 502] = 100.0
    logits[5, 600] = 100.0
    logits[6, 601] = 100.0
    logits[7, 602] = 100.0

    expected_tokens = torch.tensor([[500, 501, 502], [600, 601, 602]], device=device)
    proposer._dflash_forward_and_sample = mock.MagicMock(
        return_value=(expected_tokens, torch.zeros(8, 32, device=device))
    )

    draft_tokens = proposer.propose(
        sampled_token_ids=[[10], [20]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=np.array([0, 0]),
        scheduler_output=None,
        next_tokens_per_chunk=[torch.zeros((2, 4), dtype=torch.int32, device=device)],
    )

    assert draft_tokens == [[500, 501, 502], [600, 601, 602]]
    proposer._prepare_dflash_inputs.assert_called_once()
    proposer._update_draft_kv_cache_from_target.assert_called_once()
    proposer._dflash_forward_and_sample.assert_called_once()


def _padding_mask_at_draft_forward(proposer, run, num_rows: int) -> list[bool]:
    """Run `run()` with the padding mask left in a target step's state and
    return the mask the draft forward saw."""
    state = TokenPaddingState.create(32, torch.device("cpu"))
    # A target step with 3 real rows of 16: stale for any draft forward.
    state.update(3, 16)
    seen = []

    def _forward(input_ids, positions, block_size):
        seen.append(state.get_local_padding_mask(num_rows).tolist())
        num_reqs = input_ids.shape[0] // block_size
        return torch.zeros((num_reqs, block_size - 1), dtype=torch.int64), None

    proposer._dflash_forward_and_sample = _forward
    token_padding.set_padding_state(state)
    try:
        run()
    finally:
        token_padding.set_padding_state(None)
    assert len(seen) == 1
    return seen[0]


def test_propose_marks_padding_for_draft_rows():
    proposer = _make_proposer(draft_tp=1)
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        input_batch=SimpleNamespace(num_reqs=2),
        mesh=None,
        max_num_reqs=8,
        _dp_lockstep_enabled=lambda: False,
        _dp_num_tokens_across_dp=lambda num_tokens: None,
    )
    proposer.draft_chunks = [
        SimpleNamespace(
            num_reqs=2,
            start_index=0,
            aux_hidden_states=[torch.zeros((2, 32))],
            # The live count reaches the builders as a device scalar.
            attn_ctx=SimpleNamespace(
                request_distribution=torch.tensor([0, 0, 2], dtype=torch.int32)
            ),
        )
    ]
    proposer._update_draft_kv_cache_from_target = mock.MagicMock()
    # 2 requests x block 4 = 8 real draft rows, padded to a 16-row bucket.
    proposer._prepare_dflash_inputs = mock.MagicMock(
        return_value=(
            torch.zeros(16, dtype=torch.int32),
            torch.zeros(16, dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
        )
    )
    proposer._build_draft_attn_metadata = mock.MagicMock(return_value={})

    mask = _padding_mask_at_draft_forward(
        proposer,
        lambda: proposer.propose(
            [], [], None, None, return_device=True, device_seed=[torch.zeros(2)]
        ),
        num_rows=16,
    )

    assert mask == [False] * 8 + [True] * 8


def test_dummy_draft_forward_marks_all_rows_padding(monkeypatch):
    proposer = _make_proposer(draft_tp=1)
    proposer.speculative_config.num_speculative_tokens = 3
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        mesh=None,
        _dp_num_tokens_across_dp=lambda num_tokens: None,
    )
    proposer._build_attn_metadata_for_draft = mock.MagicMock(return_value={})
    monkeypatch.setattr(dflash_module, "synchronize_tensors", lambda *a, **k: None)

    mask = _padding_mask_at_draft_forward(
        proposer,
        lambda: proposer._dummy_draft_forward(
            num_tokens=8, use_max_model_len=True, sync=False
        ),
        num_rows=8,
    )

    assert mask == [True] * 8


def test_dummy_kv_update_names_its_one_request():
    """Row 0 holds every dummy token, so the distribution names one request;
    naming `num_reqs` would point RPA at rows past the ones a small token
    bucket keeps."""
    proposer = _make_proposer(draft_tp=1)
    proposer.vllm_config.model_config.get_hidden_size = lambda: 4
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.empty(1, 1)))
    )

    _, md = proposer._dummy_kv_update_inputs(num_tokens=8, num_reqs=16, num_blocks=4)

    assert md.request_distribution.tolist() == [0, 0, 1]


def test_build_draft_layer_metadata_rejects_an_unresolved_layer():
    """An unnamed draft layer must raise, not borrow another group's metadata.

    `chunk.attn_metadata` is the target's full per-layer dict, so falling back
    to an arbitrary entry can hand a draft layer a mamba group's block table —
    a different block size indexing different blocks. That corrupts the draft
    KV cache silently instead of failing.
    """
    proposer = _make_proposer(draft_tp=1)
    named = mock.MagicMock()
    named.self_attn.attn.layer_name = "dummy_layer"
    unnamed = mock.MagicMock()
    unnamed.self_attn.attn.layer_name = "not_in_the_metadata"
    draft_model = SimpleNamespace(model=SimpleNamespace(layers=[named, unnamed]))
    proposer.draft_model = draft_model

    md = {"dummy_layer": SimpleNamespace(block_tables=None)}

    with pytest.raises(RuntimeError, match="not_in_the_metadata"):
        proposer._build_draft_layer_metadata(md)

    # The resolvable layer on its own comes back in layer order.
    draft_model.model.layers = [named]
    assert proposer._build_draft_layer_metadata(md) == (md["dummy_layer"],)


def test_dp_lockstep_run_dummy_draft():
    proposer = _make_proposer(draft_tp=8, target_tp=8)
    proposer.draft_model = mock.MagicMock()
    proposer.runner = SimpleNamespace(
        _dp_lockstep_enabled=lambda: True,
        _dp_target_bucket=32,
        _dp_step_max_reqs=4,
        num_reqs_max_model_len=8,
    )
    proposer._dp_dummy_kv_update = mock.MagicMock()
    proposer._dp_dummy_forward = mock.MagicMock()

    proposer.run_dp_dummy_draft(num_chunks=2)

    assert proposer._dp_dummy_kv_update.call_count == 2
    assert proposer._dp_dummy_forward.call_count == 2


@pytest.mark.tpu_test
def test_prepare_dflash_inputs_dp_lockstep(device):
    proposer = _make_proposer(draft_tp=8, target_tp=8)
    K = 3
    proposer.speculative_config.num_speculative_tokens = K
    proposer.runner = SimpleNamespace(
        device=device,
        num_tokens_paddings=[8, 16, 32],
        _dp_lockstep_enabled=lambda: True,
        _dp_step_max_reqs=4,
        max_num_reqs=8,
        num_reqs_max_model_len=8,
        num_reqs_most_model_len=None,
    )
    chunk = _make_chunk(
        num_reqs=1,
        start_index=0,
        device=device,
        query_start_loc_np=np.array([0, 3], dtype=np.int32),
        position_ids=torch.tensor([10, 11, 12, 0], dtype=torch.int32, device=device),
    )
    next_tokens_device = torch.tensor(
        [[101, 102, 103, -1]], dtype=torch.int32, device=device
    )

    input_ids, position_ids, _ = proposer._prepare_dflash_inputs(
        chunk, next_tokens_device=next_tokens_device
    )

    # Coordinated reqs = 4 -> 4 * 4 = 16 tokens padded.
    assert input_ids.shape == (16,)
    assert position_ids.shape == (16,)


class _FakeMoERunner(torch.nn.Module):
    pass


def _lockstep_proposer(draft_model):
    """A replicated (tp=1) draft on an EP-DP lockstep runner: the only
    configuration where the gate depends on detecting MoE in the draft."""
    proposer = _make_proposer(draft_tp=1, target_tp=1)
    proposer.draft_model = draft_model
    proposer.runner = SimpleNamespace(_dp_lockstep_enabled=lambda: True)
    return proposer


def test_dp_lockstep_sharded_detects_moe_draft_without_protocol(monkeypatch):
    """The TPU DSV4/K3 drafts hold fused-MoE runners but do not implement
    vLLM's MixtureOfExperts protocol; a replicated such draft must still
    join the lockstep, or its EP all-to-alls hang against idle ranks."""
    import vllm.model_executor.layers.fused_moe as fused_moe

    monkeypatch.setattr(fused_moe, "MoERunner", _FakeMoERunner)
    moe_draft = torch.nn.Module()
    moe_draft.layer = torch.nn.Module()
    moe_draft.layer.experts = _FakeMoERunner()
    assert _lockstep_proposer(moe_draft)._dp_lockstep_sharded() is True

    dense_draft = torch.nn.Module()
    dense_draft.layer = torch.nn.Linear(2, 2)
    assert _lockstep_proposer(dense_draft)._dp_lockstep_sharded() is False


def test_dp_lockstep_sharded_off_without_lockstep():
    proposer = _make_proposer(draft_tp=1, target_tp=1)
    proposer.draft_model = mock.MagicMock()
    proposer.runner = SimpleNamespace(_dp_lockstep_enabled=lambda: False)
    assert proposer._dp_lockstep_sharded() is False


@pytest.mark.tpu_test
@pytest.mark.parametrize("builder", ["next_tokens", "seed"])
def test_compiled_input_builders_compile_no_program_per_request_count(device, builder):
    """The builders take the live request count as a device scalar, so one
    shape bucket is one program however many requests are live."""
    if device.type != "tpu":
        pytest.skip("needs the TPU compile cache")
    K, block, rows, padded_len = 5, 5, 32, 128
    proposer = DFlashProposer.__new__(DFlashProposer)
    proposer._max_model_len = 9216
    proposer.mask_token_id = 7777
    # rows verify windows of 1 + K tokens; query_start_loc and positions.
    qsl = torch.arange(0, (rows + 1) * (1 + K), 1 + K, dtype=torch.int32).to(device)
    pos = torch.arange(rows * (1 + K), dtype=torch.int32).to(device)

    def run(num_reqs: int):
        nr = torch.tensor(num_reqs, dtype=torch.int32).to(device)
        if builder == "seed":
            seed = torch.ones(rows, dtype=torch.int32).to(device)
            return proposer._tpu_build_dflash_inputs_seed(
                seed, qsl, pos, nr, block, padded_len, 7777
            )
        next_tokens = torch.ones(rows, K + 1, dtype=torch.int32).to(device)
        draft_lengths = torch.full((rows,), K, dtype=torch.int32).to(device)
        return proposer._tpu_build_dflash_inputs_next_tokens(
            next_tokens,
            qsl,
            pos,
            draft_lengths,
            nr,
            block,
            padded_len,
            7777,
            INVALID_TOKEN_ID,
        )

    def programs() -> int:
        return len(torch.tpu._get_cache_stats().per_entry_stats)

    run(1)  # the first use of the shape may compile
    before = programs()
    for num_reqs in (2, 17, 32):
        run(num_reqs)
    assert programs() == before, (
        f"{builder} builder compiled a program per request count"
    )


@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("flipped", [False, True])
def test_sharded_fc_row_parallel_parity(monkeypatch, tp_size: int, flipped: bool):
    """Row-parallel sharded fc matches replicated fc across TP ranks for both
    stock [out, in] and flipped [in, out] weights."""
    import torch.nn.functional as F

    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

    g = torch.Generator().manual_seed(77 + tp_size)
    num_ctx, H, n_aux = 5, 32, 2
    in_dim = H * n_aux
    fc_weight = torch.randn(H, in_dim, dtype=torch.bfloat16, generator=g)
    aux_list = [
        torch.randn(num_ctx, H, dtype=torch.bfloat16, generator=g) for _ in range(n_aux)
    ]
    target_concat = torch.cat(aux_list, dim=-1)
    ref_out = F.linear(target_concat, fc_weight)

    monkeypatch.setenv("TPU_DFLASH_SHARDED_FC", "1")
    monkeypatch.setattr(
        dflash_module, "get_tensor_model_parallel_world_size", lambda: tp_size
    )

    class VllmUnquantizedLinearMethod:
        pass

    partials = []
    for r in range(tp_size):
        monkeypatch.setattr(
            dflash_module, "get_tensor_model_parallel_rank", lambda _r=r: _r
        )
        p = _make_proposer(draft_tp=tp_size, target_tp=tp_size)
        fc_obj = SimpleNamespace(
            weight=fc_weight.transpose(0, 1).contiguous() if flipped else fc_weight,
            bias=None,
            quant_method=VllmUnquantizedLinearMethod() if flipped else None,
        )
        if flipped:
            setattr(fc_obj, WEIGHT_FLIPPED_ATTR, True)
        p.draft_model = SimpleNamespace(
            model=SimpleNamespace(use_aux_hidden_state=True, fc=fc_obj)
        )
        p._init_sharded_fc()
        assert p._use_sharded_fc is True
        assert p._local_fc_weight is not None
        assert p._local_fc_weight.shape == (in_dim // tp_size, H)
        assert p._fc_rank_t is not None and int(p._fc_rank_t.item()) == r
        local_in = target_concat[:, p._fc_col_start : p._fc_col_end]
        partials.append(torch.matmul(local_in, p._local_fc_weight))

    summed = torch.stack(partials, dim=0).sum(dim=0)
    torch.testing.assert_close(summed, ref_out, atol=2e-1, rtol=2e-2)
    cos = F.cosine_similarity(
        summed.float().flatten(), ref_out.float().flatten(), dim=0
    )
    assert float(cos) > 0.9999

    # TP-sharded fc (tp_size > 1) must not be double-sliced.
    sharded_fc_obj = SimpleNamespace(
        weight=fc_weight, bias=None, quant_method=None, tp_size=tp_size
    )
    p_skip = _make_proposer(draft_tp=tp_size, target_tp=tp_size)
    p_skip.draft_model = SimpleNamespace(
        model=SimpleNamespace(use_aux_hidden_state=True, fc=sharded_fc_obj)
    )
    p_skip._init_sharded_fc()
    assert p_skip._use_sharded_fc is False


@pytest.mark.parametrize("with_bias", [False, True])
def test_fused_kv_weight_canonical_kn_parity(monkeypatch, with_bias: bool):
    """Pre-transposed _fused_kv_weight_t + K-only RoPE matches F.linear bit-for-bit."""
    g = torch.Generator().manual_seed(99 + int(with_bias))
    L, num_ctx, nq, nkv, hd, H = 2, 4, 4, 2, 16, 32
    target_hidden = torch.randn(num_ctx, H, dtype=torch.bfloat16, generator=g)
    fused_kv_w = torch.randn(L * 2 * nkv * hd, H, dtype=torch.bfloat16, generator=g)
    fused_kv_b = (
        torch.randn(L * 2 * nkv * hd, dtype=torch.bfloat16, generator=g)
        if with_bias
        else None
    )

    class _RoPE(torch.nn.Module):
        def forward(self, positions, q, k=None):
            delta = positions.view(-1, 1, 1).to(q.dtype)
            if k is None:
                return q + delta, None
            return q, k + delta

    def _run(use_t: bool):
        captured = []

        class _FakeAttnImpl:
            def forward(self, *, layer, query, key, value, kv_cache, attn_metadata):
                captured.append((key.clone(), value.clone()))

        layers = [
            SimpleNamespace(
                self_attn=SimpleNamespace(
                    head_dim=hd,
                    num_kv_heads=nkv,
                    num_heads=nq,
                    rotary_emb=_RoPE(),
                    attn=SimpleNamespace(kv_cache=None, impl=_FakeAttnImpl()),
                )
            )
            for _ in range(L)
        ]
        p = _make_proposer(draft_tp=8, target_tp=8)
        p.draft_model = SimpleNamespace(
            model=SimpleNamespace(
                layers=layers,
                _fused_kv_weight=fused_kv_w,
                _fused_kv_bias=fused_kv_b,
            )
        )
        monkeypatch.setenv("TPU_DFLASH_TPU_LINEAR", "1" if use_t else "0")
        p._init_fused_kv_weight_t()
        assert (p._fused_kv_weight_t is not None) is use_t
        fn = DFlashProposer._tpu_precompute_and_update_kv_cache.__wrapped__
        positions = torch.arange(num_ctx, dtype=torch.int32)
        fn(p, target_hidden, positions, tuple([None] * L))
        return captured

    ref = _run(False)
    opt = _run(True)
    for (rk, rv), (ok, ov) in zip(ref, opt):
        assert torch.equal(ok, rk)
        assert torch.equal(ov, rv)


def test_draft_kv_write_sw1_and_prebuild(monkeypatch):
    """_draft_kv_write_sw1 sets sliding_window=1, prebuilds once eagerly, skips
    bundled/DCP/failing layers, restores on exception, and obeys env opt-out."""

    class _Impl:
        def __init__(
            self,
            sliding_window=32768,
            *,
            bundled=False,
            dcp_world_size=1,
            fail=False,
        ):
            self.sliding_window = sliding_window
            self.rpa_kernel_bundled = object() if bundled else None
            self.dcp_world_size = dcp_world_size
            self.kv_cache_quantized_dtype = torch.float8_e4m3fn
            self.kv_sharing_target_layer_name = None
            self._bm_kernel = False
            self.fail = fail
            self.builds = []

        def _build_rpa_kernel(self, q_scale, k_scale, v_scale, **kw):
            if self.fail:
                raise TypeError("fail")
            self.builds.append((self.sliding_window, q_scale, k_scale, v_scale, kw))

    ok = _Impl()
    none_sw = _Impl(sliding_window=None)
    bundled = _Impl(bundled=True)
    dcp = _Impl(dcp_world_size=2)
    bad = _Impl(fail=True)

    p = _make_proposer(draft_tp=8, target_tp=8)
    p.draft_model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(
                        attn=SimpleNamespace(
                            impl=im, _k_scale_float=0.5, _v_scale_float=0.25
                        )
                    )
                )
                for im in (ok, none_sw, bundled, dcp, bad)
            ]
        )
    )

    # Default (unset) keeps full window so RPA v3 never skips earlier bkv writes.
    monkeypatch.delenv("TPU_DFLASH_KV_WRITE_SW1", raising=False)
    with p._draft_kv_write_sw1():
        assert ok.sliding_window == 32768
        assert none_sw.sliding_window is None

    monkeypatch.setenv("TPU_DFLASH_KV_WRITE_SW1", "1")
    for _ in range(2):
        with p._draft_kv_write_sw1():
            assert ok.sliding_window == 1
            assert none_sw.sliding_window == 1
            assert bundled.sliding_window == 32768
            assert dcp.sliding_window == 32768
            assert bad.sliding_window == 32768
        assert ok.sliding_window == 32768
        assert none_sw.sliding_window is None

    assert len(ok.builds) == 1
    assert ok.builds[0][:4] == (1, None, 0.5, 0.25)

    with pytest.raises(RuntimeError), p._draft_kv_write_sw1():
        assert ok.sliding_window == 1
        raise RuntimeError("boom")
    assert ok.sliding_window == 32768

    monkeypatch.setenv("TPU_DFLASH_KV_WRITE_SW1", "0")
    with p._draft_kv_write_sw1():
        assert ok.sliding_window == 32768
        assert none_sw.sliding_window is None


def test_fuse_ctx_kv_gating_and_routing(monkeypatch):
    """_fuse_ctx_kv_enabled disables under EP-DP lockstep; propose() routes
    eligible single-chunk decode to fused graph and falls back cleanly."""
    monkeypatch.setattr(
        dflash_module,
        "set_forward_context",
        lambda *_a, **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        dflash_module,
        "set_vllm_model_wrapper_context",
        lambda **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(dflash_module.token_padding, "mark_padding", lambda *_a: None)
    monkeypatch.setenv("TPU_DFLASH_FUSE_CTX_KV", "1")
    monkeypatch.setenv("TPU_DFLASH_FUSE_CTX_KV_MAX_TOKENS", "128")
    monkeypatch.setenv("TPU_DFLASH_DEBUG", "0")

    p_lock = _make_proposer(draft_tp=8, target_tp=8)
    p_lock.draft_model = SimpleNamespace(model=SimpleNamespace(layers=[]))
    p_lock.runner = SimpleNamespace(
        num_tokens_paddings=[1, 8, 16, 32, 64, 128, 1024],
        num_reqs_max_model_len=16,
        _dp_lockstep_enabled=lambda: True,
    )
    assert p_lock._fuse_ctx_kv_enabled() is False

    def _run(chunk_ctx_lens: list[int]):
        calls: list[str] = []
        p = _make_proposer(draft_tp=4, target_tp=4)
        p.speculative_config.num_speculative_tokens = 3
        p.draft_model = SimpleNamespace(model=SimpleNamespace(layers=[]))
        p.runner = SimpleNamespace(
            input_batch=SimpleNamespace(num_reqs=len(chunk_ctx_lens)),
            num_tokens_paddings=[1, 8, 16, 32, 64, 128, 1024],
            num_reqs_max_model_len=16,
            num_reqs_most_model_len=None,
            mesh=None,
            _dp_lockstep_enabled=lambda: False,
            _dp_num_tokens_across_dp=lambda n: n,
        )
        p._draft_replicated = False
        assert p._fuse_ctx_kv_enabled() is True
        p.draft_chunks = [
            SimpleNamespace(
                aux_hidden_states=[torch.zeros(cl, 4)],
                position_ids=torch.arange(cl, dtype=torch.int32),
                attn_metadata={},
                num_reqs=1,
                start_index=idx,
            )
            for idx, cl in enumerate(chunk_ctx_lens)
        ]
        p._prepare_dflash_inputs = lambda *_a, **_kw: (
            calls.append("prep")
            or (
                torch.zeros(8, dtype=torch.int32),
                torch.zeros(8, dtype=torch.int32),
                torch.zeros(1, dtype=torch.int32),
            )
        )
        p._build_draft_attn_metadata = lambda *_a, **_kw: {}
        p._build_draft_layer_metadata = lambda *_a, **_kw: ()
        p._prepare_sw1_layer_mask = lambda: ()
        p._observe_draft_aux = lambda *_a, **_kw: None
        p._update_context_kv = lambda _c: calls.append("kv_unfused") or 0
        p._dflash_forward_and_sample = lambda *_a: (
            calls.append("fwd_unfused")
            or (torch.ones(1, 4, dtype=torch.int64), torch.zeros(8, 4))
        )
        p._tpu_fused_ctx_and_draft = lambda *_a: (
            calls.append("fused")
            or (torch.full((1, 4), 2, dtype=torch.int64), torch.zeros(8, 4))
        )
        out = DFlashProposer.propose(p, None, [], None, None, return_device=True)
        return calls, out

    calls, out = _run([8])
    assert calls == ["prep", "fused"]
    assert out[0].tolist() == [[2] * 4]

    calls, out = _run([1024])
    assert calls == ["prep", "kv_unfused", "fwd_unfused"]
    assert out[0].tolist() == [[1] * 4]

    calls, _ = _run([16, 16])
    assert calls == ["kv_unfused", "prep", "fwd_unfused", "prep", "fwd_unfused"]


def test_dummy_kv_update_follows_target_aux_hidden_state_dtype():
    """Target models exposing aux_hidden_state_dtype govern dummy KV buffer dtype
    even when shared embed_tokens stay FP32; non-dtype attributes fall back safely.
    """
    proposer = _make_proposer(draft_tp=1)
    proposer.vllm_config.model_config.get_hidden_size = lambda: 4
    proposer.draft_model = SimpleNamespace(
        model=SimpleNamespace(
            embed_tokens=SimpleNamespace(weight=torch.empty(1, 1, dtype=torch.float32))
        )
    )

    # MagicMock runner (default in _make_proposer) has non-dtype attr -> FP32 fallback.
    hidden_fallback, _ = proposer._dummy_kv_update_inputs(
        num_tokens=8, num_reqs=4, num_blocks=2
    )
    assert all(t.dtype == torch.float32 for t in hidden_fallback)

    # Explicit aux_hidden_state_dtype=bfloat16 overrides FP32 shared embed_tokens.
    proposer.runner.model = SimpleNamespace(aux_hidden_state_dtype=torch.bfloat16)
    hidden_bf16, _ = proposer._dummy_kv_update_inputs(
        num_tokens=16, num_reqs=4, num_blocks=2
    )
    assert all(t.dtype == torch.bfloat16 for t in hidden_bf16)


@pytest.mark.parametrize(
    ("tuned", "use_batched", "causal", "decode_query_size", "expected_decode_end"),
    [
        (False, True, True, 8, 0),
        (True, False, True, 8, 0),
        (True, True, False, 8, 0),
        (True, True, True, 4, 0),
        (True, True, True, 8, 64),
    ],
)
def test_batched_rpa_draft_request_distribution_guards(
    monkeypatch,
    tuned,
    use_batched,
    causal,
    decode_query_size,
    expected_decode_end,
):
    """Causal batched_rpa drafts route to RPAd only when tuned and width-eligible."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter.attention import (
        PallasAttentionBackendImpl,
        PallasBatchedRPAAttentionBackendImpl,
    )

    proposer = _make_proposer(draft_tp=8, target_tp=8)
    proposer.speculative_config.method = "dflash"
    proposer.speculative_config.num_speculative_tokens = 7
    proposer.vllm_config.cache_config = SimpleNamespace(cache_dtype="bfloat16")
    proposer.speculative_config.kv_cache_dtype = "bfloat16"

    impl_cls = (
        PallasBatchedRPAAttentionBackendImpl
        if use_batched
        else PallasAttentionBackendImpl
    )
    attn_impl = object.__new__(impl_cls)
    attn_impl.kv_cache_quantized_dtype = None
    attn_impl.decode_query_size = decode_query_size
    attn_impl.initialize_kernel = lambda _obj: None
    draft_layer = SimpleNamespace(
        self_attn=SimpleNamespace(attn=SimpleNamespace(impl=attn_impl))
    )
    draft_embed = torch.nn.Embedding(3, 4)
    draft_embed.org_vocab_size = 3
    target_embed = torch.nn.Embedding(3, 4)
    target_embed.org_vocab_size = 3
    draft = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=draft_embed, layers=[draft_layer]),
        lm_head=torch.nn.Linear(4, 3, bias=False),
        get_draft_attn_causal=lambda: [causal],
    )
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=target_embed),
        lm_head=torch.nn.Linear(4, 3, bias=False),
        set_aux_hidden_state_layers=lambda _: None,
    )
    proposer._load_draft_model = lambda: setattr(proposer, "draft_model", draft)
    proposer.vllm_config.model_config.get_hidden_size = lambda: 4
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        mesh=None,
        num_reqs_max_model_len=8,
        max_num_blocks_per_req=4,
        _dp_num_tokens_across_dp=lambda _n: None,
    )

    with (
        mock.patch.object(envs, "VLLM_TPU_ERGO_BATCHED_RPA_TUNED", tuned),
        mock.patch(
            "vllm_torchtpu.spec_decode.dflash.get_layers_from_vllm_config",
            return_value={},
        ),
        mock.patch(
            "vllm_torchtpu.spec_decode.dflash.set_vllm_model_wrapper_context",
            return_value=contextlib.nullcontext(),
        ),
    ):
        proposer.load_model(target)

    _, rd = proposer._get_static_attn_tensors(64)
    assert rd.tolist() == [expected_decode_end, expected_decode_end, 64]

    # Dummy forward paths mirror draft routing; KV update stays [0, 0, 1].
    captured_rds: list[list[int]] = []
    proposer._build_attn_metadata_for_draft = lambda **kw: (
        captured_rds.append(kw["request_distribution"].tolist()) or {}
    )
    proposer._dflash_forward_and_sample = lambda *_a: (
        torch.zeros(1),
        torch.zeros(1),
    )
    proposer._tpu_fused_ctx_and_draft = lambda *_a: (
        torch.zeros(1),
        torch.zeros(1),
    )
    proposer._prepare_sw1_layer_mask = lambda: ()
    monkeypatch.setattr(dflash_module, "synchronize_tensors", lambda *a, **k: None)

    proposer._dummy_draft_forward(num_tokens=16, use_max_model_len=True, sync=False)
    proposer._dummy_fused_ctx_and_draft(
        ctx_tokens=8, draft_tokens=16, use_max_model_len=True, sync=False
    )
    dummy_end = 2 if expected_decode_end else 0
    assert captured_rds == [[dummy_end, dummy_end, 2], [dummy_end, dummy_end, 2]]

    _, kv_md = proposer._dummy_kv_update_inputs(num_tokens=8, num_reqs=4, num_blocks=2)
    assert kv_md.request_distribution.tolist() == [0, 0, 1]


def test_sharded_fc_arg_dispatches_rank_t_input(monkeypatch):
    """DS-3: TPU_DFLASH_SHARDED_FC_ARG=1 passes _fc_rank_t as explicit graph
    parameter to _tpu_precompute_and_update_kv_cache_with_rank."""
    proposer = _make_proposer(target_tp=4, draft_tp=4)
    proposer._use_sharded_fc = True
    proposer._fc_rank_t = torch.tensor([2], dtype=torch.int64)
    calls: list[tuple[str, Any]] = []
    proposer._tpu_precompute_and_update_kv_cache = lambda h, p, m: (
        calls.append(("no_arg", None)) or h
    )
    proposer._tpu_precompute_and_update_kv_cache_with_rank = lambda h, p, m, r: (
        calls.append(("with_rank", int(r.item()))) or h
    )

    proposer._use_sharded_fc_arg = False
    proposer._call_precompute_and_update_kv_cache("h", "p", ())  # type: ignore[arg-type]
    proposer._use_sharded_fc_arg = True
    proposer._call_precompute_and_update_kv_cache("h", "p", ())  # type: ignore[arg-type]
    assert calls == [("no_arg", None), ("with_rank", 2)]


def test_w16_d6_configured_draft_token_paddings(monkeypatch):
    """W16-D6: TPU_DFLASH_DRAFT_TOKEN_PADDINGS decouples draft buckets cleanly."""
    proposer = _make_precompile_proposer([8, 72, 144, 216], num_reqs_max_model_len=16)

    monkeypatch.setenv("TPU_DFLASH_DRAFT_TOKEN_PADDINGS", "")
    assert proposer._configured_draft_token_paddings() is None

    monkeypatch.setenv("TPU_DFLASH_DRAFT_TOKEN_PADDINGS", "auto")
    buckets = proposer._configured_draft_token_paddings()
    assert buckets == [8, 16, 24, 32, 48, 64, 80, 96, 128]
    assert proposer.draft_forward_buckets() == buckets
    assert proposer._get_padded_len(96) == 96
    assert proposer._get_padded_len(100) == 128

    monkeypatch.setenv("TPU_DFLASH_DRAFT_TOKEN_PADDINGS", "8, 32, 64")
    custom = proposer.draft_forward_buckets()
    assert custom == [8, 32, 64, 72, 128]
    proposer.precompile()
    _, draft_sizes = _precompiled_sizes(proposer)
    assert draft_sizes == custom

    monkeypatch.setenv("TPU_DFLASH_DRAFT_TOKEN_PADDINGS", "12")
    with pytest.raises(ValueError, match="positive multiple of block_size=8"):
        proposer._configured_draft_token_paddings()


def test_ctx_kv_max_tokens_metadata_slicing_and_chunking(monkeypatch):
    """_slice_ctx_kv_metadata keeps all fields int32 across chunk splits and
    _run_chunked_ctx_kv_update / precompile respect TPU_DFLASH_CTX_KV_MAX_TOKENS."""
    proposer = _make_precompile_proposer(
        [128, 512, 2048, 4096], num_reqs_max_model_len=8
    )
    monkeypatch.setenv("TPU_DFLASH_CTX_KV_MAX_TOKENS", "0")
    assert proposer._ctx_kv_max_tokens() == 0

    monkeypatch.setenv("TPU_DFLASH_CTX_KV_MAX_TOKENS", "2048")
    assert proposer._ctx_kv_max_tokens() == 2048

    # Req 0 covers [0..3000), req 1 covers [3000..4096).
    cu = torch.tensor([0, 3000, 4096, 4096, 4096], dtype=torch.int32)
    kv = torch.tensor([3100, 1100, 0, 0], dtype=torch.int32)
    bt = torch.arange(8, dtype=torch.int32)
    rd = torch.tensor([0, 0, 2], dtype=torch.int32)
    pos = torch.arange(4096, dtype=torch.int32)
    md = dflash_module.AttentionMetadata(
        input_positions=pos,
        block_tables=bt,
        seq_lens=kv,
        query_start_loc=cu,
        request_distribution=rd,
    )

    s0 = proposer._slice_ctx_kv_metadata(md, 0, 2048, pos[:2048])
    assert s0.request_distribution.dtype == torch.int32
    assert s0.request_distribution.tolist() == [0, 0, 1]
    assert s0.query_start_loc.dtype == torch.int32
    assert s0.query_start_loc.tolist() == [0, 2048, 2048, 2048, 2048]
    assert s0.seq_lens.dtype == torch.int32
    # Req 0 had 3000-2048=952 tokens after hi=2048 -> 3100-952=2148 written here.
    assert s0.seq_lens[0].item() == 2148

    s1 = proposer._slice_ctx_kv_metadata(md, 2048, 4096, pos[2048:4096])
    assert s1.request_distribution.dtype == torch.int32
    assert s1.request_distribution.tolist() == [0, 0, 2]
    assert s1.query_start_loc.tolist() == [0, 952, 2048, 2048, 2048]
    assert s1.seq_lens[:2].tolist() == [3100, 1100]

    # Verify _run_chunked_ctx_kv_update splits 4096 into two 2048 calls.
    seen_widths: list[int] = []
    proposer._call_precompute_and_update_kv_cache = lambda h, p, mds: (
        seen_widths.append(int(h[0].shape[0])) or h
    )
    proposer._run_chunked_ctx_kv_update([torch.zeros((4096, 4))], pos, (md,))
    assert seen_widths == [2048, 2048]

    # Precompile skips ctx-KV updates above max_ctx=2048.
    proposer.precompile()
    kv_sizes, _ = _precompiled_sizes(proposer)
    assert kv_sizes == [128, 512, 2048]


def test_fp32_shared_embed_casts_to_draft_dtype(monkeypatch):
    """Shared FP32 embed_tokens wraps embed_input_ids to cast output to draft dtype."""
    proposer = _make_proposer(draft_tp=1)
    proposer.vllm_config.model_config.dtype = torch.bfloat16
    proposer.vllm_config.model_config.get_hidden_size = lambda: 4
    proposer.vllm_config.cache_config = SimpleNamespace(cache_dtype="bfloat16")
    proposer.speculative_config.kv_cache_dtype = "bfloat16"

    embed = torch.nn.Embedding(4, 4, dtype=torch.float32)
    embed.org_vocab_size = 4
    draft = SimpleNamespace(
        model=SimpleNamespace(
            embed_tokens=embed,
            embed_input_ids=lambda ids: embed(ids),
            layers=[],
        ),
        lm_head=torch.nn.Linear(4, 4, bias=False),
        logits_processor=SimpleNamespace(_gather_logits=lambda x: x),
        get_draft_attn_causal=lambda: [],
    )
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=embed),
        lm_head=torch.nn.Linear(4, 4, bias=False),
        set_aux_hidden_state_layers=lambda _: None,
    )
    proposer._load_draft_model = lambda: setattr(proposer, "draft_model", draft)
    proposer.runner = SimpleNamespace(
        device=torch.device("cpu"),
        mesh=None,
        num_reqs_max_model_len=4,
        max_num_blocks_per_req=2,
        _dp_num_tokens_across_dp=lambda _n: None,
    )

    with mock.patch(
        "vllm_torchtpu.spec_decode.dflash.get_layers_from_vllm_config",
        return_value={},
    ):
        proposer.load_model(target)

    out = draft.model.embed_input_ids(torch.tensor([1, 2]))
    assert out.dtype == torch.bfloat16

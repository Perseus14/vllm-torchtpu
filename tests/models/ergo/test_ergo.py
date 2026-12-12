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
"""Numerical contracts of the Ergo TPU model, on CPU.

The reference for the forward pass is ``reference.py``: a hand transcription
of transformers v5.25.0 ``modeling_ergo.py``. Upstream itself is not executed
(the pinned vLLM cannot install that transformers release), so these tests
catch wiring, ordering, layout and dtype errors in the serving model, not a
misreading of the upstream source shared by both.
"""

import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.models.ergo import reference
from tests.tp_collective_test_utils import TPCollectiveMock
from vllm_torchtpu.models.ergo.config import ErgoConfig, register_hf_config

_HERE = Path(__file__).parent


@pytest.fixture(scope="module", autouse=True)
def _cpu_platform_without_tpu_device():
    """CPU CI registers no TPU device type with PyTorch, so there the vLLM
    configs and the Gloo groups from `dist_ctx` must use the CPU device."""
    with pytest.MonkeyPatch.context() as patch:
        try:
            torch.device("tpu")
        except RuntimeError:
            from vllm.platforms import current_platform

            patch.setattr(current_platform, "device_name", "cpu")
            patch.setattr(current_platform, "device_type", "cpu")
        yield


def _tiny_config(**overrides) -> ErgoConfig:
    """One dense and four MoE layers; layer 3 is global, the others slide over
    4 tokens. Every width differs from the others so that a transposed or
    swapped weight cannot load."""
    values = dict(
        vocab_size=96,
        hidden_size=32,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        global_attention_every_n_layers=4,
        local_attention_window=4,
        num_dense_blocks=1,
        first_dense_intermediate_size=48,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_intermediate_size=24,
    )
    values.update(overrides)
    return ErgoConfig(**values)


def _checkpoint(config: ErgoConfig, dtype: torch.dtype, seed: int):
    """A random checkpoint in the released layout, names and dtypes
    (``ergo_bf16_tensors.json``), with ``dtype`` in place of BF16."""
    rng = torch.Generator().manual_seed(seed)
    hidden, head_dim = config.hidden_size, config.head_dim
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads

    def matrix(*shape, fan_in):
        values = torch.randn(shape, generator=rng) / math.sqrt(fan_in)
        return values.to(dtype)

    def gain(*shape):
        return 1 + 0.2 * torch.randn(shape, generator=rng)

    ckpt = {
        "tok_embeddings.weight": torch.randn(config.vocab_size, hidden, generator=rng),
        "norm.weight": gain(hidden),
        "output.weight": matrix(config.vocab_size, hidden, fan_in=1),
    }
    for layer_idx in range(config.num_hidden_layers):
        prefix = f"layers.{layer_idx}"
        qkv_rows = (heads + 2 * kv_heads) * head_dim
        ckpt |= {
            f"{prefix}.attention_norm.weight": gain(hidden),
            f"{prefix}.attention.wqkv.weight": matrix(qkv_rows, hidden, fan_in=1),
            f"{prefix}.attention.q_norm.weight": gain(head_dim),
            f"{prefix}.attention.k_norm.weight": gain(head_dim),
            f"{prefix}.attention.wo.weight": matrix(
                hidden, heads * head_dim, fan_in=hidden
            ),
            f"{prefix}.post_attention_norm.weight": gain(hidden),
            f"{prefix}.post_attention_residual.scale": torch.randn(
                hidden, generator=rng
            ),
            f"{prefix}.ffn_norm.weight": gain(hidden),
            f"{prefix}.post_ffn_norm.weight": gain(hidden),
            f"{prefix}.post_ffn_residual.scale": torch.randn(hidden, generator=rng),
        }
        ff = f"{prefix}.feed_forward"
        if not config.is_moe_layer(layer_idx):
            dense = config.first_dense_intermediate_size
            ckpt[f"{ff}.up.weight"] = matrix(dense, hidden, fan_in=hidden)
            ckpt[f"{ff}.down.weight"] = matrix(hidden, dense, fan_in=dense)
            continue
        experts, inter = config.num_experts, config.moe_intermediate_size
        shared = config.shared_intermediate_size
        ckpt |= {
            f"{ff}.gate_kernel": matrix(hidden, experts, fan_in=1),
            f"{ff}.router_bias": 0.3 * torch.randn(experts, generator=rng),
            f"{ff}.up_proj": matrix(experts, hidden, inter, fan_in=hidden),
            f"{ff}.down_proj": matrix(experts, inter, hidden, fan_in=inter),
            f"{ff}.expert_output_norm.scale": gain(experts, hidden),
            f"{ff}.shared_up_proj": matrix(hidden, shared, fan_in=hidden),
            f"{ff}.shared_down_proj": matrix(shared, hidden, fan_in=shared),
            f"{ff}.shared_expert_output_norm.scale": gain(hidden),
        }
    return ckpt


class _EagerAttention(nn.Module):
    """Causal single-sequence GQA attention standing in for the paged backend.

    Matmuls run in the input dtype and the softmax in FP32, as the reference's
    eager attention does, so that BF16 runs round alike.
    """

    def __init__(self, num_heads, head_size, scale, num_kv_heads, **kwargs):
        super().__init__()
        self.num_heads, self.head_size, self.scale = num_heads, head_size, scale
        self.num_kv_heads = num_kv_heads
        self.window = kwargs["per_layer_sliding_window"]

    def forward(self, q, k, v):
        tokens = q.shape[0]
        q = q.reshape(tokens, self.num_heads, self.head_size).transpose(0, 1)
        k = k.reshape(tokens, self.num_kv_heads, self.head_size).transpose(0, 1)
        v = v.reshape(tokens, self.num_kv_heads, self.head_size).transpose(0, 1)
        groups = self.num_heads // self.num_kv_heads
        k, v = k.repeat_interleave(groups, 0), v.repeat_interleave(groups, 0)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.scale
        position = torch.arange(tokens)
        mask = position[None, :] <= position[:, None]
        if self.window is not None:
            mask &= position[:, None] - position[None, :] < self.window
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(weights, v).transpose(0, 1).reshape(tokens, -1)


def _vllm_config(config, dtype=torch.bfloat16, parallel=None, **model):
    from vllm.config.compilation import CompilationMode

    parallel_config = dict(
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_eplb=False,
        enable_expert_parallel=False,
        data_parallel_size=1,
        expert_placement_strategy="linear",
    )
    parallel_config.update(parallel or {})
    model_config = dict(
        hf_config=config, dtype=dtype, max_model_len=64, quantization=None
    )
    model_config.update(model)
    return SimpleNamespace(
        model_config=SimpleNamespace(**model_config),
        parallel_config=SimpleNamespace(**parallel_config),
        load_config=SimpleNamespace(load_format="safetensors"),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        cache_config=None,
        quant_config=None,
    )


@pytest.fixture
def ergo(dist_ctx, monkeypatch):
    """The Ergo model module on CPU, with reference attention."""
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    from vllm_torchtpu.models.ergo import model

    monkeypatch.setattr(model, "Attention", _EagerAttention)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        yield model


def _build(module_cls, dtype, *args, **kwargs):
    """Builds under the model dtype as default, as the model loader does."""
    from vllm.utils.torch_utils import set_default_torch_dtype

    with set_default_torch_dtype(dtype), torch.inference_mode(False):
        return module_cls(*args, **kwargs)


def _lay_out(module: nn.Module) -> None:
    for child in module.modules():
        quant_method = getattr(child, "quant_method", None)
        if quant_method is not None:
            quant_method.process_weights_after_loading(child)


def _load(lm: nn.Module, ckpt: dict[str, torch.Tensor]) -> None:
    loaded = lm.load_weights(ckpt.items())
    assert loaded == {name for name, _ in lm.named_parameters()}
    _lay_out(lm)


_INPUT_IDS = torch.tensor([5, 17, 3, 88, 41, 7, 60, 2, 19, 73, 11])


@pytest.mark.parametrize(
    ("dtype", "stream_atol", "logit_atol"),
    [
        (torch.float32, 1e-4, 1e-4),
        # The served dtype. The serving head rounds logits to BF16 where the
        # reference accumulates them in FP32: half a BF16 ulp below 32 is
        # 2**-4, plus the drift of the stream.
        (torch.bfloat16, 1e-2, 2**-4 + 2e-2),
    ],
    ids=["fp32", "bf16"],
)
@torch.inference_mode()
def test_logits_match_transcribed_reference(ergo, dtype, stream_atol, logit_atol):
    """Every block of the released config, loaded from the released layout:
    the residual stream after each layer, then the logits."""
    config = _tiny_config()
    ckpt = _checkpoint(config, dtype, seed=31)
    lm = _build(ergo.ErgoForCausalLM, dtype, vllm_config=_vllm_config(config, dtype))
    _load(lm, ckpt)
    positions = torch.arange(len(_INPUT_IDS))
    expected_streams = reference.reference_hidden_states(config, ckpt, _INPUT_IDS)

    stream = lm.embed_input_ids(_INPUT_IDS)
    assert stream.dtype == torch.float32
    torch.testing.assert_close(stream, expected_streams[0], rtol=0, atol=0)
    for layer, expected in zip(lm.model.layers, expected_streams[1:]):
        stream = layer(positions, stream)
        assert stream.dtype == torch.float32
        torch.testing.assert_close(stream, expected, rtol=0, atol=stream_atol)

    hidden = lm(_INPUT_IDS, positions)
    logits = lm.compute_logits(hidden)

    expected_logits = reference.reference_logits(config, ckpt, _INPUT_IDS)
    assert hidden.dtype == dtype and logits.dtype == torch.float32
    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=logit_atol)
    assert (logits.argmax(-1) == expected_logits.argmax(-1)).all()


def test_architecture_and_config_register():
    from transformers import AutoConfig
    from vllm.model_executor.models import ModelRegistry

    from vllm_torchtpu.models import ergo
    from vllm_torchtpu.models.ergo.model import ErgoForCausalLM

    previous = ModelRegistry.models.get("ErgoForCausalLM")
    try:
        ergo.register()
        registered = ModelRegistry.models["ErgoForCausalLM"].load_model_cls()
        assert registered is ErgoForCausalLM
    finally:
        if previous is None:
            ModelRegistry.models.pop("ErgoForCausalLM", None)
        else:
            ModelRegistry.models["ErgoForCausalLM"] = previous

    register_hf_config()
    config = AutoConfig.from_pretrained(_HERE / "ergo_bf16_config.json")
    assert type(config) is ErgoConfig
    layers = range(config.num_hidden_layers)
    assert sum(config.is_local_layer(i) for i in layers) == 48
    assert [i for i in layers if not config.is_moe_layer(i)] == [0]
    assert config.local_attention_window == 512
    assert config.moe_routed_scaling_factor == 8**0.5
    assert config.global_attention_scale is None


def test_released_checkpoint_tensors_map_onto_the_model(dist_ctx):
    """Every tensor of ``Amazon-FMR/Ergo-bf16`` (names, shapes and dtypes read
    from the 65 safetensors headers) lands on one parameter of the full-size
    model, and no parameter is left over. Built on the meta device."""
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    from vllm_torchtpu.models.ergo import model

    released = json.loads((_HERE / "ergo_bf16_tensors.json").read_text())["tensors"]
    config = ErgoConfig.from_json_file(_HERE / "ergo_bf16_config.json")
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32}
    with (
        set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))),
        torch.device("meta"),
    ):
        lm = _build(
            model.ErgoForCausalLM, torch.bfloat16, vllm_config=_vllm_config(config)
        )
        params = dict(lm.named_parameters())
        mapped = lm.hf_to_vllm_mapper.apply(
            (name, torch.empty(shape, dtype=dtypes[dtype]))
            for name, (dtype, shape) in released.items()
        )
        seen = set()
        for (source, _), (name, tensor) in zip(released.items(), mapped):
            if source.endswith(model._IN_OUT_SUFFIXES):
                tensor = tensor.t()
            assert name in params, f"{source} -> {name} is not a parameter"
            assert tensor.shape == params[name].shape, source
            assert tensor.dtype == params[name].dtype or source.endswith(
                # The router weight is stored BF16 and read in FP32.
                ".gate_kernel"
            ), source
            assert lm.is_stacked_expert_weight(source) == (
                tensor.dim() == 3 and tensor.shape[0] == config.num_experts
            )
            seen.add(name)
    assert seen == set(params)
    assert len(seen) == len(released) == 1149


def _moe_checkpoint(config, dtype, seed):
    """The ``feed_forward`` tensors of MoE layer 1, without the prefix."""
    prefix = "layers.1.feed_forward."
    ckpt = _checkpoint(config, dtype, seed)
    return {k.removeprefix(prefix): v for k, v in ckpt.items() if k.startswith(prefix)}


def _reference_rows(x, ids, tensors):
    """[tokens, top_k, hidden] expert outputs before the output norm."""
    hidden = torch.einsum("th,tkhi->tki", x, tensors["up_proj"][ids])
    hidden = hidden.float().relu().square().to(x.dtype)
    return torch.einsum("tki,tkih->tkh", hidden, tensors["down_proj"][ids])


@pytest.mark.parametrize("sliced", [False, True], ids=["full_stack", "local_rows"])
def test_ep_rank_loads_and_runs_only_its_experts(sliced):
    """A rank keeps its contiguous experts whether the loader hands it the whole
    stacked tensor or only its rows, and returns zero rows for the others."""
    from vllm_torchtpu.models.ergo.moe import ErgoRoutedExperts

    config, ep = _tiny_config(), 4
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=41)
    x = torch.randn(5, 32, generator=torch.Generator().manual_seed(42)).bfloat16()
    ids = torch.tensor([[0, 7], [3, 2], [5, 5], [6, 1], [4, 0]])
    expected = _reference_rows(x, ids, tensors)
    count = config.num_experts // ep
    for rank in range(ep):
        experts = ErgoRoutedExperts(config, torch.bfloat16, ep_size=ep, ep_rank=rank)
        start = rank * count
        assert experts.up_proj.shape == (count, 32, 16)
        assert experts.experts_start.item() == start
        stack = {name: tensors[name] for name in ("down_proj", "up_proj")}
        if sliced:
            stack = {k: v[start : start + count] for k, v in stack.items()}
        assert experts.load_weights(stack.items()) == {"up_proj", "down_proj"}
        owned = (ids >= start) & (ids < start + count)
        rows = experts(x, torch.ones(ids.shape), ids)
        torch.testing.assert_close(
            rows, expected.masked_fill(~owned[..., None], 0), rtol=0, atol=0
        )
    with pytest.raises(ValueError, match="expected .* for this rank's experts"):
        experts.load_weights([("up_proj", tensors["up_proj"][:3])])


def test_compact_norm_moe_matches_rows_norm_sum():
    """Compact active-row ExpertOutputNorm + weighted sum matches full rows+norm."""
    from vllm_torchtpu.models.ergo.layers import ErgoExpertOutputNorm
    from vllm_torchtpu.models.ergo.moe import ErgoRoutedExperts

    config, ep = _tiny_config(), 4
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=43)
    x = torch.randn(7, 32, generator=torch.Generator().manual_seed(44)).bfloat16()
    ids = torch.tensor([[0, 7], [3, 2], [5, 5], [6, 1], [4, 0], [7, 3], [2, 6]])
    weights = (
        torch.softmax(
            torch.randn(7, 2, generator=torch.Generator().manual_seed(45)), dim=-1
        )
        .bfloat16()
        .float()
    )
    count = config.num_experts // ep

    full_experts = ErgoRoutedExperts(config, torch.bfloat16, ep_size=1, ep_rank=0)
    full_experts.load_weights({k: tensors[k] for k in ("down_proj", "up_proj")}.items())
    full_norm = ErgoExpertOutputNorm(
        config.num_experts, config.hidden_size, config.rms_norm_eps
    )
    full_norm.load_weights([("scale", tensors["expert_output_norm.scale"])])
    rows = full_experts(x, weights, ids)
    expected = (
        (full_norm(rows, ids).float() * weights.unsqueeze(-1)).sum(dim=1).to(x.dtype)
    )

    compact_single = full_experts(
        x,
        weights,
        ids,
        expert_output_scale=full_norm.scale,
        expert_output_norm_eps=full_norm.eps,
    )
    torch.testing.assert_close(compact_single, expected, rtol=0, atol=0)

    rank_sum = torch.zeros_like(expected, dtype=torch.float32)
    for rank in range(ep):
        start = rank * count
        experts = ErgoRoutedExperts(
            config,
            torch.bfloat16,
            ep_size=ep,
            ep_rank=rank,
            norm_eps=config.rms_norm_eps,
        )
        experts.load_weights(
            {
                k: tensors[k][start : start + count] for k in ("down_proj", "up_proj")
            }.items()
        )
        norm = ErgoExpertOutputNorm(
            config.num_experts,
            config.hidden_size,
            config.rms_norm_eps,
            first_expert=experts.first_expert,
            local_num_experts=count,
        )
        norm.load_weights([("scale", tensors["expert_output_norm.scale"])])
        assert norm.scale.shape == (count, config.hidden_size)
        rank_sum += experts(
            x,
            weights,
            ids,
            expert_output_scale=norm.scale,
            expert_output_norm_eps=norm.eps,
        ).float()
    torch.testing.assert_close(rank_sum.to(x.dtype), expected, rtol=0, atol=0.05)


def _rank_moe(moe_module, monkeypatch, config, tensors, *, tp, dp, tp_rank, dp_rank):
    """ErgoMoE of one rank of a TP x DP mesh with EP over all of it, loaded
    from the released layout. Collectives are left to the caller."""
    from vllm.distributed import parallel_state

    tp_group = SimpleNamespace(world_size=tp, rank_in_group=tp_rank)
    dp_group = SimpleNamespace(world_size=dp, rank_in_group=dp_rank)
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_rank", lambda: tp_rank)
    monkeypatch.setattr(moe_module, "get_dp_group", lambda: dp_group)
    moe = _build(
        moe_module.ErgoMoE,
        torch.bfloat16,
        config,
        torch.bfloat16,
        "layers.1.feed_forward",
        use_ep=tp * dp > 1,
    )
    holder = nn.Module()
    holder.layer = nn.Module()
    holder.layer.feed_forward = moe
    _load_moe(holder, tensors)
    return moe, tp_group, dp_group


def _load_moe(holder, tensors):
    from vllm.model_executor.models.utils import AutoWeightsLoader

    from vllm_torchtpu.models.ergo.model import _IN_OUT_SUFFIXES, ErgoForCausalLM

    named = (
        (f"layer.feed_forward.{k}", v.t() if f".{k}".endswith(_IN_OUT_SUFFIXES) else v)
        for k, v in tensors.items()
    )
    loaded = AutoWeightsLoader(holder).load_weights(
        named, mapper=ErgoForCausalLM.hf_to_vllm_mapper
    )
    assert loaded == {name for name, _ in holder.named_parameters()}
    _lay_out(holder)


@pytest.mark.parametrize(("tp", "dp"), [(2, 4), (4, 2), (8, 1), (1, 8)])
@torch.inference_mode()
def test_tp_dp_ep_ranks_sum_to_the_single_rank_moe(dist_ctx, monkeypatch, tp, dp):
    """TP-sharded shared expert x DP attention x EP over all TP * DP ranks.

    Each rank runs with the collectives replaced by what the other ranks
    contribute: DP gathers return every engine's tokens, the DP reduce-scatter
    and the TP all-reduces return the sum of all ranks' partials. The partials
    every rank hands to its collectives must add up to the single-rank result.
    """
    from vllm_torchtpu.models.ergo import moe as moe_module

    config = _tiny_config(shared_intermediate_size=24, num_experts=8)
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=51)
    rng = torch.Generator().manual_seed(52)
    tokens, hidden = 6, config.hidden_size
    inputs = torch.randn(dp, tokens, hidden, generator=rng).bfloat16()
    # The runner pads engines to equal shapes; one engine is idle.
    inputs[-1] = 0

    single, _, _ = _rank_moe(
        moe_module, monkeypatch, config, tensors, tp=1, dp=1, tp_rank=0, dp_rank=0
    )
    flat = inputs.flatten(0, 1)
    weights, ids = single.route(flat)
    routes = single.expert_output_norm(single.experts(flat, weights, ids), ids)
    expected_routed = (routes.float() * weights[..., None]).sum(1)
    expected_shared_sum = single.shared_down_proj(
        moe_module.relu2(single.shared_up_proj(flat)[0])
    )[0].float()
    expected = single(flat).reshape(dp, tokens, hidden)

    routed_partials = torch.zeros(dp * tokens, hidden)
    shared_partials = torch.zeros(dp, tokens, hidden)
    outputs = {}
    for dp_rank in range(dp):
        for tp_rank in range(tp):
            moe, tp_group, dp_group = _rank_moe(
                moe_module,
                monkeypatch,
                config,
                tensors,
                tp=tp,
                dp=dp,
                tp_rank=tp_rank,
                dp_rank=dp_rank,
            )
            assert (moe.dp_group is not None) == (dp > 1)
            assert moe.shared_up_proj.weight.shape == (hidden, 24 // tp)
            calls = []

            def gather(value, dim, flat=flat, dp_rank=dp_rank, calls=calls):
                local = flat.reshape(dp, tokens, -1)[dp_rank]
                torch.testing.assert_close(value, local, rtol=0, atol=0)
                calls.append("gather")
                return flat

            def scatter(value, dim, dp_rank=dp_rank, calls=calls):
                assert value.dtype == torch.bfloat16 and dim == 0
                routed_partials.add_(value.float())
                calls.append("scatter")
                return expected_routed.reshape(dp, tokens, hidden)[dp_rank].to(
                    value.dtype
                )

            def reduce(value, dp_rank=dp_rank, calls=calls):
                assert value.dtype == torch.float32
                assert value.shape == (2 * tokens, hidden)
                routed_part, shared_part = value.split(tokens, dim=0)
                if dp == 1:
                    routed_partials.add_(routed_part)
                shared_partials[dp_rank] += shared_part
                calls.append("reduce_packed")
                return torch.cat(
                    [
                        expected_routed.reshape(dp, tokens, hidden)[dp_rank],
                        expected_shared_sum.reshape(dp, tokens, hidden)[dp_rank],
                    ],
                    dim=0,
                )

            dp_group.all_gather, dp_group.reduce_scatter = gather, scatter
            tp_group.all_reduce = reduce
            monkeypatch.setattr(moe_module, "tensor_model_parallel_all_reduce", reduce)

            outputs[dp_rank, tp_rank] = moe(inputs[dp_rank])

            assert calls == (
                ["gather"] * (dp > 1)
                + ["scatter"] * (dp > 1)
                + ["reduce_packed"] * (tp > 1)
            )
    # BF16 per-rank partials summed in another order than the single rank's FP32 sum.
    torch.testing.assert_close(routed_partials, expected_routed, rtol=0, atol=0.05)
    if tp > 1:
        # BF16 partial products, accumulated here in FP32.
        torch.testing.assert_close(
            shared_partials.flatten(0, 1), expected_shared_sum, rtol=0, atol=0.05
        )
    for (dp_rank, _), output in outputs.items():
        torch.testing.assert_close(output, expected[dp_rank], rtol=0, atol=0)
    assert outputs[dp - 1, 0].count_nonzero() == 0 or dp == 1


@pytest.mark.parametrize(
    ("dtype", "atol"),
    [(torch.float32, 1e-5), (torch.bfloat16, 0.05)],
    ids=["fp32", "bf16"],
)
def test_packed_tp_all_reduce_preserves_shared_norm(dist_ctx, monkeypatch, dtype, atol):
    """Packed FP32 [routed, shared] TP all-reduce keeps shared RMSNorm exact."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.models.ergo import moe as moe_module

    tp = 4
    config = _tiny_config(shared_intermediate_size=24, num_experts=8)
    tensors = _moe_checkpoint(config, dtype, seed=57)
    rng = torch.Generator().manual_seed(58)
    x = torch.randn(5, config.hidden_size, generator=rng).to(dtype)

    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(moe_module, "get_dp_group", lambda: None)
    single = _build(
        moe_module.ErgoMoE, dtype, config, dtype, "layers.1.feed_forward", use_ep=False
    )
    holder = nn.Module()
    holder.layer = nn.Module()
    holder.layer.feed_forward = single
    _load_moe(holder, tensors)
    expected = single(x)

    rank_modules = []
    for tp_rank in range(tp):
        monkeypatch.setattr(
            parallel_state, "_TP", SimpleNamespace(world_size=tp, rank_in_group=tp_rank)
        )
        monkeypatch.setattr(
            moe_module, "get_tensor_model_parallel_world_size", lambda tp=tp: tp
        )
        monkeypatch.setattr(
            moe_module, "get_tensor_model_parallel_rank", lambda r=tp_rank: r
        )
        monkeypatch.setattr(moe_module, "get_dp_group", lambda: None)
        m = _build(
            moe_module.ErgoMoE,
            dtype,
            config,
            dtype,
            "layers.1.feed_forward",
            use_ep=True,
        )
        h = nn.Module()
        h.layer = nn.Module()
        h.layer.feed_forward = m
        _load_moe(h, tensors)
        rank_modules.append(m)

    weights, ids = rank_modules[0].route(x)
    routed_sum = torch.zeros((x.shape[0], config.hidden_size), dtype=torch.float32)
    shared_sum = torch.zeros((x.shape[0], config.hidden_size), dtype=torch.float32)
    for m in rank_modules:
        routes = m.expert_output_norm(m.experts(x, weights, ids), ids)
        routed_sum = routed_sum + (routes.float() * weights.unsqueeze(-1)).sum(dim=1)
        shared_sum = shared_sum + m._shared_expert_partial(x).float()
    reduced = torch.cat([routed_sum, shared_sum], dim=0)
    ar_calls = 0

    def fake_ar(value):
        nonlocal ar_calls
        assert value.dtype == torch.float32
        assert value.shape == (2 * x.shape[0], config.hidden_size)
        ar_calls += 1
        return reduced

    monkeypatch.setattr(moe_module, "tensor_model_parallel_all_reduce", fake_ar)
    actual = rank_modules[0](x)
    assert ar_calls == 1
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=atol)


def test_replicated_dp_routing_matches_per_rank_routing(dist_ctx, monkeypatch):
    """Replicated routing on DP-gathered tokens matches per-rank routing."""
    from vllm_torchtpu.models.ergo import moe as moe_module

    config = _tiny_config(shared_intermediate_size=24, num_experts=8)
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=55)
    moe, _, _ = _rank_moe(
        moe_module, monkeypatch, config, tensors, tp=1, dp=1, tp_rank=0, dp_rank=0
    )
    rng = torch.Generator().manual_seed(56)
    for dtype in (torch.float32, torch.bfloat16):
        x0 = torch.randn(5, config.hidden_size, generator=rng).to(dtype)
        x1 = torch.randn(5, config.hidden_size, generator=rng).to(dtype)
        w0, id0 = moe.route(x0)
        w1, id1 = moe.route(x1)
        w_all, id_all = moe.route(torch.cat([x0, x1], dim=0))
        torch.testing.assert_close(w_all, torch.cat([w0, w1], dim=0), rtol=0, atol=0)
        assert torch.equal(id_all, torch.cat([id0, id1], dim=0))


def test_serpentine_dp_ring_order_one_hop_2x2x4_and_4x4x8():
    """Serpentine DP ordering forms 1-hop torus rings on 2x2x4 and 4x4x8."""
    from vllm_torchtpu.models.ergo.moe import serpentine_dp_ring_order

    def chip_dist(a, b, shape):
        return sum(
            min(abs(ca - cb), dim - abs(ca - cb))
            for ca, cb, dim in zip(a[1:4], b[1:4], shape)
        )

    # 2x2x4 TP8xDP4: world_ranks 0,8,16,24 landed on z = 0, 3, 1, 2 -> [0, 24, 8, 16].
    coords_16 = [(0, 0, 0, 0, 0, 0)] * 32
    for rank, z in ((0, 0), (8, 3), (16, 1), (24, 2)):
        coords_16[rank] = (0, 0, 0, z, 0, z * 8)
    ring_16 = serpentine_dp_ring_order([0, 8, 16, 24], coords_16)
    assert ring_16 == [0, 16, 24, 8]
    assert [coords_16[r][3] for r in ring_16] == [0, 1, 2, 3]
    assert all(
        chip_dist(coords_16[ring_16[i]], coords_16[ring_16[(i + 1) % 4]], (2, 2, 4))
        == 1
        for i in range(4)
    )

    # 2x2x4 TP4xDP8: spans z=0..3 and core=0..1 on the same chip.
    coords_8 = [(0, 0, 0, 0, 0, 0)] * 32
    dp_ranks_8 = [r * 4 for r in range(8)]
    for idx, r in enumerate(dp_ranks_8):
        z, core = divmod(idx ^ 2, 2)
        coords_8[r] = (0, 0, 0, z, core, idx)
    ring_8 = serpentine_dp_ring_order(dp_ranks_8, coords_8)
    assert set(ring_8) == set(dp_ranks_8)
    assert all(
        chip_dist(coords_8[ring_8[i]], coords_8[ring_8[(i + 1) % 8]], (2, 2, 4)) <= 1
        for i in range(8)
    )

    # 4x4x8 TP8xDP32 (128 chips / 256 TCs): 2x2x8 DP subgrid, scrambled hosts.
    coords_128 = [(0, 0, 0, 0, 0, 0)] * 256
    subgrid = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in range(8)]
    dp_ranks_32 = [d * 8 for d in range(32)]
    perm = [(d * 11 + 3) % 32 for d in range(32)]
    for d, p in zip(dp_ranks_32, perm):
        x, y, z = subgrid[p]
        coords_128[d] = (0, x, y, z, 0, p * 8)
    ring_32 = serpentine_dp_ring_order(dp_ranks_32, coords_128)
    assert len(ring_32) == 32 and set(ring_32) == set(dp_ranks_32)
    assert all(
        chip_dist(coords_128[ring_32[i]], coords_128[ring_32[(i + 1) % 32]], (4, 4, 8))
        == 1
        for i in range(32)
    )


def test_dp_ring_process_group_collective_order_and_cache(dist_ctx, monkeypatch):
    """new_group(sort_ranks=False) runs deterministically and leaves dp_group intact."""
    import torch.distributed as dist

    from vllm_torchtpu.models.ergo import moe as moe_module

    monkeypatch.setattr(moe_module, "_DP_RING_GROUP_CACHE", {})
    # 8 ranks = TP2 x DP4; ranks [0,2,4,6] on z=[0,3,1,2], [1,3,5,7] same.
    coords = []
    for dp_idx, z in enumerate((0, 3, 1, 2)):
        for tp_idx in range(2):
            coords.append((0, 0, tp_idx, z, 0, z * 2 + tp_idx))
    dp_group = SimpleNamespace(
        world_size=4,
        ranks=[0, 2, 4, 6],
        rank_in_group=0,
        group_ranks=[[0, 2, 4, 6], [1, 3, 5, 7]],
        device_group="fake_tpu_pg",
        cpu_group="fake_cpu_pg",
    )
    created: list[tuple[list[int], str | None, bool]] = []

    def fake_new_group(ranks, backend=None, sort_ranks=True, **_kwargs):
        created.append((list(ranks), backend, sort_ranks))
        return ("ring_pg", tuple(ranks))

    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_backend", lambda _pg: "tpu_dist")
    monkeypatch.setattr(dist, "new_group", fake_new_group)

    pg1 = moe_module._dp_ring_process_group(dp_group, device_coords=coords)
    pg2 = moe_module._dp_ring_process_group(dp_group, device_coords=coords)
    assert pg1 == ("ring_pg", (0, 4, 6, 2))
    assert pg2 is pg1
    # Created once for all subgroups in deterministic order; cached on 2nd call.
    assert created == [
        ([0, 4, 6, 2], "tpu_dist", False),
        ([1, 5, 7, 3], "tpu_dist", False),
    ]
    assert dp_group.ranks == [0, 2, 4, 6]
    assert dp_group.rank_in_group == 0

    # No-op when dp_size <= 2 or already in 1-hop order.
    small_dp = SimpleNamespace(
        world_size=2,
        group_ranks=[[0, 1]],
        device_group="fake_tpu_pg",
    )
    assert moe_module._dp_ring_process_group(small_dp, device_coords=coords) is None
    ordered_coords = [
        (0, 0, tp_idx, z, 0, z * 2 + tp_idx) for z in range(4) for tp_idx in range(2)
    ]
    assert (
        moe_module._dp_ring_process_group(dp_group, device_coords=ordered_coords)
        is None
    )


@torch.inference_mode()
def test_dp_ring_moe_invariance_under_permuted_ring(dist_ctx, monkeypatch):
    """MoE AG -> route -> experts -> RS is exact over a permuted DP ring."""
    import torch.distributed as dist

    from vllm_torchtpu.models.ergo import moe as moe_module

    dp, tp = 4, 2
    config = _tiny_config(shared_intermediate_size=24, num_experts=8)
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=73)
    rng = torch.Generator().manual_seed(74)
    tokens, hidden = 5, config.hidden_size
    inputs = torch.randn(dp, tokens, hidden, generator=rng).bfloat16()
    inputs[-1] = 0

    single, _, _ = _rank_moe(
        moe_module, monkeypatch, config, tensors, tp=1, dp=1, tp_rank=0, dp_rank=0
    )
    expected = single(inputs.flatten(0, 1)).reshape(dp, tokens, hidden)

    ring_perm = [0, 2, 3, 1]  # Simulates z=[0, 3, 1, 2] -> [0, 16, 24, 8]
    permuted_inputs = inputs[ring_perm].reshape(dp * tokens, hidden)
    ring_pg = "dp_ring_pg"

    # Collect per-rank routed & shared partials in the permuted ring order.
    modules = {}
    for dp_rank in range(dp):
        for tp_rank in range(tp):
            moe, _, _ = _rank_moe(
                moe_module,
                monkeypatch,
                config,
                tensors,
                tp=tp,
                dp=dp,
                tp_rank=tp_rank,
                dp_rank=dp_rank,
            )
            moe.dp_ring_pg = ring_pg
            modules[dp_rank, tp_rank] = moe

    routed_ring_sum = torch.zeros(dp * tokens, hidden, dtype=torch.float32)
    shared_sum = torch.zeros(dp, tokens, hidden, dtype=torch.float32)
    for dp_rank in range(dp):
        for tp_rank in range(tp):
            m = modules[dp_rank, tp_rank]
            w, ids = m.route(permuted_inputs)
            rows = m.experts(permuted_inputs, w, ids)
            routes = m.expert_output_norm(rows, ids)
            routed_ring_sum += (routes.float() * w.unsqueeze(-1)).sum(dim=1)
            shared_sum[dp_rank] += m._shared_expert_partial(inputs[dp_rank]).float()
    routed_ring_chunks = routed_ring_sum.reshape(dp, tokens, hidden)

    for dp_rank in range(dp):
        ring_pos = ring_perm.index(dp_rank)
        for tp_rank in range(tp):
            moe = modules[dp_rank, tp_rank]
            moe.dp_group.all_gather = lambda *a, **k: pytest.fail("must use dp_ring_pg")
            moe.dp_group.reduce_scatter = lambda *a, **k: pytest.fail(
                "must use dp_ring_pg"
            )

            def fake_ag(out, inp, group=None, dp_rank=dp_rank):
                assert group == ring_pg
                torch.testing.assert_close(inp, inputs[dp_rank], rtol=0, atol=0)
                out.copy_(permuted_inputs)

            def fake_rs(out, inp, group=None, ring_pos=ring_pos):
                assert group == ring_pg and inp.dtype == torch.bfloat16
                out.copy_(routed_ring_chunks[ring_pos].to(inp.dtype))

            def fake_ar(val, dp_rank=dp_rank, ring_pos=ring_pos):
                assert val.dtype == torch.float32
                return torch.cat(
                    [routed_ring_chunks[ring_pos], shared_sum[dp_rank]], dim=0
                )

            monkeypatch.setattr(dist, "all_gather_into_tensor", fake_ag)
            monkeypatch.setattr(dist, "reduce_scatter_tensor", fake_rs)
            monkeypatch.setattr(moe_module, "tensor_model_parallel_all_reduce", fake_ar)

            actual = moe(inputs[dp_rank])
            torch.testing.assert_close(actual, expected[dp_rank], rtol=0, atol=0.05)


def test_residual_gate_precomputed_coeffs_match_formula():
    """Precomputed branch/residual buffers match the exact FP32 gate formula."""
    from vllm_torchtpu.models.ergo.layers import ErgoResidualGate

    gate = ErgoResidualGate(6)
    scale = torch.tensor([-30.0, -2.5, 0.0, 1.5, 12.0, 30.0], dtype=torch.float32)
    assert gate.load_weights([("scale", scale)]) == {"scale"}
    assert dict(gate.named_parameters()).keys() == {"scale"}

    rng = torch.Generator().manual_seed(71)
    branch = torch.randn(4, 6, generator=rng, dtype=torch.float32)
    residual = torch.randn(4, 6, generator=rng, dtype=torch.float32)

    branch_gate = scale.sigmoid()
    residual_gate = torch.sqrt((1.0 + branch_gate) * torch.sigmoid(-scale))
    expected = branch_gate * branch + residual_gate * residual
    torch.testing.assert_close(gate(branch, residual), expected, rtol=0, atol=0)


def test_router_bias_selects_but_does_not_weigh():
    from vllm_torchtpu.models.ergo.moe import ErgoMoE

    gate = nn.Module()
    gate.register_buffer("e_score_correction_bias", torch.tensor([-1.0, 1.0, 0.0, 0.0]))
    gate.routed_scaling_factor = 1.7
    gate.use_grouped_topk = False
    # [in, out], as the TPU dense loader stores it; row 0 holds the logits.
    gate.weight = nn.Parameter(torch.zeros(4, 4), requires_grad=False)
    gate.weight.data[0] = torch.tensor([2.0, -2.0, 1.0, 0.0])
    x = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.bfloat16)

    weights, ids = ErgoMoE.route(SimpleNamespace(gate=gate, top_k=2), x)

    assert ids.tolist() == [[1, 2]] and weights.dtype == torch.float32
    scores = [1 / (1 + math.exp(2)), 1 / (1 + math.exp(-1))]
    expected = torch.tensor([[v / sum(scores) * 1.7 for v in scores]])
    torch.testing.assert_close(weights, expected.bfloat16().float(), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        (
            {"parallel": {"pipeline_parallel_size": 2}},
            NotImplementedError,
            "PP, context parallelism",
        ),
        (
            {"parallel": {"prefill_context_parallel_size": 2}},
            NotImplementedError,
            "context parallelism",
        ),
        ({"parallel": {"enable_eplb": True}}, NotImplementedError, "EPLB"),
        (
            {"parallel": {"data_parallel_size": 2}},
            NotImplementedError,
            "--enable-expert-parallel",
        ),
        (
            {
                "parallel": {
                    "enable_expert_parallel": True,
                    "expert_placement_strategy": "round_robin",
                }
            },
            NotImplementedError,
            "linear expert placement",
        ),
        (
            {"parallel": {"enable_expert_parallel": True, "data_parallel_size": 3}},
            ValueError,
            "divisible by TP \\* DP",
        ),
        ({"config": {"tie_word_embeddings": True}}, NotImplementedError, "untied"),
        (
            {"config": {"moe_routing_method": "softmax_topk"}},
            NotImplementedError,
            "sigmoid_topk",
        ),
        ({"config": {"moe_latent_size": 8}}, NotImplementedError, "latent MoE"),
        (
            {"model": {"quantization": "fp8"}},
            NotImplementedError,
            "BF16 and MXFP4 checkpoints only",
        ),
    ],
    ids=[
        "pipeline",
        "context",
        "eplb",
        "dp_without_ep",
        "placement",
        "experts_not_divisible",
        "tied",
        "routing",
        "latent",
        "quantized",
    ],
)
def test_causal_lm_rejects_unsupported_setups(ergo, overrides, error, message):
    config = _tiny_config(**overrides.get("config", {}))
    vllm_config = _vllm_config(
        config, parallel=overrides.get("parallel"), **overrides.get("model", {})
    )
    with pytest.raises(error, match=message):
        ergo.ErgoForCausalLM(vllm_config=vllm_config)


@pytest.mark.tpu_test
@pytest.mark.parametrize("use_ep", [False, True], ids=["single_rank", "ep"])
@torch.inference_mode()
def test_tpu_expert_rows_match_reference(use_ep):
    """Serving path (fused_moe_func rows -> gmm_v2 with relu2_no_mul) against
    the plain-torch expert rows, at the released per-expert widths."""
    from vllm_torchtpu.models.ergo.moe import ErgoRoutedExperts, reference_expert_rows

    config = _tiny_config(
        hidden_size=8192,
        moe_intermediate_size=4096,
        num_experts=8,
        num_experts_per_tok=4,
    )
    ep_size, ep_rank = (2, 1) if use_ep else (1, 0)
    experts = ErgoRoutedExperts(
        config, torch.bfloat16, ep_size=ep_size, ep_rank=ep_rank
    )
    rng = torch.Generator().manual_seed(61)
    stack = {
        "up_proj": (torch.randn(8, 8192, 4096, generator=rng) / 90).bfloat16(),
        "down_proj": (torch.randn(8, 4096, 8192, generator=rng) / 64).bfloat16(),
    }
    assert experts.load_weights(stack.items()) == {"up_proj", "down_proj"}
    x = torch.randn(37, 8192, generator=rng).bfloat16()
    x[-1] = 0
    ids = torch.rand(37, 8, generator=rng).argsort(-1)[:, :4].int()
    weights = torch.rand(37, 4, generator=rng) + 0.1
    expected = reference_expert_rows(
        x, ids, experts.up_proj, experts.down_proj, experts.first_expert
    )

    experts.to("tpu")
    actual = experts(x.to("tpu"), weights.to("tpu"), ids.to("tpu")).cpu()

    # Only FP32 summation order changes BF16 rows.
    torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=2**-5)
    assert actual[-1].count_nonzero() == 0


def _mxfp4_random_tensor(
    experts: int,
    out_dim: int,
    in_dim: int,
    rng: torch.Generator,
    scale_low: int = 118,
    scale_high: int = 124,
):
    """Random MXFP4 packed uint8 [E, out, in/2] + E8M0 uint8 [E, out, in/32]."""
    assert in_dim % 32 == 0
    packed = torch.randint(
        0, 256, (experts, out_dim, in_dim // 2), generator=rng, dtype=torch.uint8
    )
    scale = torch.randint(
        scale_low,
        scale_high,
        (experts, out_dim, in_dim // 32),
        generator=rng,
        dtype=torch.uint8,
    )
    return packed, scale


def _mxfp4_checkpoint(config: ErgoConfig, dtype: torch.dtype, seed: int):
    """MXFP4 checkpoint + its dequantized BF16 reference copy."""
    from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed

    rng = torch.Generator().manual_seed(seed)
    ckpt = _checkpoint(config, dtype, seed)
    ref_ckpt = dict(ckpt)
    for layer_idx in range(config.num_hidden_layers):
        if not config.is_moe_layer(layer_idx):
            continue
        ff = f"layers.{layer_idx}.feed_forward"
        experts, inter, hidden = (
            config.num_experts,
            config.moe_intermediate_size,
            config.hidden_size,
        )
        up_u8, up_s = _mxfp4_random_tensor(experts, inter, hidden, rng)
        down_u8, down_s = _mxfp4_random_tensor(experts, hidden, inter, rng)
        ckpt.pop(f"{ff}.up_proj")
        ckpt.pop(f"{ff}.down_proj")
        ckpt[f"{ff}.up_proj"] = up_u8
        ckpt[f"{ff}.up_proj_scale"] = up_s
        ckpt[f"{ff}.down_proj"] = down_u8
        ckpt[f"{ff}.down_proj_scale"] = down_s
        ref_ckpt[f"{ff}.up_proj"] = dequantize_mxfp4_packed(
            up_u8, up_s, axis=-1, out_dtype=dtype
        ).transpose(1, 2)
        ref_ckpt[f"{ff}.down_proj"] = dequantize_mxfp4_packed(
            down_u8, down_s, axis=-1, out_dtype=dtype
        ).transpose(1, 2)
    return ckpt, ref_ckpt


@torch.inference_mode()
def test_mxfp4_logits_match_transcribed_reference(ergo):
    """MXFP4 ErgoForCausalLM matches reference streams and logits."""
    config = _tiny_config(hidden_size=32, moe_intermediate_size=32)
    ckpt, ref_ckpt = _mxfp4_checkpoint(config, torch.bfloat16, seed=81)
    lm = _build(
        ergo.ErgoForCausalLM,
        torch.bfloat16,
        vllm_config=_vllm_config(config, torch.bfloat16, quantization="mxfp4"),
    )
    _load(lm, ckpt)
    positions = torch.arange(len(_INPUT_IDS))
    expected_streams = reference.reference_hidden_states(config, ref_ckpt, _INPUT_IDS)
    stream = lm.embed_input_ids(_INPUT_IDS)
    for layer, expected in zip(lm.model.layers, expected_streams[1:]):
        stream = layer(positions, stream)
        torch.testing.assert_close(stream, expected, rtol=0, atol=1e-2)

    hidden = lm(_INPUT_IDS, positions)
    logits = lm.compute_logits(hidden)
    expected_logits = reference.reference_logits(config, ref_ckpt, _INPUT_IDS)
    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=2**-4 + 2e-2)
    assert (logits.argmax(-1) == expected_logits.argmax(-1)).all()


def test_released_mxfp4_checkpoint_tensors_map_onto_the_model(dist_ctx):
    """All 1,275 tensors of Amazon-FMR/Ergo (MXFP4) map 1-to-1 on meta device."""
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    from vllm_torchtpu.models.ergo import model

    bf16_released = json.loads((_HERE / "ergo_bf16_tensors.json").read_text())[
        "tensors"
    ]
    released: dict[str, list] = {}
    for name, (dtype, shape) in bf16_released.items():
        if name.endswith(".feed_forward.up_proj"):
            experts, hidden, inter = shape
            released[name] = ["U8", [experts, inter, hidden // 2]]
            released[f"{name}_scale"] = ["U8", [experts, inter, hidden // 32]]
        elif name.endswith(".feed_forward.down_proj"):
            experts, inter, hidden = shape
            released[name] = ["U8", [experts, hidden, inter // 2]]
            released[f"{name}_scale"] = ["U8", [experts, hidden, inter // 32]]
        else:
            released[name] = [dtype, shape]

    config = ErgoConfig.from_json_file(_HERE / "ergo_bf16_config.json")
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
    with (
        set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))),
        torch.device("meta"),
    ):
        lm = _build(
            model.ErgoForCausalLM,
            torch.bfloat16,
            vllm_config=_vllm_config(config, quantization="mxfp4"),
        )
        params = dict(lm.named_parameters())
        mapped = lm.hf_to_vllm_mapper.apply(
            (name, torch.empty(shape, dtype=dtypes[dtype]))
            for name, (dtype, shape) in released.items()
        )
        seen = set()
        for (source, _), (name, tensor) in zip(released.items(), mapped):
            if source.endswith(model._IN_OUT_SUFFIXES):
                tensor = tensor.t()
            assert name in params, f"{source} -> {name} is not a parameter"
            assert tensor.shape == params[name].shape, source
            assert tensor.dtype == params[name].dtype or source.endswith(
                ".gate_kernel"
            ), source
            assert lm.is_stacked_expert_weight(source) == (
                tensor.dim() == 3 and tensor.shape[0] == config.num_experts
            ), source
            seen.add(name)
    assert seen == set(params)
    assert len(seen) == len(released) == 1275


def test_mxfp4_unpack_and_e8m0_scale_match_dequant():
    """K-major FP4 unpack + E8M0->FP32 kernel scales match CPU reference dequant."""
    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.layers.core.fused_moe_gmm import unpack_fp4_to_e2m1
    from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed
    from vllm_torchtpu.models.ergo.moe import _mxfp4_to_kernel_scale

    rng = torch.Generator().manual_seed(83)
    packed_u8, scale_u8 = _mxfp4_random_tensor(4, 32, 64, rng)
    # Include byte 0 (subnormal 2**-127) in scale edge cases.
    scale_u8[0, 0, 0] = 0

    expected = dequantize_mxfp4_packed(
        packed_u8, scale_u8, axis=-1, out_dtype=torch.float32
    ).transpose(1, 2)
    with jax.default_device(jax.devices("cpu")[0]):
        kmajor_fp4 = jax.device_get(unpack_fp4_to_e2m1(jnp.asarray(packed_u8.numpy())))
    scale_4d = _mxfp4_to_kernel_scale(scale_u8)
    assert scale_4d.shape == (4, 64 // 32, 1, 32)
    actual = (
        torch.from_numpy(kmajor_fp4.astype("float32")).reshape(4, 2, 32, 32) * scale_4d
    ).reshape(4, 64, 32)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_e8m0_to_packed_bf16_bits_and_kernel_scale_flag(monkeypatch):
    """Packed int32 E8M0 pairs match bf16 cast of fp32 bits for all 256 codes."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.core.quantization import (
        e8m0_to_fp32_bits,
        e8m0_to_packed_bf16_bits,
        packed_bf16_bits_to_fp32,
    )
    from vllm_torchtpu.models.ergo.moe import _mxfp4_to_kernel_scale

    u8 = torch.arange(256, dtype=torch.uint8)
    expected_fp32 = e8m0_to_fp32_bits(u8)
    expected_bf16 = expected_fp32.to(torch.bfloat16)
    packed_i32 = e8m0_to_packed_bf16_bits(u8)
    assert packed_i32.dtype == torch.int32
    assert bool((packed_i32 >= 0).all())
    pairs = packed_i32.view(torch.bfloat16).reshape(256, 2)
    assert torch.equal(pairs[:, 0].view(torch.int16), expected_bf16.view(torch.int16))
    assert torch.equal(pairs[:, 1].view(torch.int16), expected_bf16.view(torch.int16))
    unpacked_fp32 = packed_bf16_bits_to_fp32(packed_i32)
    assert unpacked_fp32.dtype == torch.float32
    assert torch.equal(unpacked_fp32.view(torch.int32), expected_fp32.view(torch.int32))

    rng = torch.Generator().manual_seed(91)
    scale_u8 = torch.randint(0, 255, (4, 32, 2), dtype=torch.uint8, generator=rng)
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_GMM_PACKED_BF16_SCALE", False)
    f32_4d = _mxfp4_to_kernel_scale(scale_u8)
    assert f32_4d.dtype == torch.float32
    assert f32_4d.shape == (4, 2, 1, 32)

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_GMM_PACKED_BF16_SCALE", True)
    i32_4d = _mxfp4_to_kernel_scale(scale_u8)
    assert i32_4d.dtype == torch.int32
    assert i32_4d.shape == (4, 2, 1, 32)
    decoded_pairs = i32_4d.view(torch.bfloat16).reshape(4, 2, 32, 2)
    expected_4d = f32_4d.to(torch.bfloat16).squeeze(2)
    assert torch.equal(
        decoded_pairs[:, :, :, 0].view(torch.int16), expected_4d.view(torch.int16)
    )
    assert torch.equal(
        decoded_pairs[:, :, :, 1].view(torch.int16), expected_4d.view(torch.int16)
    )


@pytest.mark.parametrize("sliced", [False, True], ids=["full_stack", "local_rows"])
def test_ep_rank_loads_and_runs_only_its_mxfp4_experts(sliced):
    """EP rank slices MXFP4 weights and E8M0 scales and masks non-local experts."""
    from vllm_torchtpu.models.ergo.moe import ErgoRoutedExperts

    config, ep = _tiny_config(hidden_size=32, moe_intermediate_size=32), 4
    ckpt, ref_ckpt = _mxfp4_checkpoint(config, torch.bfloat16, seed=85)
    prefix = "layers.1.feed_forward."
    tensors = {
        k.removeprefix(prefix): v for k, v in ckpt.items() if k.startswith(prefix)
    }
    ref_tensors = {
        k.removeprefix(prefix): v for k, v in ref_ckpt.items() if k.startswith(prefix)
    }
    x = torch.randn(5, 32, generator=torch.Generator().manual_seed(86)).bfloat16()
    ids = torch.tensor([[0, 7], [3, 2], [5, 5], [6, 1], [4, 0]])
    expected = _reference_rows(x, ids, ref_tensors)
    count = config.num_experts // ep
    for rank in range(ep):
        experts = ErgoRoutedExperts(
            config, torch.bfloat16, ep_size=ep, ep_rank=rank, quantization="mxfp4"
        )
        start = rank * count
        assert experts.up_proj.shape == (count, 32, 16)
        assert experts.up_proj_scale.shape == (count, 32, 1)
        names = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale")
        stack = {n: tensors[n] for n in names}
        if sliced:
            stack = {k: v[start : start + count] for k, v in stack.items()}
        assert experts.load_weights(stack.items()) == set(names)
        owned = (ids >= start) & (ids < start + count)
        rows = experts(x, torch.ones(ids.shape), ids)
        torch.testing.assert_close(
            rows, expected.masked_fill(~owned[..., None], 0), rtol=0, atol=0
        )


def test_safetensors_ep_slicing_covers_mxfp4_weights_and_scales(tmp_path, monkeypatch):
    """Safetensors EP slicing trims up/down_proj and their _scale tensors alike."""
    from safetensors.torch import save_file

    from vllm_torchtpu import model_loader_patches
    from vllm_torchtpu.models.ergo.model import ErgoForCausalLM

    rng = torch.Generator().manual_seed(87)
    up_u8, up_s = _mxfp4_random_tensor(8, 32, 64, rng)
    down_u8, down_s = _mxfp4_random_tensor(8, 64, 32, rng)
    tensors = {
        "layers.1.feed_forward.up_proj": up_u8,
        "layers.1.feed_forward.up_proj_scale": up_s,
        "layers.1.feed_forward.down_proj": down_u8,
        "layers.1.feed_forward.down_proj_scale": down_s,
        "layers.1.feed_forward.expert_output_norm.scale": torch.ones(8, 64),
    }
    shard = str(tmp_path / "model-00001-of-00001.safetensors")
    save_file(tensors, shard)
    monkeypatch.setattr(
        model_loader_patches,
        "_stacked_expert_predicate",
        ErgoForCausalLM.is_stacked_expert_weight,
    )
    loaded = dict(
        model_loader_patches._iter_local_expert_rows([shard], local_expert_ids={2, 3})
    )
    for k in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
        full_k = f"layers.1.feed_forward.{k}"
        assert torch.equal(loaded[full_k], tensors[full_k][2:4])
    assert torch.equal(
        loaded["layers.1.feed_forward.expert_output_norm.scale"],
        tensors["layers.1.feed_forward.expert_output_norm.scale"],
    )


def test_compact_norm_mxfp4_matches_rows_norm_sum():
    """MXFP4 compact-row ExpertOutputNorm + weighted sum matches full rows+norm."""
    from vllm_torchtpu.models.ergo.layers import ErgoExpertOutputNorm
    from vllm_torchtpu.models.ergo.moe import ErgoRoutedExperts

    config = _tiny_config(hidden_size=32, moe_intermediate_size=32)
    ep = 4
    ckpt, _ = _mxfp4_checkpoint(config, torch.bfloat16, seed=89)
    prefix = "layers.1.feed_forward."
    tensors = {
        k.removeprefix(prefix): v for k, v in ckpt.items() if k.startswith(prefix)
    }
    x = torch.randn(7, 32, generator=torch.Generator().manual_seed(90)).bfloat16()
    ids = torch.tensor([[0, 7], [3, 2], [5, 5], [6, 1], [4, 0], [7, 3], [2, 6]])
    weights = (
        torch.softmax(
            torch.randn(7, 2, generator=torch.Generator().manual_seed(91)), dim=-1
        )
        .bfloat16()
        .float()
    )
    weight_names = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale")

    full_experts = ErgoRoutedExperts(
        config, torch.bfloat16, ep_size=1, ep_rank=0, quantization="mxfp4"
    )
    full_experts.load_weights({k: tensors[k] for k in weight_names}.items())
    full_norm = ErgoExpertOutputNorm(
        config.num_experts, config.hidden_size, config.rms_norm_eps
    )
    full_norm.load_weights([("scale", tensors["expert_output_norm.scale"])])
    rows = full_experts(x, weights, ids)
    expected = (
        (full_norm(rows, ids).float() * weights.unsqueeze(-1)).sum(dim=1).to(x.dtype)
    )
    compact = full_experts(
        x,
        weights,
        ids,
        expert_output_scale=full_norm.scale,
        expert_output_norm_eps=full_norm.eps,
    )
    torch.testing.assert_close(compact, expected, rtol=0, atol=0)

    count = config.num_experts // ep
    rank_sum = torch.zeros_like(expected, dtype=torch.float32)
    for rank in range(ep):
        start = rank * count
        experts = ErgoRoutedExperts(
            config,
            torch.bfloat16,
            ep_size=ep,
            ep_rank=rank,
            quantization="mxfp4",
            norm_eps=config.rms_norm_eps,
        )
        experts.load_weights(
            {k: tensors[k][start : start + count] for k in weight_names}.items()
        )
        norm = ErgoExpertOutputNorm(
            config.num_experts,
            config.hidden_size,
            config.rms_norm_eps,
            first_expert=experts.first_expert,
            local_num_experts=count,
        )
        norm.load_weights([("scale", tensors["expert_output_norm.scale"])])
        rank_sum += experts(
            x,
            weights,
            ids,
            expert_output_scale=norm.scale,
            expert_output_norm_eps=norm.eps,
        ).float()
    torch.testing.assert_close(rank_sum.to(x.dtype), expected, rtol=0, atol=0.05)


@pytest.mark.tpu_test
@pytest.mark.parametrize("quantization", [None, "mxfp4"], ids=["bf16", "mxfp4"])
@pytest.mark.parametrize("use_ep", [False, True], ids=["single_rank", "ep"])
@torch.inference_mode()
def test_tpu_compact_norm_moe_matches_rows_norm_sum(quantization, use_ep):
    """TPU compact-row ExpertOutputNorm + combine matches rows+norm for BF16/MXFP4."""
    from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed
    from vllm_torchtpu.models.ergo.layers import ErgoExpertOutputNorm
    from vllm_torchtpu.models.ergo.moe import ErgoRoutedExperts, reference_expert_rows

    config = _tiny_config(
        hidden_size=256,
        moe_intermediate_size=256,
        num_experts=8,
        num_experts_per_tok=4,
    )
    ep_size, ep_rank = (2, 1) if use_ep else (1, 0)
    rng = torch.Generator().manual_seed(93)
    experts = ErgoRoutedExperts(
        config,
        torch.bfloat16,
        ep_size=ep_size,
        ep_rank=ep_rank,
        quantization=quantization,
        norm_eps=config.rms_norm_eps,
    )
    if quantization == "mxfp4":
        up_u8, up_s = _mxfp4_random_tensor(
            8, 256, 256, rng, scale_low=118, scale_high=124
        )
        down_u8, down_s = _mxfp4_random_tensor(
            8, 256, 256, rng, scale_low=118, scale_high=124
        )
        stack = {
            "up_proj": up_u8,
            "up_proj_scale": up_s,
            "down_proj": down_u8,
            "down_proj_scale": down_s,
        }
        up_ref = dequantize_mxfp4_packed(
            up_u8, up_s, axis=-1, out_dtype=torch.bfloat16
        ).transpose(1, 2)
        down_ref = dequantize_mxfp4_packed(
            down_u8, down_s, axis=-1, out_dtype=torch.bfloat16
        ).transpose(1, 2)
    else:
        up_bf16 = (torch.randn(8, 256, 256, generator=rng) / 16).bfloat16()
        down_bf16 = (torch.randn(8, 256, 256, generator=rng) / 16).bfloat16()
        stack = {"up_proj": up_bf16, "down_proj": down_bf16}
        up_ref, down_ref = up_bf16, down_bf16
    experts.load_weights(stack.items())

    norm_scale = (1.0 + 0.1 * torch.randn(8, 256, generator=rng)).float()
    norm = ErgoExpertOutputNorm(
        config.num_experts,
        config.hidden_size,
        config.rms_norm_eps,
        first_expert=experts.first_expert,
        local_num_experts=experts.up_proj.shape[0],
    )
    norm.load_weights([("scale", norm_scale)])

    x = torch.randn(37, 256, generator=rng).bfloat16()
    x[-1] = 0
    ids = torch.rand(37, 8, generator=rng).argsort(-1)[:, :4].int()
    weights = (torch.rand(37, 4, generator=rng) + 0.1).bfloat16().float()
    count = config.num_experts // ep_size
    ref_rows = reference_expert_rows(
        x,
        ids,
        up_ref[experts.first_expert : experts.first_expert + count],
        down_ref[experts.first_expert : experts.first_expert + count],
        experts.first_expert,
    )
    expected = (
        (norm(ref_rows, ids).float() * weights.unsqueeze(-1)).sum(dim=1).bfloat16()
    )

    experts.to("tpu")
    experts.process_weights_after_loading()
    norm.to("tpu")
    actual = experts(
        x.to("tpu"),
        weights.to("tpu"),
        ids.to("tpu"),
        expert_output_scale=norm.scale,
        expert_output_norm_eps=norm.eps,
    ).cpu()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2**-4)
    assert actual[-1].count_nonzero() == 0


@pytest.mark.parametrize("quantization", [None, "mxfp4"], ids=["bf16", "mxfp4"])
def test_ep256_one_local_expert_per_rank_loading_and_parity(quantization):
    """EP=256 (1 local expert/rank) loads [1, ...] slices and matches ep=1."""
    from vllm_torchtpu.models.ergo.layers import ErgoExpertOutputNorm
    from vllm_torchtpu.models.ergo.moe import ErgoRoutedExperts

    config = _tiny_config(
        hidden_size=32,
        moe_intermediate_size=32,
        num_experts=256,
        num_experts_per_tok=8,
    )
    ep = 256
    if quantization == "mxfp4":
        ckpt, _ = _mxfp4_checkpoint(config, torch.bfloat16, seed=101)
        weight_names = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale")
    else:
        ckpt = _checkpoint(config, torch.bfloat16, seed=101)
        weight_names = ("up_proj", "down_proj")
    prefix = "layers.1.feed_forward."
    tensors = {
        k.removeprefix(prefix): v for k, v in ckpt.items() if k.startswith(prefix)
    }

    x = torch.randn(3, 32, generator=torch.Generator().manual_seed(102)).bfloat16()
    ids = torch.tensor(
        [
            [0, 1, 7, 31, 64, 127, 200, 255],
            [2, 5, 19, 42, 88, 133, 211, 254],
            [0, 3, 19, 64, 100, 150, 222, 255],
        ]
    )
    weights = (
        torch.softmax(
            torch.randn(3, 8, generator=torch.Generator().manual_seed(103)), dim=-1
        )
        .bfloat16()
        .float()
    )

    full_experts = ErgoRoutedExperts(
        config, torch.bfloat16, ep_size=1, ep_rank=0, quantization=quantization
    )
    full_experts.load_weights({k: tensors[k] for k in weight_names}.items())
    full_norm = ErgoExpertOutputNorm(
        config.num_experts, config.hidden_size, config.rms_norm_eps
    )
    full_norm.load_weights([("scale", tensors["expert_output_norm.scale"])])
    expected = full_experts(
        x,
        weights,
        ids,
        expert_output_scale=full_norm.scale,
        expert_output_norm_eps=full_norm.eps,
    )

    active_ids = set(ids.flatten().tolist())
    rank_sum = torch.zeros_like(expected, dtype=torch.float32)
    for rank in range(ep):
        experts = ErgoRoutedExperts(
            config,
            torch.bfloat16,
            ep_size=ep,
            ep_rank=rank,
            quantization=quantization,
            norm_eps=config.rms_norm_eps,
        )
        assert experts.first_expert == rank
        assert experts.experts_start.item() == rank
        assert experts.up_proj.shape[0] == 1
        assert experts.down_proj.shape[0] == 1
        experts.load_weights(
            {k: tensors[k][rank : rank + 1] for k in weight_names}.items()
        )
        if rank in (0, 255):
            # Also verify full [256, ...] -> [1, ...] slicing on boundary ranks.
            experts.load_weights({k: tensors[k] for k in weight_names}.items())
        norm = ErgoExpertOutputNorm(
            config.num_experts,
            config.hidden_size,
            config.rms_norm_eps,
            first_expert=experts.first_expert,
            local_num_experts=1,
        )
        assert norm.scale.shape == (1, config.hidden_size)
        norm.load_weights([("scale", tensors["expert_output_norm.scale"])])
        assert norm.scale.shape == (1, config.hidden_size)
        out = experts(
            x,
            weights,
            ids,
            expert_output_scale=norm.scale,
            expert_output_norm_eps=norm.eps,
        )
        if rank not in active_ids:
            assert out.count_nonzero() == 0
        rank_sum += out.float()

    torch.testing.assert_close(rank_sum.to(x.dtype), expected, rtol=0, atol=0.1)


def test_ep256_stacked_slicing_and_gmm_single_expert_inputs(tmp_path, monkeypatch):
    """Safetensors 1-row slicing, 256-TC v7x topology, and E_local=1 gmm_v2 inputs."""
    import jax
    import jax.numpy as jnp
    from safetensors.torch import save_file

    from vllm_torchtpu import model_loader_patches
    from vllm_torchtpu.kernels.megablox import gmm_v2
    from vllm_torchtpu.layers.core import fused_moe_gmm
    from vllm_torchtpu.models.ergo.model import ErgoForCausalLM
    from vllm_torchtpu.platforms.tpu_platform import get_tpu_multihost_topology

    assert get_tpu_multihost_topology(256, device_name="TPU v7") == "4,4,8,2"

    rng = torch.Generator().manual_seed(104)
    up_u8, up_s = _mxfp4_random_tensor(256, 32, 64, rng)
    down_u8, down_s = _mxfp4_random_tensor(256, 64, 32, rng)
    tensors = {
        "layers.1.feed_forward.up_proj": up_u8,
        "layers.1.feed_forward.up_proj_scale": up_s,
        "layers.1.feed_forward.down_proj": down_u8,
        "layers.1.feed_forward.down_proj_scale": down_s,
    }
    shard = str(tmp_path / "model-00001-of-00001.safetensors")
    save_file(tensors, shard)
    monkeypatch.setattr(
        model_loader_patches,
        "_stacked_expert_predicate",
        ErgoForCausalLM.is_stacked_expert_weight,
    )

    class _FakeSafetensorsPyTorch:
        @staticmethod
        def SafetensorMetadata(name, info):
            return SimpleNamespace(
                name=name,
                shape=info["shape"],
                dtype=info["dtype"],
                data_offsets=info["data_offsets"],
            )

    for rank in (0, 137, 255):
        local_ids = {rank}
        start, stop = model_loader_patches._local_expert_rows(local_ids)
        assert (start, stop) == (rank, rank + 1)
        loaded = dict(model_loader_patches._iter_local_expert_rows([shard], local_ids))
        for k, full_t in tensors.items():
            assert loaded[k].shape == (1, *full_t.shape[1:])
            assert torch.equal(loaded[k], full_t[rank : rank + 1])

        fake_meta = SimpleNamespace(
            name="layers.1.feed_forward.up_proj",
            shape=list(up_u8.shape),
            dtype="U8",
        )
        full_bytes = up_u8.numel() * up_u8.element_size()
        sliced_meta, row_offset, slice_size = (
            model_loader_patches._slice_stacked_tensor_meta(
                _FakeSafetensorsPyTorch, fake_meta, full_bytes, start, stop
            )
        )
        row_bytes = full_bytes // 256
        assert row_offset == rank * row_bytes
        assert slice_size == row_bytes
        assert sliced_meta.shape == [1, *up_u8.shape[1:]]

    # JAX routing prep + gmm_v2 input validation with E_local=1 (both active and empty).
    monkeypatch.setattr(
        gmm_v2.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(num_lanes=128),
    )
    monkeypatch.setattr(gmm_v2, "_get_lhs_sublane_size", lambda *_a, **_k: 8)
    hidden = jax.random.normal(jax.random.PRNGKey(0), (4, 64), dtype=jnp.bfloat16)
    rhs = jnp.zeros((1, 64, 32), dtype=jnp.bfloat16)
    for local_ids_arr, expected_count in (
        (
            jnp.array(
                [
                    [0, -1, -1, -1, -1, -1, -1, -1],
                    [-1, -1, -1, -1, 0, -1, -1, -1],
                    [-1] * 8,
                    [-1] * 8,
                ]
            ),
            2,
        ),
        (jnp.full((4, 8), -1, dtype=jnp.int32), 0),
    ):
        w = jnp.ones((4, 8), dtype=jnp.float32)
        _, group_sizes, _, _, _, _ = fused_moe_gmm.prepare_routed_gmm_inputs(
            hidden,
            local_ids_arr,
            w,
            local_num_experts=1,
            topk=8,
            use_ep=True,
            use_sparse_core=False,
        )
        assert group_sizes.shape == (1,)
        assert int(group_sizes[0]) == expected_count
        dims = gmm_v2.validate_inputs(
            hidden,
            rhs,
            None,
            None,
            group_sizes,
            jnp.array([0], dtype=jnp.int32),
        )
        assert dims.size_group == 1 and dims.size_lhs_group == 1


def _run_tp_threads(tp: int, mock: TPCollectiveMock, fn) -> None:
    errors: list[Exception | None] = [None] * tp

    def worker(rank: int) -> None:
        try:
            mock.rank.value = rank
            fn(rank)
        except Exception as exc:
            errors[rank] = exc
            mock.barrier.abort()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
        assert not thread.is_alive()
    if any(errors):
        real_err = next(
            (
                e
                for e in errors
                if e is not None and not isinstance(e, threading.BrokenBarrierError)
            ),
            None,
        )
        raise real_err or next(e for e in errors if e is not None)


def _build_tp_causal_lms(
    ergo,
    moe_module,
    monkeypatch,
    config,
    ckpt,
    *,
    tp: int,
    dtype: torch.dtype = torch.bfloat16,
    use_ep: bool = True,
):
    from vllm.distributed import parallel_state

    lms = []
    vllm_cfg = _vllm_config(
        config,
        dtype,
        parallel={"enable_expert_parallel": use_ep},
    )
    for rank in range(tp):
        monkeypatch.setattr(
            parallel_state, "_TP", SimpleNamespace(world_size=tp, rank_in_group=rank)
        )
        monkeypatch.setattr(
            ergo, "get_tensor_model_parallel_world_size", lambda t=tp: t
        )
        monkeypatch.setattr(ergo, "get_tensor_model_parallel_rank", lambda r=rank: r)
        monkeypatch.setattr(
            moe_module, "get_tensor_model_parallel_world_size", lambda t=tp: t
        )
        monkeypatch.setattr(
            moe_module, "get_tensor_model_parallel_rank", lambda r=rank: r
        )
        monkeypatch.setattr(moe_module, "get_dp_group", lambda: None)
        lm = _build(ergo.ErgoForCausalLM, dtype, vllm_config=vllm_cfg)
        _load(lm, ckpt)
        lms.append(lm)
    return lms


def _patch_ergo_collectives(ergo, moe_module, monkeypatch, mock: TPCollectiveMock):
    from vllm.distributed import parallel_state

    from vllm_torchtpu.layers.adapter import dense_sequence_parallel

    tp_group = SimpleNamespace(
        world_size=mock.tp_size,
        rank_in_group=0,
        all_reduce=mock.all_reduce,
        all_gather=mock.all_gather,
        reduce_scatter=mock.reduce_scatter,
    )
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    monkeypatch.setattr(ergo, "tensor_model_parallel_all_reduce", mock.all_reduce)
    monkeypatch.setattr(
        ergo, "tensor_model_parallel_reduce_scatter", mock.reduce_scatter
    )
    monkeypatch.setattr(moe_module, "tensor_model_parallel_all_reduce", mock.all_reduce)
    monkeypatch.setattr(
        moe_module, "tensor_model_parallel_reduce_scatter", mock.reduce_scatter
    )
    monkeypatch.setattr(
        dense_sequence_parallel, "tensor_model_parallel_all_gather", mock.all_gather
    )


@pytest.mark.parametrize(
    ("tp", "dtype", "atol"),
    [
        (2, torch.bfloat16, 0.1),
        (4, torch.float32, 1e-3),
    ],
    ids=["tp2-bf16", "tp4-fp32"],
)
@pytest.mark.parametrize("sharded", [True, False], ids=["sp", "replicated"])
@pytest.mark.parametrize("aux_layers", [(), (0, 2, 5)], ids=["no_aux", "with_aux"])
@torch.inference_mode()
def test_sequence_parallel_matches_single_rank(
    ergo, monkeypatch, tp, dtype, atol, sharded, aux_layers
):
    """Multi-rank ErgoForCausalLM with SP matches TP=1 reference and aux states."""
    from vllm_torchtpu.compilation import shape_variants
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel
    from vllm_torchtpu.models.ergo import moe as moe_module

    monkeypatch.setenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", "0")
    config = _tiny_config(
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        shared_intermediate_size=24,
    )
    ckpt = _checkpoint(config, dtype, seed=91)
    tokens = 16
    input_ids = torch.arange(tokens) % config.vocab_size
    positions = torch.arange(tokens)

    ref_lm = _build(
        ergo.ErgoForCausalLM,
        dtype,
        vllm_config=_vllm_config(config, dtype),
    )
    _load(ref_lm, ckpt)
    ref_lm.set_aux_hidden_state_layers(aux_layers)
    ref_result = ref_lm(input_ids, positions)

    lms = _build_tp_causal_lms(
        ergo, moe_module, monkeypatch, config, ckpt, tp=tp, dtype=dtype
    )
    for lm in lms:
        lm.set_aux_hidden_state_layers(aux_layers)

    monkeypatch.setattr(
        dense_sequence_parallel,
        "MIN_TOKENS_PER_RANK",
        4 if sharded else tokens + 1,
    )
    mock = TPCollectiveMock(tp)
    _patch_ergo_collectives(ergo, moe_module, monkeypatch, mock)

    rank_results: list[object] = [None] * tp

    def run_rank(rank: int) -> None:
        rank_results[rank] = lms[rank](input_ids, positions)

    with shape_variants.warmup():
        _run_tp_threads(tp, mock, run_rank)

    for res in rank_results:
        if aux_layers:
            out, aux = res  # type: ignore[misc]
            ref_out, ref_aux = ref_result
            torch.testing.assert_close(out, ref_out, rtol=0, atol=atol)
            assert len(aux) == len(ref_aux)
            for actual_h, expected_h in zip(aux, ref_aux):
                torch.testing.assert_close(actual_h, expected_h, rtol=0, atol=atol)
        else:
            torch.testing.assert_close(res, ref_result, rtol=0, atol=atol)

    num_layers = config.num_hidden_layers
    moe_layers = num_layers - config.num_dense_blocks
    if sharded:
        # Only VocabParallelEmbedding uses all_reduce; decoder layers use RS + AG.
        assert mock.calls == {
            "all_reduce": 1,
            "reduce_scatter": 2 * config.num_dense_blocks + 3 * moe_layers,
            "all_gather": 2 * num_layers + 1 + (1 if aux_layers else 0),
        }
    else:
        assert mock.calls == {
            "all_reduce": 1 + 2 * num_layers,
            "reduce_scatter": 0,
            "all_gather": 0,
        }


def test_sequence_parallel_trace_signatures_match(ergo, monkeypatch):
    """Dense + MoE SP and non-SP buckets share one signature and fingerprint."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.compilation import graph_fingerprint, shape_variants
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel, token_padding
    from vllm_torchtpu.models.ergo import moe as moe_module

    tp = 2
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", "1")
    monkeypatch.setattr(dense_sequence_parallel, "MIN_TOKENS_PER_RANK", 4)
    config = _tiny_config(
        num_hidden_layers=2,
        num_dense_blocks=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        shared_intermediate_size=24,
    )
    ckpt = _checkpoint(config, torch.bfloat16, seed=92)
    lms = _build_tp_causal_lms(
        ergo, moe_module, monkeypatch, config, ckpt, tp=tp, use_ep=True
    )
    for lm in lms:
        lm.set_aux_hidden_state_layers((0, 1, 2))
        moe_layer = lm.model.layers[1].feed_forward
        monkeypatch.setattr(
            moe_layer, "_cpu_ep_all_to_all", lambda x_shard, _w, _i: x_shard.clone()
        )

    tp_group = SimpleNamespace(
        world_size=tp,
        rank_in_group=0,
        all_reduce=lambda x: x,
        all_gather=lambda x, dim=0: x.repeat(tp, 1),
        reduce_scatter=lambda x, dim=0: x.narrow(dim, 0, x.shape[dim] // tp),
    )
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    monkeypatch.setattr(ergo, "tensor_model_parallel_all_reduce", tp_group.all_reduce)
    monkeypatch.setattr(
        ergo, "tensor_model_parallel_reduce_scatter", tp_group.reduce_scatter
    )
    monkeypatch.setattr(
        moe_module, "tensor_model_parallel_all_reduce", tp_group.all_reduce
    )
    monkeypatch.setattr(
        moe_module, "tensor_model_parallel_reduce_scatter", tp_group.reduce_scatter
    )
    monkeypatch.setattr(moe_module, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(
        dense_sequence_parallel, "tensor_model_parallel_all_gather", tp_group.all_gather
    )

    def trace_rank(rank: int, max_len: int, buckets: tuple[int, ...]):
        signatures: list[tuple[object, ...]] = []
        fingerprints: list[str | None] = []
        state = token_padding.TokenPaddingState.create(max_len, torch.device("cpu"))
        state.update(3, max_len)
        token_padding.set_padding_state(state)

        def capture_backend(gm: torch.fx.GraphModule, _example_inputs: object):
            signatures.append(shape_variants.graph_signature(gm))
            fingerprints.append(graph_fingerprint._graph_fingerprint(gm))
            out_nodes = [n for n in gm.graph.nodes if n.op == "output"]
            n_out = len(out_nodes[0].args[0])
            return lambda *_args: tuple(
                torch.zeros(1, config.hidden_size, dtype=torch.bfloat16)
                for _ in range(n_out)
            )

        try:
            with shape_variants.warmup():
                for num_tokens in buckets:
                    torch._dynamo.reset()
                    compiled = torch.compile(
                        lms[rank].model, backend=capture_backend, fullgraph=True
                    )
                    input_ids = torch.zeros(num_tokens, dtype=torch.int32)
                    positions = torch.arange(num_tokens, dtype=torch.int32)
                    torch._dynamo.mark_dynamic(input_ids, 0)
                    torch._dynamo.mark_dynamic(positions, 0)
                    compiled(input_ids, positions)
        finally:
            token_padding.set_padding_state(None)
        return signatures, fingerprints

    # Regression: max_len == SP threshold (8) must not collapse s0 to a constant.
    sigs_exact, fps_exact = trace_rank(0, max_len=8, buckets=(4, 8))
    assert len(sigs_exact) == 2 and sigs_exact[0] == sigs_exact[1]
    assert all(fp is not None for fp in fps_exact)
    assert trace_rank(1, max_len=8, buckets=(4, 8)) == (sigs_exact, fps_exact)

    signatures, fingerprints = trace_rank(0, max_len=10, buckets=(4, 8, 10))
    assert len(signatures) == 3
    assert signatures[0] == signatures[1] == signatures[2]
    assert all(fp is not None for fp in fingerprints)
    assert trace_rank(1, max_len=10, buckets=(4, 8, 10)) == (signatures, fingerprints)


def test_decode_sp_flag_default_and_compile_hashed(ergo, monkeypatch):
    """``VLLM_TPU_ERGO_DECODE_SP`` is default-off, compile-hashed, and Ergo-only."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import shape_variants, tpu_compiler
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel

    monkeypatch.delenv("VLLM_TPU_ERGO_DECODE_SP", raising=False)
    assert envs.VLLM_TPU_ERGO_DECODE_SP is False
    assert "VLLM_TPU_ERGO_DECODE_SP" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_DECODE_SP"] is False

    with shape_variants.warmup():
        assert dense_sequence_parallel.MIN_TOKENS_PER_RANK == 128
        assert ergo._use_ergo_sequence_parallel(128, 8) is False
        assert ergo._use_ergo_sequence_parallel(1024, 8) is True

        monkeypatch.setenv("VLLM_TPU_ERGO_DECODE_SP", "1")
        assert envs.VLLM_TPU_ERGO_DECODE_SP is True
        assert (
            tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_DECODE_SP"] is True
        )
        assert ergo._use_ergo_sequence_parallel(128, 8) is True
        assert ergo._use_ergo_sequence_parallel(64, 8) is False
        assert ergo._use_ergo_sequence_parallel(130, 8) is False
        # Dense sequence-parallel helper stays unchanged for other models.
        assert dense_sequence_parallel.MIN_TOKENS_PER_RANK == 128
        assert dense_sequence_parallel.use_sequence_parallel(128, 8) is False


@torch.inference_mode()
def test_decode_sp_t_shard16_parity_and_signatures(ergo, monkeypatch):
    """With ``VLLM_TPU_ERGO_DECODE_SP=1``, ``t_shard=16`` uses SP and matches ref."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.compilation import graph_fingerprint, shape_variants
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel, token_padding
    from vllm_torchtpu.models.ergo import moe as moe_module

    tp = 2
    tokens = 32  # t_shard == 16 (< dense MIN_TOKENS_PER_RANK=128)
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", "0")
    monkeypatch.setenv("VLLM_TPU_ERGO_DECODE_SP", "1")
    assert dense_sequence_parallel.MIN_TOKENS_PER_RANK == 128

    config = _tiny_config(
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        shared_intermediate_size=24,
    )
    ckpt = _checkpoint(config, torch.bfloat16, seed=93)
    input_ids = torch.arange(tokens) % config.vocab_size
    positions = torch.arange(tokens)

    ref_lm = _build(
        ergo.ErgoForCausalLM,
        torch.bfloat16,
        vllm_config=_vllm_config(config, torch.bfloat16),
    )
    _load(ref_lm, ckpt)
    ref_out = ref_lm(input_ids, positions)

    lms = _build_tp_causal_lms(
        ergo, moe_module, monkeypatch, config, ckpt, tp=tp, dtype=torch.bfloat16
    )
    mock = TPCollectiveMock(tp)
    _patch_ergo_collectives(ergo, moe_module, monkeypatch, mock)

    rank_results: list[object] = [None] * tp

    def run_rank(rank: int) -> None:
        rank_results[rank] = lms[rank](input_ids, positions)

    with shape_variants.warmup():
        _run_tp_threads(tp, mock, run_rank)

    for res in rank_results:
        torch.testing.assert_close(res, ref_out, rtol=0, atol=0.1)

    num_layers = config.num_hidden_layers
    moe_layers = num_layers - config.num_dense_blocks
    assert mock.calls == {
        "all_reduce": 1,
        "reduce_scatter": 2 * config.num_dense_blocks + 3 * moe_layers,
        "all_gather": 2 * num_layers + 1,
    }

    # Verify Dynamo signatures/fingerprints match across non-SP (16) and SP (32)
    # including max_len == 32 (SP threshold = 16 * tp).
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", "1")
    trace_config = _tiny_config(
        num_hidden_layers=2,
        num_dense_blocks=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        shared_intermediate_size=24,
    )
    trace_ckpt = _checkpoint(trace_config, torch.bfloat16, seed=94)
    sp_lms = _build_tp_causal_lms(
        ergo, moe_module, monkeypatch, trace_config, trace_ckpt, tp=tp
    )
    for lm in sp_lms:
        for layer in lm.model.layers:
            if isinstance(layer.feed_forward, moe_module.ErgoMoE):
                monkeypatch.setattr(
                    layer.feed_forward,
                    "_cpu_ep_all_to_all",
                    lambda x_shard, _w, _i: x_shard.clone(),
                )
    tp_group = SimpleNamespace(
        world_size=tp,
        rank_in_group=0,
        all_reduce=lambda x: x,
        all_gather=lambda x, dim=0: x.repeat(tp, 1),
        reduce_scatter=lambda x, dim=0: x.narrow(dim, 0, x.shape[dim] // tp),
    )
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    monkeypatch.setattr(ergo, "tensor_model_parallel_all_reduce", tp_group.all_reduce)
    monkeypatch.setattr(
        ergo, "tensor_model_parallel_reduce_scatter", tp_group.reduce_scatter
    )
    monkeypatch.setattr(
        moe_module, "tensor_model_parallel_all_reduce", tp_group.all_reduce
    )
    monkeypatch.setattr(
        moe_module, "tensor_model_parallel_reduce_scatter", tp_group.reduce_scatter
    )
    monkeypatch.setattr(moe_module, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(
        dense_sequence_parallel, "tensor_model_parallel_all_gather", tp_group.all_gather
    )

    sigs: list[tuple[object, ...]] = []
    fps: list[str | None] = []
    state = token_padding.TokenPaddingState.create(32, torch.device("cpu"))
    state.update(10, 32)
    token_padding.set_padding_state(state)

    def capture(gm: torch.fx.GraphModule, _inputs: object):
        sigs.append(shape_variants.graph_signature(gm))
        fps.append(graph_fingerprint._graph_fingerprint(gm))
        out_nodes = [n for n in gm.graph.nodes if n.op == "output"]
        n_out = (
            len(out_nodes[0].args[0]) if isinstance(out_nodes[0].args[0], tuple) else 1
        )
        return lambda *_args: (
            torch.zeros(1, trace_config.hidden_size, dtype=torch.bfloat16)
            if n_out == 1
            else tuple(
                torch.zeros(1, trace_config.hidden_size, dtype=torch.bfloat16)
                for _ in range(n_out)
            )
        )

    try:
        with shape_variants.warmup():
            for nt in (16, 32):
                torch._dynamo.reset()
                compiled = torch.compile(
                    sp_lms[0].model, backend=capture, fullgraph=True
                )
                ids = torch.zeros(nt, dtype=torch.int32)
                pos = torch.arange(nt, dtype=torch.int32)
                torch._dynamo.mark_dynamic(ids, 0)
                torch._dynamo.mark_dynamic(pos, 0)
                compiled(ids, pos)
    finally:
        token_padding.set_padding_state(None)
    assert len(sigs) == 2 and sigs[0] == sigs[1]
    assert all(fp is not None for fp in fps)


@torch.inference_mode()
def test_sp_embed_rs_env_parity_and_signatures(ergo, monkeypatch):
    """``VLLM_TPU_ERGO_SP_EMBED_RS`` is hashed, 0-ULP exact, and trace-invariant."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import shape_variants, tpu_compiler
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel, token_padding
    from vllm_torchtpu.models.ergo import moe as moe_module

    monkeypatch.delenv("VLLM_TPU_ERGO_SP_EMBED_RS", raising=False)
    assert envs.VLLM_TPU_ERGO_SP_EMBED_RS is False
    assert "VLLM_TPU_ERGO_SP_EMBED_RS" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_SP_EMBED_RS"] is False
    monkeypatch.setenv("VLLM_TPU_ERGO_SP_EMBED_RS", "1")
    assert envs.VLLM_TPU_ERGO_SP_EMBED_RS is True
    assert tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_SP_EMBED_RS"] is True

    monkeypatch.setenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", "0")
    tp, tokens = 2, 16
    config = _tiny_config(
        num_hidden_layers=2,
        num_dense_blocks=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        shared_intermediate_size=24,
    )
    ckpt = _checkpoint(config, torch.bfloat16, seed=97)
    input_ids = torch.arange(tokens) % config.vocab_size
    positions = torch.arange(tokens)
    monkeypatch.setattr(dense_sequence_parallel, "MIN_TOKENS_PER_RANK", 4)

    def _run(embed_rs: bool):
        monkeypatch.setattr(envs, "VLLM_TPU_ERGO_SP_EMBED_RS", embed_rs)
        lms = _build_tp_causal_lms(
            ergo, moe_module, monkeypatch, config, ckpt, tp=tp, dtype=torch.bfloat16
        )
        mock = TPCollectiveMock(tp)
        _patch_ergo_collectives(ergo, moe_module, monkeypatch, mock)
        outs: list[torch.Tensor | None] = [None] * tp
        with shape_variants.warmup():
            _run_tp_threads(
                tp, mock, lambda r: outs.__setitem__(r, lms[r](input_ids, positions))
            )
        return outs, mock.calls

    ref_outs, ref_calls = _run(False)
    rs_outs, rs_calls = _run(True)
    for actual, expected in zip(rs_outs, ref_outs):
        assert actual is not None and expected is not None
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert ref_calls["all_reduce"] == 1
    assert rs_calls["all_reduce"] == 0
    assert rs_calls["reduce_scatter"] == ref_calls["reduce_scatter"] + 1

    # Trace signatures stay identical across non-SP (4) and SP (8) with EMBED_RS=1.
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", "1")
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_SP_EMBED_RS", True)
    tp_lms = _build_tp_causal_lms(
        ergo, moe_module, monkeypatch, config, ckpt, tp=tp, use_ep=True
    )
    for layer in tp_lms[0].model.layers:
        if isinstance(layer.feed_forward, moe_module.ErgoMoE):
            monkeypatch.setattr(
                layer.feed_forward,
                "_cpu_ep_all_to_all",
                lambda x_shard, _w, _i: x_shard.clone(),
            )
    tp_group = SimpleNamespace(
        world_size=tp,
        rank_in_group=0,
        all_reduce=lambda x: x,
        all_gather=lambda x, dim=0: x.repeat(tp, 1),
        reduce_scatter=lambda x, dim=0: x.narrow(dim, 0, x.shape[dim] // tp),
    )
    monkeypatch.setattr(moe_module, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    monkeypatch.setattr(ergo, "tensor_model_parallel_all_reduce", tp_group.all_reduce)
    monkeypatch.setattr(
        ergo, "tensor_model_parallel_reduce_scatter", tp_group.reduce_scatter
    )
    monkeypatch.setattr(
        moe_module, "tensor_model_parallel_all_reduce", tp_group.all_reduce
    )
    monkeypatch.setattr(
        moe_module, "tensor_model_parallel_reduce_scatter", tp_group.reduce_scatter
    )
    monkeypatch.setattr(
        dense_sequence_parallel, "tensor_model_parallel_all_gather", tp_group.all_gather
    )
    sigs: list[tuple[object, ...]] = []
    state = token_padding.TokenPaddingState.create(8, torch.device("cpu"))
    state.update(4, 8)
    token_padding.set_padding_state(state)
    try:
        with shape_variants.warmup():
            for nt in (4, 8):
                torch._dynamo.reset()
                compiled = torch.compile(
                    tp_lms[0].model,
                    backend=lambda gm, _: (
                        sigs.append(shape_variants.graph_signature(gm))
                        or (lambda *_a: torch.zeros(1, config.hidden_size))
                    ),
                    fullgraph=True,
                )
                ids = torch.zeros(nt, dtype=torch.int32)
                pos = torch.arange(nt, dtype=torch.int32)
                torch._dynamo.mark_dynamic(ids, 0)
                torch._dynamo.mark_dynamic(pos, 0)
                compiled(ids, pos)
    finally:
        token_padding.set_padding_state(None)
    assert len(sigs) == 2 and sigs[0] == sigs[1]

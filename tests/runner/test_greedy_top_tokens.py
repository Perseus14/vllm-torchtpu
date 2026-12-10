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
"""TPU_GREEDY_TOP_TOKENS: the vocabulary-parallel argmax against the
full-logits argmax, and when a step may take it."""

import contextlib
import logging
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm import SamplingParams
from vllm import logger as vllm_logger
from vllm.config import LoRAConfig
from vllm.lora.layers import (
    BaseLayerWithLoRA,
    LogitsProcessorWithLoRA,
    LoRAMapping,
)
from vllm.lora.layers import logits_processor as lora_lp_module
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.sampling_params import StructuredOutputsParams

from vllm_torchtpu.layers.adapter import dp_vocab_parallel
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import RejectionSampler
from vllm_torchtpu.lora.torch_punica_tpu import PunicaWrapperTPU
from vllm_torchtpu.models.ergo.model import ErgoForCausalLM
from vllm_torchtpu.runner import (
    greedy_top_tokens,
    min_tokens,
)
from vllm_torchtpu.runner import (
    tpu_runner as tpu_runner_mod,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


class _HeadShard(torch.nn.Module):
    """One rank's slice of a vocab-parallel LM head (rows [start, start+n))."""

    def __init__(self, weight, start, tp_size, num_pad):
        super().__init__()
        self.weight = weight
        self.tp_size = tp_size
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=start, num_org_vocab_padding=num_pad
        )
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x, bias=None: x @ layer.weight.T
        )


class _Owner(torch.nn.Module):
    def __init__(self, head, vocab_size=None):
        super().__init__()
        self.lm_head = head
        # get_top_tokens masks a shard's ids at or past the processor's
        # vocab_size, so a sharded head needs the full vocabulary here.
        vocab_size = head.weight.shape[0] if vocab_size is None else vocab_size
        with patch.object(
            lp_module,
            "get_current_vllm_config",
            return_value=SimpleNamespace(model_config=None),
        ):
            self.logits_processor = LogitsProcessor(vocab_size)


def _shards(weight, tp_size):
    """Split [vocab, H] into tp_size shards, padding the tail with rows that
    would win the argmax if the padding mask were missing."""
    vocab, hidden = weight.shape
    per_rank = math.ceil(vocab / tp_size)
    pad_rows = torch.full((per_rank * tp_size - vocab, hidden), 1e4, dtype=weight.dtype)
    padded = torch.cat([weight, pad_rows])
    shards = []
    for rank in range(tp_size):
        start = rank * per_rank
        num_pad = max(0, start + per_rank - vocab) if start < vocab else per_rank
        shards.append(
            _HeadShard(padded[start : start + per_rank], start, tp_size, num_pad)
        )
    return shards


def _vocab_parallel_top_tokens(weight, hidden_states, tp_size, monkeypatch):
    """vLLM's get_top_tokens on every rank, the all-gather played back from
    the pairs each rank contributed."""
    shards = _shards(weight, tp_size)
    pairs = []

    def record(pair, dim):
        pairs.append(pair)
        return pair.repeat(1, tp_size)

    monkeypatch.setattr(lp_module, "tensor_model_parallel_all_gather", record)
    vocab = weight.shape[0]
    for shard in shards:
        greedy_top_tokens.top_tokens(_Owner(shard, vocab), hidden_states)
    monkeypatch.setattr(
        lp_module,
        "tensor_model_parallel_all_gather",
        lambda pair, dim: torch.cat(pairs, dim=-1),
    )
    return greedy_top_tokens.top_tokens(_Owner(shards[0], vocab), hidden_states)


def _full_logits_tokens(weight, hidden_states):
    return torch.argmax(hidden_states @ weight.T, dim=-1, keepdim=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_top_tokens_match_full_logits_argmax(monkeypatch, dtype, tp_size):
    gen = torch.Generator().manual_seed(tp_size)
    weight = torch.randn(301, 32, generator=gen).to(dtype)
    hidden_states = torch.randn(17, 32, generator=gen).to(dtype)

    got = _vocab_parallel_top_tokens(weight, hidden_states, tp_size, monkeypatch)

    assert got.dtype == torch.int64 and got.shape == (17, 1)
    assert torch.equal(got, _full_logits_tokens(weight, hidden_states))


@pytest.mark.parametrize("tp_size", [1, 4, 8])
def test_ties_resolve_to_the_lowest_token_id(monkeypatch, tp_size):
    # 16 tokens, 4 per rank. Row 0 ties ids 5 and 13 (ranks 1 and 3); row 1
    # ties ids 6 and 7 inside rank 1; row 2 ties every id.
    weight = torch.zeros(16, 3)
    weight[[5, 13], 0] = 2.0
    weight[[6, 7], 1] = 2.0
    hidden_states = torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])

    got = _vocab_parallel_top_tokens(weight, hidden_states, tp_size, monkeypatch)

    assert got.view(-1).tolist() == [5, 6, 0]
    assert torch.equal(got, _full_logits_tokens(weight, hidden_states))


def _lora_owner(monkeypatch):
    """A 64-token head whose logits processor is vLLM's LoRA wrapper, fed by
    PunicaWrapperTPU. Request 0 uses adapter 3, whose delta lifts token 7
    from 9.5 to 10.5, past token 42 at 10.0; request 1 uses no adapter."""
    vocab, hidden = 64, 4
    weight = torch.zeros(vocab, hidden)
    weight[42, 0], weight[7, 0] = 10.0, 9.5
    owner = _Owner(_HeadShard(weight, 0, 1, 0))

    # A single rank, with no process group to gather over.
    monkeypatch.setattr(
        lora_lp_module, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(lora_lp_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(lp_module, "tensor_model_parallel_all_gather", lambda t: t)
    monkeypatch.setattr(lp_module, "tensor_model_parallel_gather", lambda t: t)
    processor = LogitsProcessorWithLoRA(
        owner.logits_processor, hidden, torch.float32, torch.device("cpu"), None
    )
    processor.create_lora_weights(
        2, LoRAConfig(max_lora_rank=8, max_loras=2, lora_dtype=torch.float32)
    )
    # Slot 1: rank 0 reads hidden dim 0 and adds it to token 7.
    processor.lora_a_stacked[1, 0, 0, 0] = 1.0
    processor.lora_b_stacked[1, 0, 7, 0] = 1.0
    punica = PunicaWrapperTPU(8, 2, "cpu")
    punica.update_metadata(LoRAMapping((3, 0), (3, 0)), [None, 3], 3, vocab)
    processor.set_mapping(punica)
    owner.logits_processor = processor
    return owner


def test_top_tokens_include_the_lm_head_lora_delta(monkeypatch):
    """The LoRA wrapper forwards get_top_tokens to the base layer, which would
    drop the delta and pick token 42 for both rows."""
    owner = _lora_owner(monkeypatch)
    hidden_states = torch.tensor([[1.0, 0, 0, 0]] * 2)

    tokens = greedy_top_tokens.top_tokens(owner, hidden_states)

    assert tokens.dtype == torch.int64
    assert tokens.tolist() == [[7], [42]]


def test_head_owner_resolves_through_the_lora_wrapper(monkeypatch):
    owner = _lora_owner(monkeypatch)

    assert greedy_top_tokens.resolve_head_owner(owner, dp_lockstep=False) is owner


def test_resolve_head_owner_refuses_other_logits_processor_wrappers():
    """Such a wrapper forwards get_top_tokens to the processor it wraps, so
    the vocabulary-parallel argmax would skip the wrapper's own logits."""

    class Wrapper(BaseLayerWithLoRA):
        def __init__(self, base_layer):
            super().__init__()
            self.base_layer = base_layer

    owner = _Owner(_shards(torch.zeros(8, 2), 1)[0])
    owner.logits_processor = Wrapper(owner.logits_processor)
    assert hasattr(owner.logits_processor, "get_top_tokens")

    with pytest.raises(NotImplementedError, match="no module with an lm_head"):
        greedy_top_tokens.resolve_head_owner(owner, dp_lockstep=False)


def _batch(*params, max_num_logprobs=None):
    requests = {
        f"r{i}": SimpleNamespace(sampling_params=p) for i, p in enumerate(params)
    }
    input_batch = SimpleNamespace(
        all_greedy=all(p.temperature == 0 for p in params),
        max_num_logprobs=max_num_logprobs,
        req_ids=[*requests, None],
        req_id_to_index={r: i for i, r in enumerate(requests)},
    )
    return input_batch, requests


def test_step_eligible_for_greedy_batches_only():
    greedy = SamplingParams(temperature=0)
    assert greedy_top_tokens.step_eligible(*_batch(greedy, greedy))
    assert not greedy_top_tokens.step_eligible(
        *_batch(greedy, SamplingParams(temperature=0.6))
    )
    assert not greedy_top_tokens.step_eligible(*_batch(greedy, max_num_logprobs=2))


def test_structured_output_falls_back_to_full_logits():
    grammar = SamplingParams(
        temperature=0, structured_outputs=StructuredOutputsParams(regex="[ab]+")
    )
    assert not greedy_top_tokens.step_eligible(
        *_batch(SamplingParams(temperature=0), grammar)
    )


def test_resolve_head_owner_finds_the_nested_language_model():
    owner = _Owner(_shards(torch.zeros(8, 2), 2)[0])
    model = torch.nn.Module()
    model.language_model = owner

    assert greedy_top_tokens.resolve_head_owner(model, dp_lockstep=False) is owner


def test_resolve_head_owner_refuses_unsupported_models():
    with pytest.raises(NotImplementedError, match="no module with an lm_head"):
        greedy_top_tokens.resolve_head_owner(torch.nn.Linear(2, 2), False)

    # DP lockstep with TP-sharded lm_head is allowed (coordinated per step).
    tp_owner = _Owner(_shards(torch.zeros(8, 2), 2)[0])
    assert greedy_top_tokens.resolve_head_owner(tp_owner, dp_lockstep=True) is tp_owner

    # EP/custom-group vocab-parallel heads remain refused.
    dp_vocab_head = _shards(torch.zeros(8, 2), 2)[0]
    setattr(dp_vocab_head, dp_vocab_parallel.DP_VOCAB_ATTR, True)
    with pytest.raises(NotImplementedError, match="TPU_DP_VOCAB_PARALLEL"):
        greedy_top_tokens.resolve_head_owner(_Owner(dp_vocab_head), dp_lockstep=True)

    custom_group_head = _shards(torch.zeros(8, 2), 2)[0]
    custom_group_head.parallel_group = object()
    with pytest.raises(NotImplementedError, match="TPU_DP_VOCAB_PARALLEL"):
        greedy_top_tokens.resolve_head_owner(
            _Owner(custom_group_head), dp_lockstep=False
        )

    class TpuLogitsModel(_Owner):
        def compute_logits(self, hidden_states):
            return hidden_states

    TpuLogitsModel.compute_logits.__module__ = "vllm_torchtpu.models.fake"
    with pytest.raises(NotImplementedError, match="TPU-specific compute_logits"):
        greedy_top_tokens.resolve_head_owner(
            TpuLogitsModel(_shards(torch.zeros(8, 2), 1)[0]), False
        )

    class ScaledTpuLogitsModel(_Owner):
        def compute_logits(self, hidden_states):
            return self.logits_processor(self.lm_head, hidden_states).float() * 0.5

    ScaledTpuLogitsModel.compute_logits.__module__ = "vllm_torchtpu.models.fake"
    with pytest.raises(NotImplementedError, match="TPU-specific compute_logits"):
        greedy_top_tokens.resolve_head_owner(
            ScaledTpuLogitsModel(_shards(torch.zeros(8, 2), 1)[0]), False
        )


def test_ergo_compute_logits_passthrough_and_tie_parity(monkeypatch):
    """ErgoForCausalLM.compute_logits casts to float32 transparently and
    matches top_tokens argmax + lowest-id tie breaking across 8 TP shards."""

    class _ErgoLikeModel(_Owner):
        compute_logits = ErgoForCausalLM.compute_logits

    gen = torch.Generator().manual_seed(13)
    weight = torch.randint(-8, 9, (128, 16), generator=gen).to(torch.bfloat16)
    weight[19] = weight[83]
    hidden_states = torch.randn(6, 16, generator=gen, dtype=torch.bfloat16)
    hidden_states[2] = weight[19]

    tp_size = 8
    shards = _shards(weight, tp_size)
    model = _ErgoLikeModel(shards[0], vocab_size=128)
    assert greedy_top_tokens.resolve_head_owner(model, dp_lockstep=True) is model

    pairs = []
    monkeypatch.setattr(
        lp_module,
        "tensor_model_parallel_all_gather",
        lambda pair, dim: (pairs.append(pair), pair.repeat(1, tp_size))[1],
    )
    for shard in shards:
        greedy_top_tokens.top_tokens(_ErgoLikeModel(shard, 128), hidden_states)
    monkeypatch.setattr(
        lp_module,
        "tensor_model_parallel_all_gather",
        lambda pair, dim: torch.cat(pairs, dim=-1),
    )
    got = greedy_top_tokens.top_tokens(model, hidden_states)
    ref_logits = hidden_states.float() @ weight.float().T
    assert got.dtype == torch.int64 and got.shape == (6, 1)
    assert torch.equal(got, torch.argmax(ref_logits, dim=-1, keepdim=True))
    assert got[2].item() == 19


def _runner(weight, speculative_config=None):
    owner = _Owner(_shards(weight, 1)[0])
    runner = object.__new__(TPUModelRunner)
    runner.is_pooling_model = False
    runner.model = SimpleNamespace(compute_logits=lambda h: h @ weight.T)
    runner._greedy_head_owner = owner
    runner.speculative_config = speculative_config
    runner._min_tokens = min_tokens.MinTokensTracker()
    runner._repetition_penalty = SimpleNamespace(active=lambda _batch: False)
    return runner


def test_runner_selected_top_tokens_match_selected_logits_argmax():
    gen = torch.Generator().manual_seed(0)
    weight = torch.randn(64, 8, generator=gen)
    hidden_states = torch.randn(12, 8, generator=gen)
    indices = torch.tensor([11, 0, 3, 3], dtype=torch.int32)
    runner = _runner(weight)

    with torch.compiler.set_stance("force_eager"):
        tokens = TPUModelRunner.compute_selected_top_tokens(
            runner, hidden_states, indices
        )
        logits = TPUModelRunner.compute_selected_logits(runner, hidden_states, indices)

    assert torch.equal(tokens, torch.argmax(logits, dim=-1, keepdim=True))


def test_runner_step_choice():
    greedy = SamplingParams(temperature=0)
    runner = _runner(torch.zeros(8, 2))
    runner.input_batch, runner.requests = _batch(greedy)
    assert runner._greedy_top_tokens_this_step()

    runner._greedy_head_owner = None
    assert not runner._greedy_top_tokens_this_step()

    spec = _runner(torch.zeros(8, 2), SimpleNamespace(num_speculative_tokens=3))
    spec.input_batch, spec.requests = _batch(greedy)
    assert spec._greedy_top_tokens_this_step()
    # A mixed greedy / sampled batch verifies on the full logits.
    spec.input_batch, spec.requests = _batch(greedy, SamplingParams(temperature=0.6))
    assert not spec._greedy_top_tokens_this_step()


K = 3


def _verify_chunk(monkeypatch, synthetic):
    """Three requests at k=3: all drafts accepted, rejected at the second
    draft, rejected at the first of two drafts. Rows are the vocab-parallel
    logits of a 4-rank head; one target row is an exact tie. Entries are
    quarters, so every logit is exact in fp32 whatever order a CPU's matmul
    sums in, and the tie holds on every host."""
    gen = torch.Generator().manual_seed(7)
    weight = torch.randint(-8, 9, (96, 16), generator=gen).float() / 4
    weight[20] *= 3
    weight[50] = weight[20]
    draft_lengths = [3, 3, 2]
    rows = sum(d + 1 for d in draft_lengths)
    hidden_states = torch.randint(-8, 9, (rows, 16), generator=gen).float() / 4
    hidden_states[4] = weight[20]
    logits = hidden_states @ weight.T
    assert torch.topk(logits[4], 2).indices.sort().values.tolist() == [20, 50]
    argmax = torch.argmax(logits, dim=-1)

    target_rows, bonus_rows, drafts, segments, groups = [], [], [], [], []
    row = 0
    for req, length in enumerate(draft_lengths):
        for pos in range(length):
            target_rows.append(row + pos)
            segments.append(req)
            groups.append(pos)
            token = int(argmax[row + pos])
            rejected = (req == 1 and pos == 1) or (req == 2 and pos == 0)
            drafts.append((token + 1) % 96 if rejected else token)
        bonus_rows.append(row + length)
        row += length + 1
    md = SimpleNamespace(
        draft_token_ids=torch.tensor(drafts, dtype=torch.int32),
        draft_lengths=torch.tensor(draft_lengths, dtype=torch.int32),
        target_logits_indices=torch.tensor(target_rows, dtype=torch.int32),
        bonus_logits_indices=torch.tensor(bonus_rows, dtype=torch.int32),
        segment_ids=torch.tensor(segments, dtype=torch.int64),
        group_indices=torch.tensor(groups, dtype=torch.int32),
    )
    spec_config = SimpleNamespace(
        num_speculative_tokens=K,
        rejection_sample_method="synthetic" if synthetic else "strict",
        synthetic_acceptance_rates=[0.9, 0.5, 0.2] if synthetic else None,
    )
    runner = _runner(weight, spec_config)
    runner.rejection_sampler = RejectionSampler(spec_config, torch.device("cpu"))
    tokens = _vocab_parallel_top_tokens(weight, hidden_states, 4, monkeypatch)
    return runner, logits, tokens, md


def _sample(runner, values, md, top_tokens, seed=0):
    with torch.compiler.set_stance("force_eager"):
        return TPUModelRunner._sample_spec_verify_chunk(
            runner,
            values,
            md,
            None,
            None,
            0,
            3,
            True,
            torch.Generator().manual_seed(seed),
            top_tokens,
        )


def test_verify_on_top_tokens_matches_full_logits(monkeypatch):
    runner, logits, tokens, md = _verify_chunk(monkeypatch, synthetic=False)

    full = _sample(runner, logits, md, top_tokens=False)
    top = _sample(runner, tokens, md, top_tokens=True)

    assert torch.equal(top, full)
    assert tokens[4].item() == 20  # the tie row, accepted as req 1's first draft
    argmax = torch.argmax(logits, dim=-1).tolist()
    drafts = md.draft_token_ids.tolist()
    assert full.tolist() == [
        [*drafts[0:3], argmax[3]],  # all accepted + bonus
        [drafts[3], argmax[5], -1, -1],  # rejected at the second draft
        [argmax[8], -1, -1, -1],  # rejected at the first draft
    ]


@pytest.mark.parametrize("seed", range(4))
def test_synthetic_verify_on_top_tokens_matches_full_logits(monkeypatch, seed):
    runner, logits, tokens, md = _verify_chunk(monkeypatch, synthetic=True)

    full = _sample(runner, logits, md, top_tokens=False, seed=seed)
    top = _sample(runner, tokens, md, top_tokens=True, seed=seed)

    assert torch.equal(top, full)


def test_rejection_sampler_refuses_argmax_for_sampling():
    with pytest.raises(ValueError, match="needs target_logits"):
        RejectionSampler()(
            draft_token_ids=torch.zeros(1, dtype=torch.int32),
            num_draft_tokens=torch.ones(1, dtype=torch.int32),
            target_logits=None,
            bonus_token_ids=torch.zeros(1, dtype=torch.int64),
            segment_ids=torch.zeros(1, dtype=torch.int64),
            group_indices=torch.zeros(1, dtype=torch.int32),
            max_draft_tokens=1,
            do_sampling=True,
            target_argmax=torch.zeros(1, dtype=torch.int64),
        )


def test_log_step_path_logs_each_path_once():
    # Captured on the "vllm" logger at its configured level: a record that
    # does not reach it never reaches the server log either.
    if hasattr(vllm_logger, "_print_info_once"):
        vllm_logger._print_info_once.cache_clear()
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger = logging.getLogger("vllm")
    # Another test may have raised the level or called logging.disable();
    # either drops the record before any handler runs.
    old_level = logger.level
    old_disable = logging.root.manager.disable
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logging.disable(logging.NOTSET)
    try:
        # The runner's warmup steps hold only synthetic "__..__" requests.
        greedy_top_tokens.log_step_path(True, ["__spec_warmup_0__", None])
        greedy_top_tokens.log_step_path(False, ["__spec_warmup_b2_0__"])
        assert records == []
        for is_spec_step in (True, False, True, False, False):
            greedy_top_tokens.log_step_path(is_spec_step, ["__spec_warmup_1__", "r0"])
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logging.disable(old_disable)
    assert [r.getMessage() for r in records] == [
        "TPU_GREEDY_TOP_TOKENS: a speculative verify step took the top tokens",
        "TPU_GREEDY_TOP_TOKENS: a non-speculative step took the top tokens",
    ]


def _make_lockstep_runner(
    *,
    dp_rank: int,
    dp_size: int,
    head_owner: torch.nn.Module | None,
    params: tuple[SamplingParams, ...] = (),
    max_num_logprobs: int | None = None,
):
    runner = object.__new__(TPUModelRunner)
    runner._greedy_head_owner = head_owner
    runner._dp_step_top_tokens = False
    runner._dp_vocab_logits = False
    runner._pp_handoff = None
    runner._pp_is_last = True
    runner._pp_is_first = True
    runner._dp_step_prompt_logprob_rows = 0
    runner._dp_dummy_active = False
    runner.is_pooling_model = False
    runner.kv_cache_config = None
    runner.lora_config = None
    runner.uses_mrope = False
    runner.supports_mm_inputs = False
    runner.pcp_manager = None
    runner.max_num_reqs = 8
    runner.num_tokens_paddings = [16, 32]
    runner.num_reqs_paddings = [8]
    runner.device = torch.device("cpu")
    runner.parallel_config = SimpleNamespace(
        data_parallel_size=dp_size,
        data_parallel_rank=dp_rank,
        enable_expert_parallel=True,
    )
    runner.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(compile_sizes=[16, 32])
    )
    runner.mesh = None
    runner._kv_cache_bundle = None
    runner._attn_layer_names = []
    runner._min_tokens = min_tokens.MinTokensTracker()
    runner._repetition_penalty = SimpleNamespace(active=lambda _batch: False)
    runner.input_batch, runner.requests = _batch(
        *params, max_num_logprobs=max_num_logprobs
    )
    runner.sequence_layout_planner = SimpleNamespace(
        prepare_dummy=lambda **kw: SimpleNamespace(
            descriptor=SimpleNamespace(
                kind=SimpleNamespace(value=0), protocol=0, version=0
            )
        )
    )
    runner.maybe_select_dummy_loras = lambda *_a, **_kw: contextlib.nullcontext()
    runner._wait_input_staging_fence = lambda: None
    runner._record_input_staging_fence = lambda: None
    runner._dp_lockstep_enabled = lambda: dp_size > 1
    runner._dp_num_tokens_across_dp = lambda n: torch.full(
        (dp_size,), n, dtype=torch.int32
    )
    runner._prompt_logprob_rows_per_call = lambda _n: 8
    runner.forward_model = lambda **_kw: (torch.zeros((16, 4)), None)
    return runner


@pytest.mark.parametrize(
    "busy1_params,busy1_logprobs,expected_top_tokens",
    [
        ((SamplingParams(temperature=0),), None, True),
        ((SamplingParams(temperature=0.6),), None, False),
        ((SamplingParams(temperature=0),), 1, False),
        (
            (
                SamplingParams(
                    temperature=0,
                    structured_outputs=StructuredOutputsParams(regex="[ab]+"),
                ),
            ),
            None,
            False,
        ),
    ],
)
def test_dp_lockstep_coordinates_top_tokens_and_idle_dummy(
    monkeypatch, busy1_params, busy1_logprobs, expected_top_tokens
):
    """Busy and idle DP engines agree on top_tokens in _dp_coordinated_step,
    and idle _dummy_run emits the matching TP collective."""
    owner = _Owner(_shards(torch.zeros(8, 4), 2)[0])
    dp_size = 3  # busy0 (greedy), busy1 (varied), idle2
    busy0 = _make_lockstep_runner(
        dp_rank=0,
        dp_size=dp_size,
        head_owner=owner,
        params=(SamplingParams(temperature=0),),
    )
    busy1 = _make_lockstep_runner(
        dp_rank=1,
        dp_size=dp_size,
        head_owner=owner,
        params=busy1_params,
        max_num_logprobs=busy1_logprobs,
    )
    idle2 = _make_lockstep_runner(dp_rank=2, dp_size=dp_size, head_owner=owner)

    from vllm.distributed import parallel_state

    def coord_step(runner, local_tokens, local_chunks, local_top_tokens):
        dp_group = SimpleNamespace(
            rank_in_group=runner.parallel_config.data_parallel_rank,
            world_size=dp_size,
            cpu_group="cpu",
        )
        monkeypatch.setattr(parallel_state, "get_dp_group", lambda: dp_group)
        return TPUModelRunner._dp_coordinated_step(
            runner,
            local_tokens,
            local_chunks,
            local_top_tokens=local_top_tokens,
        )

    # Simulate two-phase synchronous MAX across all 3 ranks cleanly.
    recorded_inputs = []
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda t, op=None, group=None: recorded_inputs.append(t.clone()),
    )
    monkeypatch.setattr(
        tpu_runner_mod,
        "set_forward_context",
        lambda *_a, **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        tpu_runner_mod,
        "set_vllm_model_wrapper_context",
        lambda **_kw: contextlib.nullcontext(),
    )
    monkeypatch.setattr(tpu_runner_mod, "synchronize_tensors", lambda *_a, **_kw: None)

    votes = [
        (busy0, 16, 1, TPUModelRunner._greedy_top_tokens_this_step(busy0)),
        (busy1, 16, 1, TPUModelRunner._greedy_top_tokens_this_step(busy1)),
        (idle2, 0, 0, True),
    ]
    for r, lt, lc, ltt in votes:
        coord_step(r, lt, lc, ltt)
    reduced_t = torch.stack(recorded_inputs, dim=0).max(dim=0).values
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda t, op=None, group=None: t.copy_(reduced_t),
    )
    for r, lt, lc, ltt in votes:
        coord_step(r, lt, lc, ltt)
        assert r._dp_step_top_tokens is expected_top_tokens

    idle_calls: list[str] = []
    idle2.compute_selected_top_tokens = lambda *_a: idle_calls.append("top_tokens")
    idle2.compute_selected_logits = lambda *_a: idle_calls.append("full_logits")
    TPUModelRunner._dummy_run(idle2, 16, 8, 4, dp_lockstep=True)
    assert idle_calls == ["top_tokens" if expected_top_tokens else "full_logits"]

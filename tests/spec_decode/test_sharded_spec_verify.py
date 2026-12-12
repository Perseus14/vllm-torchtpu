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

import threading
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    _random_rejection_sample_with_segment,
    _sharded_random_rejection_sample_with_segment_impl,
    _stateless_uniform_open,
    _stateless_uniform_open_offset,
    sharded_sample_bonus_tokens_impl,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    _sharded_radix_bits,
    apply_top_k_top_p,
    sharded_top_k_top_p_probs,
)


def _make_simulated_tp_collectives(tp_size: int):
    """Thread-synchronized in-process TP all_reduce_sum and all_gather mocks."""
    ar_slots: list[torch.Tensor | None] = [None] * tp_size
    ag_slots: list[torch.Tensor | None] = [None] * tp_size
    barrier_ar = threading.Barrier(tp_size)
    barrier_ag = threading.Barrier(tp_size)

    def _make_ops(rank: int):
        def _ar_sum(x: torch.Tensor) -> torch.Tensor:
            ar_slots[rank] = x.clone()
            barrier_ar.wait()
            total = sum(s for s in ar_slots if s is not None)
            assert isinstance(total, torch.Tensor)
            out = total.clone()
            barrier_ar.wait()
            return out

        def _ag(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
            ag_slots[rank] = x.clone()
            barrier_ag.wait()
            parts = [s for s in ag_slots if s is not None]
            out = torch.cat(parts, dim=dim).clone()
            barrier_ag.wait()
            return out

        return _ar_sum, _ag

    return barrier_ar, _make_ops


def test_stateless_uniform_open_offset_matches_full_vocab_slices():
    seed_u = torch.tensor([[0.125], [0.5], [0.875]], dtype=torch.float32)
    v_full = 64
    v_shard = 16
    full = _stateless_uniform_open(seed_u, v_full)
    assert ((full > 0.0) & (full < 1.0)).all()
    for r in range(4):
        start = r * v_shard
        part = _stateless_uniform_open_offset(
            seed_u, v_shard, torch.tensor(start, dtype=torch.int32)
        )
        assert torch.equal(part, full[:, start : start + v_shard])


def test_sharded_radix_bits_validation(monkeypatch):
    monkeypatch.delenv("TPU_SHARDED_TOPP_RADIX_BITS", raising=False)
    monkeypatch.delenv("TPU_TOPK_TOPP_RADIX_BITS", raising=False)
    assert _sharded_radix_bits() == 4
    monkeypatch.setenv("TPU_TOPK_TOPP_RADIX_BITS", "5")
    assert _sharded_radix_bits() == 5
    monkeypatch.setenv("TPU_SHARDED_TOPP_RADIX_BITS", "5")
    assert _sharded_radix_bits() == 5
    monkeypatch.setenv("TPU_SHARDED_TOPP_RADIX_BITS", "6")
    with pytest.raises(ValueError, match="TPU_SHARDED_TOPP_RADIX_BITS"):
        _sharded_radix_bits()


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("radix", [4, 5])
@pytest.mark.parametrize("fast_coll", [False, True])
def test_sharded_top_k_top_p_probs_bit_exact_with_ties_and_padding(
    tp_size: int, radix: int, fast_coll: bool
):
    """Vocab-parallel sharded_top_k_top_p_probs matches apply_top_k_top_p +
    softmax across heavy cross-shard ties, mixed top-k/top-p, and -inf tails."""
    g = torch.Generator().manual_seed(9510 + tp_size * 10 + radix)
    v_org = 500
    v_padded = 512
    v_shard = v_padded // tp_size
    rows = 32

    logits_org = torch.randn((rows, v_org), dtype=torch.float32, generator=g) * 2.5
    logits_org[0, :] = 1.25  # 500-way tie across all shards
    logits_org[1, ::v_shard] = 4.5  # exact max tie on every shard's index 0
    logits_org[2, :] = logits_org[2, :].to(torch.bfloat16).to(torch.float32)
    logits_org[3, :] = -10.0 - torch.abs(logits_org[3, :])
    logits_org[4, :20] = 3.0
    logits_org[5, v_shard - 3 : v_shard + 5] = 2.75

    logits_pad = torch.full((rows, v_padded), float("-inf"), dtype=torch.float32)
    logits_pad[:, :v_org] = logits_org

    temps = torch.ones((rows, 1), dtype=torch.float32)
    temps[6] = 0.0
    temps[7] = 0.3
    temps[8] = 1.7
    top_k = torch.zeros((rows, 1), dtype=torch.int32)
    top_k[9:15] = torch.tensor([[1], [5], [17], [32], [64], [200]], dtype=torch.int32)
    top_p = torch.full((rows, 1), 0.99, dtype=torch.float32)
    top_p[0] = 0.5
    top_p[1] = 0.9
    top_p[4] = 0.25
    top_p[12:15] = 0.9
    top_p[15:20] = torch.tensor(
        [[0.01], [0.2], [0.5], [0.95], [1.0]], dtype=torch.float32
    )

    ref_greedy = torch.argmax(logits_org, dim=-1).to(torch.int32)
    ref_scaled = logits_org / (temps + 1e-9)
    ref_masked = apply_top_k_top_p(ref_scaled, top_k, top_p)
    ref_probs = torch.softmax(ref_masked, dim=-1)

    barrier, make_ops = _make_simulated_tp_collectives(tp_size)
    rank_probs: list[torch.Tensor | None] = [None] * tp_size
    rank_greedy: list[torch.Tensor | None] = [None] * tp_size
    errors: list[BaseException] = []

    def _run(rank: int):
        try:
            ar_sum, ag = make_ops(rank)
            start = rank * v_shard
            local_logits = logits_pad[:, start : start + v_shard]
            vocab_start = torch.tensor(start, dtype=torch.int32)
            rank_mask = torch.zeros((1, tp_size, 1), dtype=torch.bool)
            rank_mask[0, rank, 0] = True
            lp, gi = sharded_top_k_top_p_probs(
                local_logits,
                temps,
                top_k,
                top_p,
                vocab_start,
                tp_size,
                temperature_eps=1e-9,
                apply_topk=True,
                apply_topp=True,
                radix=radix,
                rank_mask=rank_mask if fast_coll else None,
                fast_coll=fast_coll,
                all_reduce_sum=ar_sum,
                all_gather=ag,
            )
            rank_probs[rank] = lp
            rank_greedy[rank] = gi
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=_run, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not errors, errors

    full_sharded_probs = torch.cat([p for p in rank_probs if p is not None], dim=-1)
    assert (full_sharded_probs[:, v_org:] == 0.0).all()
    for r in range(tp_size):
        rg = rank_greedy[r]
        assert rg is not None
        assert torch.equal(rg, ref_greedy)
    max_diff = (full_sharded_probs[:, :v_org] - ref_probs).abs().max().item()
    assert max_diff < 1e-5, f"max_diff={max_diff}"


def test_sharded_fast_coll_reuses_global_max_and_handles_inf_shard():
    """DS-4 fast_coll=True + apply_topk=False produces 0-ULP identical outputs to
    fast_coll=False even when a full trailing shard is -inf padding."""
    tp_size = 4
    v_shard = 32
    v_org = 90  # leaves rank 3 (96..127) entirely -inf padding
    v_padded = tp_size * v_shard
    rows = 8
    g = torch.Generator().manual_seed(4242)
    logits_pad = torch.full((rows, v_padded), float("-inf"), dtype=torch.float32)
    logits_pad[:, :v_org] = torch.randn((rows, v_org), dtype=torch.float32, generator=g)
    logits_pad[0, ::v_shard] = 3.5  # tie across valid shards
    temps = torch.tensor(
        [[0.0], [0.6], [1.0], [1.3], [0.8], [1.0], [0.5], [1.1]], dtype=torch.float32
    )
    top_k = torch.zeros((rows, 1), dtype=torch.int32)
    top_p = torch.tensor(
        [[1.0], [0.9], [0.5], [0.95], [1.0], [0.8], [0.3], [0.99]],
        dtype=torch.float32,
    )

    def _run_mode(fast: bool):
        barrier, make_ops = _make_simulated_tp_collectives(tp_size)
        probs_out: list[torch.Tensor | None] = [None] * tp_size
        greedy_out: list[torch.Tensor | None] = [None] * tp_size
        errs: list[BaseException] = []

        def _worker(rank: int):
            try:
                ar_sum, ag = make_ops(rank)
                start = rank * v_shard
                mask = torch.zeros((1, tp_size, 1), dtype=torch.bool)
                mask[0, rank, 0] = True
                lp, gi = sharded_top_k_top_p_probs(
                    logits_pad[:, start : start + v_shard],
                    temps,
                    top_k,
                    top_p,
                    torch.tensor(start, dtype=torch.int32),
                    tp_size,
                    apply_topk=False,
                    apply_topp=True,
                    radix=4,
                    rank_mask=mask,
                    fast_coll=fast,
                    all_reduce_sum=ar_sum,
                    all_gather=ag,
                )
                probs_out[rank] = lp
                greedy_out[rank] = gi
            except BaseException as exc:
                errs.append(exc)
                barrier.abort()

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(tp_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        assert not errs, errs
        return (
            torch.cat([p for p in probs_out if p is not None], dim=-1),
            greedy_out[0],
        )

    p_ref, g_ref = _run_mode(False)
    p_fast, g_fast = _run_mode(True)
    assert g_ref is not None and g_fast is not None
    assert torch.equal(g_fast, g_ref)
    assert torch.equal(p_fast, p_ref)


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("draft_mode", ["none", "fp32", "bf16"])
@pytest.mark.parametrize("apply_topk_topp", [True, False])
def test_sharded_bonus_and_rejection_sampler_bit_exact_parity(
    tp_size: int, draft_mode: str, apply_topk_topp: bool
):
    """Sharded bonus sampling & sharded rejection sampling match full-vocab
    execution bit-for-bit on the same accept_u and stateless recover_u seeds."""
    g = torch.Generator().manual_seed(7731 + tp_size)
    v_full = 256
    v_shard = v_full // tp_size
    batch_size = 8
    max_k = 4
    total_tokens = 24

    num_draft = torch.tensor([4, 3, 2, 0, 4, 3, 1, 2], dtype=torch.int32)
    seg_list: list[int] = []
    grp_list: list[int] = []
    for req_idx, n in enumerate(num_draft.tolist()):
        seg_list.extend([req_idx] * n)
        grp_list.extend(range(n))
    pad_n = total_tokens - len(seg_list)
    seg_list.extend([-1] * pad_n)
    grp_list.extend([0] * pad_n)

    segment_ids = torch.tensor(seg_list, dtype=torch.int64)
    group_indices = torch.tensor(grp_list, dtype=torch.int32)
    draft_token_ids = torch.randint(
        0, v_full, (total_tokens,), dtype=torch.int32, generator=g
    )
    draft_token_ids[len(seg_list) - pad_n :] = -1
    draft_token_ids[1] = -1  # placeholder draft inside active segment

    target_logits = (
        torch.randn((total_tokens, v_full), dtype=torch.float32, generator=g) * 2.0
    )
    bonus_logits = (
        torch.randn((batch_size, v_full), dtype=torch.float32, generator=g) * 2.0
    )

    req_temps = torch.tensor([[0.0], [1.0], [1.0], [0.8], [1.0], [1.2], [1.0], [1.0]])
    if apply_topk_topp:
        req_top_k = torch.tensor(
            [[0], [0], [16], [0], [0], [8], [0], [0]], dtype=torch.int32
        )
        req_top_p = torch.tensor(
            [[1.0], [0.99], [0.9], [0.99], [0.99], [0.95], [1.0], [0.5]]
        )
    else:
        req_top_k = torch.zeros((batch_size, 1), dtype=torch.int32)
        req_top_p = torch.ones((batch_size, 1), dtype=torch.float32)

    safe_seg = segment_ids.clamp(0, batch_size - 1)
    tok_temps = req_temps[safe_seg]
    tok_top_k = req_top_k[safe_seg]
    tok_top_p = req_top_p[safe_seg]

    accept_u = torch.rand((total_tokens,), dtype=torch.float32, generator=g)
    recover_u_seed = torch.rand((total_tokens, 1), dtype=torch.float32, generator=g)
    bonus_u_seed = torch.rand((batch_size, 1), dtype=torch.float32, generator=g)

    if draft_mode == "none":
        draft_probs_full = None
    else:
        raw_q = torch.softmax(
            target_logits + 0.5 * torch.randn_like(target_logits), dim=-1
        )
        draft_probs_full = raw_q.to(torch.bfloat16) if draft_mode == "bf16" else raw_q

    # Full-vocab bonus reference using the exact same stateless seed.
    b_greedy = torch.argmax(bonus_logits, dim=-1).to(torch.int32)
    b_scaled = bonus_logits / (req_temps + 1e-9)
    b_masked = (
        apply_top_k_top_p(b_scaled, req_top_k, req_top_p)
        if apply_topk_topp
        else b_scaled
    )
    b_probs = torch.softmax(b_masked, dim=-1)
    b_exp = -torch.log(_stateless_uniform_open(bonus_u_seed, v_full))
    b_sampled = torch.argmax(
        b_probs / (b_exp + torch.finfo(torch.float32).tiny), dim=-1
    ).to(torch.int32)
    ref_bonus = torch.where(req_temps.squeeze(-1) == 0, b_greedy, b_sampled)

    # Full-vocab rejection reference using expanded stateless recover_u.
    ref_fn: Any = getattr(
        _random_rejection_sample_with_segment,
        "__wrapped__",
        _random_rejection_sample_with_segment,
    )
    ref_recover_u = _stateless_uniform_open(recover_u_seed, v_full)
    ref_out = ref_fn(
        draft_token_ids,
        target_logits,
        num_draft,
        ref_bonus,
        segment_ids,
        group_indices,
        max_k,
        tok_temps,
        tok_top_k,
        tok_top_p,
        accept_u,
        ref_recover_u,
        None,
        False,
        0,
        apply_topk_topp,
        draft_probs_full,
    )

    barrier, make_ops = _make_simulated_tp_collectives(tp_size)
    rank_bonus: list[torch.Tensor | None] = [None] * tp_size
    rank_out: list[torch.Tensor | None] = [None] * tp_size
    errors: list[BaseException] = []

    def _run(rank: int):
        try:
            ar_sum, ag = make_ops(rank)
            start = rank * v_shard
            vs = torch.tensor(start, dtype=torch.int32)
            lb = bonus_logits[:, start : start + v_shard]
            lt = target_logits[:, start : start + v_shard]
            lq = (
                None
                if draft_probs_full is None
                else draft_probs_full[:, start : start + v_shard]
            )
            bon = sharded_sample_bonus_tokens_impl(
                lb,
                req_temps,
                req_top_k,
                req_top_p,
                bonus_u_seed,
                vs,
                tp_size,
                apply_topk=apply_topk_topp,
                apply_topp=apply_topk_topp,
                radix=4,
                all_reduce_sum=ar_sum,
                all_gather=ag,
            )
            out = _sharded_random_rejection_sample_with_segment_impl(
                draft_token_ids,
                lt,
                num_draft,
                bon,
                segment_ids,
                group_indices,
                max_k,
                tok_temps,
                tok_top_k,
                tok_top_p,
                accept_u,
                recover_u_seed,
                vs,
                tp_size,
                None,
                False,
                apply_topk_topp,
                lq,
                apply_topk_topp,
                apply_topk_topp,
                radix=4,
                all_reduce_sum=ar_sum,
                all_gather=ag,
            )
            rank_bonus[rank] = bon
            rank_out[rank] = out
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=_run, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert not errors, errors

    for r in range(tp_size):
        rb = rank_bonus[r]
        ro = rank_out[r]
        assert rb is not None and ro is not None
        assert torch.equal(rb, ref_bonus), f"bonus mismatch rank={r}"
        assert torch.equal(ro, ref_out), f"rejection mismatch rank={r}"


def test_sharded_spec_verify_step_eligibility_and_head_owner(monkeypatch):
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    from vllm_torchtpu.runner import distributed_sampling as runner_dist
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    head = SimpleNamespace(
        tp_size=8,
        num_embeddings_per_partition=64,
        org_vocab_start_index=torch.tensor(64, dtype=torch.int64),
        num_org_vocab_padding=torch.tensor(8, dtype=torch.int64),
        shard_indices=SimpleNamespace(num_added_elements=0),
    )
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        proc = LogitsProcessor(vocab_size=512, scale=1.0)
    owner = SimpleNamespace(lm_head=head, logits_processor=proc)

    runner: Any = TPUModelRunner.__new__(TPUModelRunner)
    runner.model = owner
    runner.vocab_size = 512
    runner.speculative_config = object()
    runner.rejection_sampler = object()
    runner._sharded_vocab_start_i32 = None
    runner._dp_lockstep_enabled = lambda: False
    monkeypatch.setattr(
        runner_dist, "_find_passthrough_head_owner", lambda _m: (owner, None)
    )

    assert runner._resolve_sharded_spec_verify_owner() is owner
    runner._sharded_spec_verify_owner = owner
    vs, tp, sv = runner._sharded_spec_head_meta()
    assert vs.dtype == torch.int32 and int(vs.item()) == 64
    assert (tp, sv) == (8, 64)

    # Disables cleanly under EP-DP lockstep.
    runner._dp_lockstep_enabled = lambda: True
    assert runner._resolve_sharded_spec_verify_owner() is None

    # Step gating: non-greedy without logprobs, grammar, or min_tokens.
    runner.input_batch = SimpleNamespace(
        all_greedy=False,
        max_num_logprobs=None,
        req_id_to_index={"r0": 0},
        req_ids=["r0"],
    )
    runner._thinking_budget = None
    runner._min_tokens = SimpleNamespace(any_in=lambda _x: False)
    runner._repetition_penalty = SimpleNamespace(active=lambda _x: False)
    runner.requests = {"r0": SimpleNamespace(sampling_params=None)}
    assert runner._sharded_spec_verify_step_eligible() is True

    runner.input_batch.all_greedy = True
    assert runner._sharded_spec_verify_step_eligible() is False

    runner.input_batch.all_greedy = False
    runner.requests["r0"].sampling_params = SimpleNamespace(structured_outputs=object())
    assert runner._sharded_spec_verify_step_eligible() is False

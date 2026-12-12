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
    RejectionSampler,
    _random_rejection_sample_with_segment,
    _sharded_fused_verify_and_bonus_impl,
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


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("draft_mode", ["none", "fp32", "bf16"])
@pytest.mark.parametrize("block_verify", [False, True])
@pytest.mark.parametrize("fast_coll", [False, True])
def test_sharded_fused_verify_and_bonus_bit_exact_parity(
    tp_size: int, draft_mode: str, block_verify: bool, fast_coll: bool
):
    """DS-1 single-graph _sharded_fused_verify_and_bonus_impl matches unfused
    sharded bonus + rejection (and dense full-vocab reference) 0-ULP identically."""
    if block_verify and draft_mode == "none":
        pytest.skip("block_verify requires draft_probs")
    g = torch.Generator().manual_seed(8812 + tp_size + int(block_verify))
    v_full = 256
    v_shard = v_full // tp_size
    batch_size = 8
    max_k = 4
    total_tokens = 24
    raw_rows = total_tokens + batch_size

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
    draft_token_ids[1] = -1

    # Shuffle bonus & target rows inside a shared logits buffer [T + B, V_full].
    perm = torch.randperm(raw_rows, generator=g)
    raw_logits = torch.randn((raw_rows, v_full), dtype=torch.float32, generator=g) * 2.0
    target_logits_indices = perm[:total_tokens].to(torch.int32)
    bonus_logits_indices = perm[total_tokens:].to(torch.int32)
    target_logits = torch.index_select(raw_logits, 0, target_logits_indices)
    bonus_logits = torch.index_select(raw_logits, 0, bonus_logits_indices)

    req_temps = torch.tensor([[0.0], [1.0], [1.0], [0.8], [1.0], [1.2], [1.0], [1.0]])
    req_top_k = torch.tensor(
        [[0], [0], [16], [0], [0], [8], [0], [0]], dtype=torch.int32
    )
    req_top_p = torch.tensor(
        [[1.0], [0.99], [0.9], [0.99], [0.99], [0.95], [1.0], [0.5]]
    )
    safe_seg = segment_ids.clamp(0, batch_size - 1)
    tok_temps = req_temps[safe_seg]
    tok_top_k = req_top_k[safe_seg]
    tok_top_p = req_top_p[safe_seg]

    accept_u = torch.rand((total_tokens,), dtype=torch.float32, generator=g)
    recover_u_seed = torch.rand((total_tokens, 1), dtype=torch.float32, generator=g)
    bonus_u_seed = torch.rand((batch_size, 1), dtype=torch.float32, generator=g)
    verify_u = torch.cat([accept_u, recover_u_seed[:, 0], bonus_u_seed[:, 0]])

    if draft_mode == "none":
        draft_probs_full = None
    else:
        raw_q = torch.softmax(
            target_logits + 0.5 * torch.randn_like(target_logits), dim=-1
        )
        draft_probs_full = raw_q.to(torch.bfloat16) if draft_mode == "bf16" else raw_q

    # Full-vocab dense reference (including stateless 1-col recover_u and block_verify).
    b_greedy = torch.argmax(bonus_logits, dim=-1).to(torch.int32)
    b_scaled = bonus_logits / (req_temps + 1e-9)
    b_masked = apply_top_k_top_p(b_scaled, req_top_k, req_top_p)
    b_probs = torch.softmax(b_masked, dim=-1)
    b_exp = -torch.log(_stateless_uniform_open(bonus_u_seed, v_full))
    b_sampled = torch.argmax(
        b_probs / (b_exp + torch.finfo(torch.float32).tiny), dim=-1
    ).to(torch.int32)
    ref_bonus = torch.where(req_temps.squeeze(-1) == 0, b_greedy, b_sampled)

    ref_fn: Any = getattr(
        _random_rejection_sample_with_segment,
        "__wrapped__",
        _random_rejection_sample_with_segment,
    )
    ref_dense = ref_fn(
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
        recover_u_seed,  # 1-col stateless seed expansion on dense path too!
        None,
        False,
        0,
        True,
        draft_probs_full,
        True,
        True,
        block_verify,
    )

    barrier, make_ops = _make_simulated_tp_collectives(tp_size)
    fused_out: list[torch.Tensor | None] = [None] * tp_size
    unfused_out: list[torch.Tensor | None] = [None] * tp_size
    errors: list[BaseException] = []

    def _run(rank: int):
        try:
            ar_sum, ag = make_ops(rank)
            start = rank * v_shard
            vs = torch.tensor(start, dtype=torch.int32)
            rank_mask = torch.zeros((1, tp_size, 1), dtype=torch.bool)
            rank_mask[0, rank, 0] = True
            rm = rank_mask if fast_coll else None
            lr = raw_logits[:, start : start + v_shard]
            lb = bonus_logits[:, start : start + v_shard]
            lt = target_logits[:, start : start + v_shard]
            lq = (
                None
                if draft_probs_full is None
                else draft_probs_full[:, start : start + v_shard]
            )
            fused_out[rank] = _sharded_fused_verify_and_bonus_impl(
                lr,
                bonus_logits_indices,
                target_logits_indices,
                draft_token_ids,
                num_draft,
                segment_ids,
                group_indices,
                max_k,
                req_temps,
                req_top_k,
                req_top_p,
                verify_u,
                vs,
                tp_size,
                apply_topk_topp=True,
                local_draft_probs=lq,
                apply_topk=True,
                apply_topp=True,
                block_verify=block_verify,
                radix=4,
                rank_mask=rm,
                fast_coll=fast_coll,
                all_reduce_sum=ar_sum,
                all_gather=ag,
            )
            bon = sharded_sample_bonus_tokens_impl(
                lb,
                req_temps,
                req_top_k,
                req_top_p,
                bonus_u_seed,
                vs,
                tp_size,
                apply_topk=True,
                apply_topp=True,
                radix=4,
                rank_mask=rm,
                fast_coll=fast_coll,
                all_reduce_sum=ar_sum,
                all_gather=ag,
            )
            unfused_out[rank] = _sharded_random_rejection_sample_with_segment_impl(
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
                True,
                lq,
                True,
                True,
                block_verify,
                radix=4,
                rank_mask=rm,
                fast_coll=fast_coll,
                all_reduce_sum=ar_sum,
                all_gather=ag,
            )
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
        fo = fused_out[r]
        uo = unfused_out[r]
        assert fo is not None and uo is not None
        assert torch.equal(fo, uo), f"fused != unfused rank={r}"
        assert torch.equal(fo, ref_dense), f"fused != dense ref rank={r}"


def test_block_verify_rescues_early_token_and_stateless_recover_u(monkeypatch):
    """Exact block verification rescues an earlier low-ratio token when a later
    position has p/q > 1 (while standard per-token verification rejects)."""
    monkeypatch.setenv("TPU_BLOCK_REJECTION_SAMPLE", "1")
    monkeypatch.setenv("TPU_REJECTION_STATELESS_RECOVER_U", "1")
    sampler = RejectionSampler()
    assert sampler.block_verify_mode is True
    assert sampler.stateless_recover_u is True

    # 2 draft tokens for req 0:
    # token 0: p=0.25, q=0.50 -> r_0 = 0.5 -> c_1 = 0.5
    # token 1: p=0.80, q=0.20 -> r_1 = 4.0 -> c_2 = min(1.0, 0.5 * 4.0) = 1.0
    # Standard token-by-token with u=[0.8, 0.1] rejects at 0 (0.8*0.5 >= 0.25).
    # Block verification accepts both (u_1=0.1 < c_2=1.0 -> accept count = 2)!
    ref_fn: Any = getattr(
        _random_rejection_sample_with_segment,
        "__wrapped__",
        _random_rejection_sample_with_segment,
    )
    target_probs = torch.tensor(
        [[0.25, 0.75, 0.0, 0.0], [0.0, 0.80, 0.20, 0.0]], dtype=torch.float32
    )
    target_logits = torch.log(target_probs.clamp(min=1e-30))
    draft_probs = torch.tensor(
        [[0.50, 0.50, 0.0, 0.0], [0.0, 0.20, 0.80, 0.0]], dtype=torch.float32
    )
    common = dict(
        draft_token_ids=torch.tensor([0, 1], dtype=torch.int32),
        target_logits=target_logits,
        num_draft_tokens=torch.tensor([2], dtype=torch.int32),
        bonus_token_ids=torch.tensor([3], dtype=torch.int32),
        segment_ids=torch.tensor([0, 0], dtype=torch.int64),
        group_indices=torch.tensor([0, 1], dtype=torch.int32),
        max_draft_tokens=2,
        temperatures=torch.ones((2, 1), dtype=torch.float32),
        top_k=torch.zeros((2, 1), dtype=torch.int32),
        top_p=torch.ones((2, 1), dtype=torch.float32),
        accept_u=torch.tensor([0.8, 0.1], dtype=torch.float32),
        recover_u=torch.tensor([[0.4], [0.6]], dtype=torch.float32),
        synthetic_conditional_rates=None,
        synthetic_mode=False,
        topk_candidates=0,
        apply_topk_topp=False,
        draft_probs=draft_probs,
        apply_topk=False,
        apply_topp=False,
    )
    std_out = ref_fn(**common, block_verify=False)
    blk_out = ref_fn(**common, block_verify=True)
    assert std_out[0, 0].item() != 0  # rejected at pos 0
    assert blk_out.tolist() == [[0, 1, 3]]  # rescued pos 0 and appended bonus 3

    # Verify 1-col stateless recover_u matches pre-expanded _stateless_uniform_open.
    expanded_u = _stateless_uniform_open(common["recover_u"], target_logits.shape[-1])
    common_expanded = dict(common, recover_u=expanded_u)
    assert torch.equal(blk_out, ref_fn(**common_expanded, block_verify=True))


def test_runner_split_mask_and_fused_bonus_flags(monkeypatch):
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    runner: Any = TPUModelRunner.__new__(TPUModelRunner)
    runner.input_batch = SimpleNamespace(no_top_k=True, no_top_p=False)
    runner._sharded_spec_rank_mask = None

    monkeypatch.setenv("TPU_TOPK_TOPP_SPLIT_MASK", "0")
    assert runner._sampler_apply_topk_topp_flags() == (True, True)

    monkeypatch.setenv("TPU_TOPK_TOPP_SPLIT_MASK", "1")
    assert runner._sampler_apply_topk_topp_flags() == (False, True)

    runner.input_batch = SimpleNamespace(no_top_k=True, no_top_p=True)
    assert runner._sampler_apply_topk_topp_flags() == (False, False)

    monkeypatch.setenv("TPU_SHARDED_SPEC_VERIFY_FUSED_BONUS", "0")
    assert runner._sharded_spec_verify_fused_bonus_enabled() is False
    monkeypatch.setenv("TPU_SHARDED_SPEC_VERIFY_FUSED_BONUS", "1")
    assert runner._sharded_spec_verify_fused_bonus_enabled() is True

    monkeypatch.setenv("TPU_SHARDED_TOPP_FAST_COLL", "0")
    assert runner._sharded_spec_rank_mask_tensor(4, torch.device("cpu")) is None
    monkeypatch.setenv("TPU_SHARDED_TOPP_FAST_COLL", "1")
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_tensor_model_parallel_rank",
        lambda: 2,
    )
    mask = runner._sharded_spec_rank_mask_tensor(4, torch.device("cpu"))
    assert mask is not None and mask.shape == (1, 4, 1) and mask.dtype == torch.bool
    assert mask.squeeze().tolist() == [False, False, True, False]


def test_precompile_sharded_spec_verify_warms_none_and_draft_probs(monkeypatch):
    """_precompile_sharded_spec_verify warms both draft_probs=None and non-None
    when has_prob_drafter=True, for both fused_bonus=True and fused_bonus=False."""
    from contextlib import nullcontext

    from vllm_torchtpu.runner import tpu_runner
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    drafter: Any = DSparkProposer.__new__(DSparkProposer)
    drafter.probabilistic_drafting = True
    drafter._draft_probs_dtype = torch.bfloat16

    runner: Any = tpu_runner.TPUModelRunner.__new__(tpu_runner.TPUModelRunner)
    monkeypatch.setattr(
        tpu_runner.TPUModelRunner, "_is_async_drafter", property(lambda _self: True)
    )
    runner._sharded_spec_verify_owner = object()
    runner._sharded_spec_rank_mask = None
    runner._hidden_states_dtype = torch.bfloat16
    runner.device = torch.device("cpu")
    runner.num_tokens_paddings = [4]
    runner.num_reqs_paddings = [1]
    runner.max_num_reqs = 1
    runner.model_config = SimpleNamespace(get_hidden_size=lambda: 8)
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    runner.drafter = drafter
    runner._precompile_timed = lambda _name: nullcontext()
    runner._sharded_spec_head_meta = lambda: (torch.tensor(0, dtype=torch.int32), 2, 8)
    runner._sharded_spec_rank_mask_tensor = lambda _tp, _dev: None
    runner._spec_verify_bucket_reachable = lambda _nt, _nr: True
    runner.get_pcp_planner = lambda: SimpleNamespace(
        uses_selected_logits_hidden_states=False
    )
    runner.compute_selected_sharded_logits = lambda _h, idx: torch.zeros(
        (idx.shape[0], 8), dtype=torch.bfloat16
    )
    runner.spec_gather_bonus_and_target_logits = lambda logits, b, t: (
        torch.zeros((b.shape[0], logits.shape[1]), dtype=logits.dtype),
        torch.zeros((t.shape[0], logits.shape[1]), dtype=logits.dtype),
    )

    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *_a, **_kw: None)
    monkeypatch.setenv("TPU_TOPK_TOPP_SPLIT_MASK", "0")

    # 1. fused_bonus=True: must warm both (None, block=False) and (tensor, block=True).
    fused_calls: list[tuple[bool, bool, bool, bool]] = []

    def _fake_fused(*_a, **kw):
        fused_calls.append(
            (
                kw["local_draft_probs"] is not None,
                bool(kw["block_verify"]),
                bool(kw["apply_topk"]),
                bool(kw["apply_topp"]),
            )
        )
        return torch.zeros((1, 4), dtype=torch.int32)

    monkeypatch.setenv("TPU_SHARDED_SPEC_VERIFY_FUSED_BONUS", "1")
    monkeypatch.setattr(tpu_runner, "sharded_fused_verify_and_bonus", _fake_fused)
    runner.rejection_sampler = SimpleNamespace(
        synthetic_mode=False, block_verify_mode=True
    )
    runner._precompile_sharded_spec_verify()
    assert fused_calls == [
        (False, False, True, True),
        (False, False, False, False),
        (True, True, True, True),
        (True, True, False, False),
    ]

    # 2. fused_bonus=False: must warm both None and non-None draft_probs.
    unfused_calls: list[tuple[bool, bool, bool]] = []

    class _FakeRejectionSampler:
        synthetic_mode = False
        block_verify_mode = False

        def __call__(self, *_a, **kw):
            unfused_calls.append(
                (
                    kw.get("draft_probs") is not None,
                    bool(kw["apply_topk"]),
                    bool(kw["apply_topp"]),
                )
            )
            return torch.zeros((1, 4), dtype=torch.int32)

    monkeypatch.setenv("TPU_SHARDED_SPEC_VERIFY_FUSED_BONUS", "0")
    monkeypatch.setattr(
        tpu_runner,
        "sharded_sample_bonus_tokens",
        lambda *_a, **_kw: torch.zeros((1, 1), dtype=torch.int32),
    )
    runner.rejection_sampler = _FakeRejectionSampler()
    runner._precompile_sharded_spec_verify()
    assert unfused_calls == [
        (False, True, True),
        (False, False, False),
        (True, True, True),
        (True, False, False),
    ]


def test_split_mask_topk_candidates_runtime_matches_precompile(monkeypatch):
    """When TPU_TOPK_TOPP_SPLIT_MASK=1 and topk_candidates > 0 with no_top_p=True,
    runtime normalizes (apply_topk, apply_topp) to (True, True) to match precompile."""
    from contextlib import nullcontext

    from vllm_torchtpu.runner import tpu_runner

    monkeypatch.setenv("TPU_TOPK_TOPP_SPLIT_MASK", "1")

    runner: Any = tpu_runner.TPUModelRunner.__new__(tpu_runner.TPUModelRunner)
    runner.device = torch.device("cpu")
    runner.vocab_size = 64
    runner.input_batch = SimpleNamespace(
        no_top_k=False,
        no_top_p=True,
        top_k_cpu_tensor=torch.tensor([32], dtype=torch.int32),
    )
    runner._build_padded_sampling_params = lambda _s, _e, t, **_kw: (
        torch.ones((t.shape[0], 1), dtype=torch.float32),
        torch.full((t.shape[0], 1), 32, dtype=torch.int32),
        torch.ones((t.shape[0], 1), dtype=torch.float32),
    )
    runner._sampler_topk_candidates = lambda *_a: 4
    runner._topk_candidate_blocks = lambda: 4

    # Check precompile variants for topk_candidates=4.
    runner.num_reqs_paddings = [1]
    runner.is_pooling_model = False
    runner._pp_is_last = True
    runner._hidden_states_dtype = torch.bfloat16
    runner._precompile_timed = lambda _name: nullcontext()
    monkeypatch.setattr(tpu_runner, "_rotate_precompile_sweep", lambda x, _r: x)
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda *_a, **_kw: None)

    precompiled_keys: list[tuple[bool, int, bool, bool, bool]] = []
    runtime_keys: list[tuple[bool, int, bool, bool, bool]] = []
    recording_precompile = True

    def _fake_sampler(*_a, **kw):
        key = (
            bool(kw["all_greedy"]),
            int(kw["topk_candidates"]),
            bool(kw["apply_topk_topp"]),
            bool(kw["apply_topk"]),
            bool(kw["apply_topp"]),
        )
        (precompiled_keys if recording_precompile else runtime_keys).append(key)
        return torch.zeros((1, 1), dtype=torch.int32)

    runner.sample_from_logits_func = _fake_sampler
    runner._precompile_sample_from_logits()
    assert (False, 4, True, True, True) in precompiled_keys
    assert (False, 4, True, True, False) not in precompiled_keys

    # Check both plain chunk sampling and dense spec-verify chunk sampling match.
    recording_precompile = False
    runner._sample_chunk_logits(
        torch.zeros((1, 64), dtype=torch.float32),
        cur_start_idx=0,
        cur_end_idx=1,
        all_greedy=False,
        grammar_output=None,
        sampling_generator=None,
    )
    assert runtime_keys[-1] == (False, 4, True, True, True)
    assert runtime_keys[-1] in precompiled_keys

    verify_calls: list[tuple[int, bool, bool, bool]] = []
    runner.drafter = None
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=2)
    runner.spec_gather_bonus_and_target_logits = lambda logits, b, t: (
        logits[:1],
        logits[:2],
    )

    def _fake_rej(*_a, **kw):
        verify_calls.append(
            (
                int(kw["topk_candidates"]),
                bool(kw["apply_topk_topp"]),
                bool(kw["apply_topk"]),
                bool(kw["apply_topp"]),
            )
        )
        return torch.zeros((1, 3), dtype=torch.int32)

    _fake_rej.synthetic_mode = False
    runner.rejection_sampler = _fake_rej
    md = SimpleNamespace(
        draft_token_ids=torch.zeros(2, dtype=torch.int32),
        bonus_logits_indices=torch.zeros(1, dtype=torch.int32),
        target_logits_indices=torch.zeros(2, dtype=torch.int32),
        draft_lengths=torch.tensor([2], dtype=torch.int32),
        draft_lengths_cpu=torch.tensor([2], dtype=torch.int32),
        segment_ids=torch.zeros(2, dtype=torch.int64),
        group_indices=torch.arange(2, dtype=torch.int32),
    )
    runner._sample_spec_verify_chunk(
        torch.zeros((2, 64), dtype=torch.float32),
        md,
        grammar_output=None,
        scheduler_output=SimpleNamespace(scheduled_spec_decode_tokens={}),
        cur_start_idx=0,
        cur_end_idx=1,
        all_greedy=False,
        sampling_generator=None,
    )
    assert verify_calls == [(4, True, True, True)]

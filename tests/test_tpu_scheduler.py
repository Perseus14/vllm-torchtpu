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
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_torchtpu import envs
from vllm_torchtpu.core.tpu_scheduler import (
    _MAX_BUCKET_HOLD_STEPS,
    TpuDpScheduler,
)


def _make_scheduler(
    waiting=(),
    drain_prefill=False,
    *,
    running=(),
    compile_sizes=(16, 32, 64, 128),
    num_spec_tokens=3,
    max_num_active_reqs=32,
):
    scheduler = TpuDpScheduler.__new__(TpuDpScheduler)
    scheduler.waiting = list(waiting)
    scheduler.kv_holding_waiting = []
    scheduler.running = list(running)
    scheduler.num_waiting_for_streaming_input = 0
    scheduler._pause_state = PauseState.UNPAUSED
    scheduler._drain_prefill = drain_prefill
    scheduler.prefill_capacity_bound = False
    scheduler.max_num_active_reqs = max_num_active_reqs
    scheduler.num_spec_tokens = num_spec_tokens
    scheduler.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(compile_sizes=list(compile_sizes))
    )
    scheduler.scheduler_config = SimpleNamespace(
        enable_chunked_prefill=True,
        max_num_batched_tokens=1024,
        long_prefill_token_threshold=0,
    )
    scheduler.max_num_scheduled_tokens = 1024
    return scheduler


def _req(req_id: str):
    return SimpleNamespace(request_id=req_id)


def _report_dp_bounds(scheduler: TpuDpScheduler, min_reqs: int, max_reqs: int) -> None:
    with patch.object(AsyncScheduler, "update_from_output", return_value={}):
        scheduler.update_from_output(
            SimpleNamespace(),
            SimpleNamespace(dp_running_reqs_bounds=(min_reqs, max_reqs)),
        )


def test_unthrottled_step_opens_drain_window():
    scheduler = _make_scheduler(waiting=[object()])
    expected = object()

    with patch.object(AsyncScheduler, "schedule", return_value=expected) as schedule:
        result = scheduler.schedule(throttle_prefills=False)

    assert result is expected
    schedule.assert_called_once_with(False)
    assert scheduler._drain_prefill is True
    # Upstream throttling is neutralized so the cadence is the only clock.
    assert scheduler.prefill_capacity_bound is True


def test_throttled_step_pauses_new_requests():
    scheduler = _make_scheduler(waiting=[object()])
    expected = object()
    seen = {}

    def capture(*args, **kwargs):
        seen["pause_state"] = scheduler._pause_state
        return expected

    with patch.object(AsyncScheduler, "schedule", side_effect=capture) as schedule:
        result = scheduler.schedule(throttle_prefills=True)

    assert result is expected
    schedule.assert_called_once_with(False)
    assert seen["pause_state"] is PauseState.PAUSED_NEW
    assert scheduler._pause_state is PauseState.UNPAUSED


def test_drain_spans_throttled_steps_until_queue_empties():
    scheduler = _make_scheduler(waiting=[object()], drain_prefill=True)
    seen = {}

    def capture(*args, **kwargs):
        seen["pause_state"] = scheduler._pause_state
        return object()

    # A throttled step keeps draining while requests are still waiting.
    with patch.object(AsyncScheduler, "schedule", side_effect=capture):
        scheduler.schedule(throttle_prefills=True)

    assert seen["pause_state"] is PauseState.UNPAUSED
    assert scheduler._drain_prefill is True

    # Once the queue drains, the window closes and buffering resumes.
    scheduler.waiting = []
    with patch.object(AsyncScheduler, "schedule", side_effect=capture):
        scheduler.schedule(throttle_prefills=True)

    assert seen["pause_state"] is PauseState.PAUSED_NEW
    assert scheduler._drain_prefill is False


def test_pause_state_restored_when_schedule_raises():
    scheduler = _make_scheduler(waiting=[object()])

    with (
        patch.object(AsyncScheduler, "schedule", side_effect=RuntimeError),
        pytest.raises(RuntimeError),
    ):
        scheduler.schedule(throttle_prefills=True)

    assert scheduler._pause_state is PauseState.UNPAUSED


@pytest.mark.parametrize(
    ("num_running", "dp_bounds", "expected_cap"),
    [
        # c=16 (K=3 -> 4 tok/req, bucket 16 holds 4): peer has room -> hold at 4.
        (4, (3, 4), 4),
        # c=32 (bucket 32 holds 8): peer has room -> hold at 8.
        (8, (7, 8), 8),
        # Another rank already pushed DP bucket to 64 (holds 16): catch up to 16.
        (8, (8, 9), 16),
    ],
)
def test_bucket_admission_holds_overflow_while_peer_has_room(
    num_running, dp_bounds, expected_cap
):
    scheduler = _make_scheduler(
        running=[_req(f"r{i}") for i in range(num_running)],
        waiting=[_req("wait0")],
    )
    _report_dp_bounds(scheduler, *dp_bounds)
    seen = {}

    def capture(*args, **kwargs):
        seen["max_num_active_reqs"] = scheduler.max_num_active_reqs
        seen["pause_state"] = scheduler._pause_state
        return object()

    with patch.object(AsyncScheduler, "schedule", side_effect=capture):
        scheduler.schedule(throttle_prefills=False)

    assert seen["max_num_active_reqs"] == expected_cap
    assert scheduler.max_num_active_reqs == 32
    if num_running >= expected_cap:
        # Held at bucket boundary: drain closes so throttled steps pause.
        assert scheduler._drain_prefill is False
        with patch.object(AsyncScheduler, "schedule", side_effect=capture):
            scheduler.schedule(throttle_prefills=True)
        assert seen["pause_state"] is PauseState.PAUSED_NEW
        assert scheduler._pause_state is PauseState.UNPAUSED


def test_bucket_admission_admits_up_to_bucket_and_holds_rest():
    scheduler = _make_scheduler(
        running=[_req(f"r{i}") for i in range(3)],
        waiting=[_req("w1"), _req("w2")],
    )
    _report_dp_bounds(scheduler, 3, 4)

    def admit_up_to_cap(*args, **kwargs):
        while (
            len(scheduler.running) < scheduler.max_num_active_reqs and scheduler.waiting
        ):
            scheduler.running.append(scheduler.waiting.pop(0))
        return object()

    with patch.object(AsyncScheduler, "schedule", side_effect=admit_up_to_cap):
        scheduler.schedule(throttle_prefills=False)

    assert [r.request_id for r in scheduler.running] == ["r0", "r1", "r2", "w1"]
    assert [r.request_id for r in scheduler.waiting] == ["w2"]
    assert scheduler._drain_prefill is False


@pytest.mark.parametrize(
    ("num_running", "dp_bounds", "expected_next_cap"),
    [
        # c=16 full across all ranks: admit into bucket 32 (cap 8) without queuing.
        (4, (4, 4), 8),
        # c=32 full across all ranks: admit into bucket 64 (cap 16) without queuing.
        (8, (8, 8), 16),
    ],
)
def test_bucket_admission_does_not_queue_for_seats_when_all_ranks_full(
    num_running, dp_bounds, expected_next_cap
):
    scheduler = _make_scheduler(
        running=[_req(f"r{i}") for i in range(num_running)],
        waiting=[_req("w1")],
    )
    _report_dp_bounds(scheduler, *dp_bounds)
    seen = {}

    def admit_up_to_cap(*args, **kwargs):
        seen["max_num_active_reqs"] = scheduler.max_num_active_reqs
        scheduler.running.append(scheduler.waiting.pop(0))
        return object()

    with patch.object(AsyncScheduler, "schedule", side_effect=admit_up_to_cap):
        scheduler.schedule(throttle_prefills=False)

    assert seen["max_num_active_reqs"] == expected_next_cap
    assert len(scheduler.running) == num_running + 1
    assert scheduler.waiting == []


def test_bucket_admission_noop_cases_and_exception_restore():
    # Empty engine never holds even if peer has requests.
    empty = _make_scheduler(running=[], waiting=[_req("w1")])
    _report_dp_bounds(empty, 0, 4)
    seen = {}

    def capture(sched):
        def _fn(*args, **kwargs):
            seen["max_num_active_reqs"] = sched.max_num_active_reqs
            return object()

        return _fn

    with patch.object(AsyncScheduler, "schedule", side_effect=capture(empty)):
        empty.schedule(throttle_prefills=False)
    assert seen["max_num_active_reqs"] == 32

    # Unconfigured compile_sizes or K=0 fallback.
    no_sizes = _make_scheduler(
        running=[_req(f"r{i}") for i in range(4)],
        waiting=[_req("w1")],
        compile_sizes=(),
    )
    _report_dp_bounds(no_sizes, 3, 4)
    with patch.object(AsyncScheduler, "schedule", side_effect=capture(no_sizes)):
        no_sizes.schedule(throttle_prefills=False)
    assert seen["max_num_active_reqs"] == 32

    # K=0 (1 decode token per request) uses bucket 16 -> cap 16.
    ar_only = _make_scheduler(
        running=[_req(f"r{i}") for i in range(16)],
        waiting=[_req("w1")],
        num_spec_tokens=0,
    )
    _report_dp_bounds(ar_only, 15, 16)
    with patch.object(AsyncScheduler, "schedule", side_effect=capture(ar_only)):
        ar_only.schedule(throttle_prefills=False)
    assert seen["max_num_active_reqs"] == 16

    # Explicit None from non-lockstep runner disables clamping even after a
    # prior lockstep report; empty runner output missing the attribute keeps it.
    with patch.object(AsyncScheduler, "update_from_output", return_value={}):
        ar_only.update_from_output(
            SimpleNamespace(),
            SimpleNamespace(dp_running_reqs_bounds=None),
        )
    with patch.object(AsyncScheduler, "schedule", side_effect=capture(ar_only)):
        ar_only.schedule(throttle_prefills=False)
    assert seen["max_num_active_reqs"] == 32

    _report_dp_bounds(ar_only, 15, 16)
    with patch.object(AsyncScheduler, "update_from_output", return_value={}):
        ar_only.update_from_output(SimpleNamespace(), SimpleNamespace())
    with patch.object(AsyncScheduler, "schedule", side_effect=capture(ar_only)):
        ar_only.schedule(throttle_prefills=False)
    assert seen["max_num_active_reqs"] == 16

    # Exception restores max_num_active_reqs.
    with (
        patch.object(AsyncScheduler, "schedule", side_effect=RuntimeError),
        pytest.raises(RuntimeError),
    ):
        ar_only.schedule(throttle_prefills=False)
    assert ar_only.max_num_active_reqs == 32


def test_bucket_admission_anti_starvation_and_head_change_reset():
    scheduler = _make_scheduler(
        running=[_req(f"r{i}") for i in range(4)],
        waiting=[_req("w1")],
    )
    _report_dp_bounds(scheduler, 3, 4)
    caps: list[int] = []

    def record(*args, **kwargs):
        caps.append(scheduler.max_num_active_reqs)
        return object()

    with patch.object(AsyncScheduler, "schedule", side_effect=record):
        # Step 0 opens cadence and starts holding w1.
        scheduler.schedule(throttle_prefills=False)
        # Throttled steps advance wait counter while still paused.
        for _ in range(_MAX_BUCKET_HOLD_STEPS - 3):
            scheduler.schedule(throttle_prefills=True)
        # Next cadence before limit still holds w1.
        scheduler.schedule(throttle_prefills=False)
        assert caps[-1] == 4

        # Wait budget reached on next cadence: anti-starvation releases w1.
        scheduler.schedule(throttle_prefills=False)
        assert caps[-1] == 32

    # Different waiting head resets any stale hold progress.
    scheduler._bucket_held_req_id = "old_req"
    scheduler._bucket_hold_steps = _MAX_BUCKET_HOLD_STEPS
    scheduler.waiting = [_req("new_req")]
    with patch.object(AsyncScheduler, "schedule", side_effect=record):
        scheduler.schedule(throttle_prefills=False)
    assert caps[-1] == 4


def test_bucket_admission_preserves_smaller_user_max_active_reqs():
    scheduler = _make_scheduler(
        running=[_req(f"r{i}") for i in range(2)],
        waiting=[_req("w1")],
        max_num_active_reqs=2,
    )
    _report_dp_bounds(scheduler, 1, 2)
    seen = {}

    def capture(*args, **kwargs):
        seen["max_num_active_reqs"] = scheduler.max_num_active_reqs
        return object()

    with patch.object(AsyncScheduler, "schedule", side_effect=capture):
        scheduler.schedule(throttle_prefills=False)

    assert seen["max_num_active_reqs"] == 2
    assert scheduler._bucket_held_req_id is None


def test_cadence_prefill_default_off():
    """TPU_DP_SCHED_CADENCE_PREFILL defaults off and preserves legacy drain."""
    assert envs.TPU_DP_SCHED_CADENCE_PREFILL is False


def test_cadence_prefill_throttled_step_pauses_new_and_clears_drain(monkeypatch):
    monkeypatch.setattr(envs, "TPU_DP_SCHED_CADENCE_PREFILL", True)
    scheduler = _make_scheduler(waiting=[_req("w0")], drain_prefill=True)
    seen = {}

    def capture(*args, **kwargs):
        seen["pause_state"] = scheduler._pause_state
        return object()

    with patch.object(AsyncScheduler, "schedule", side_effect=capture) as schedule:
        scheduler.schedule(throttle_prefills=True)

    schedule.assert_called_once_with(False)
    assert seen["pause_state"] is PauseState.PAUSED_NEW
    assert scheduler._pause_state is PauseState.UNPAUSED
    assert scheduler._drain_prefill is False


@pytest.mark.parametrize(
    ("num_decode", "num_prefill", "num_waiting", "user_thresh", "expected_thresh"),
    [
        # 4 queued, empty running, mb=1024 -> 1024 // 4 = 256 tokens/prompt.
        (0, 0, 4, 0, 256),
        # 8 decoding reqs at K=7 (8 tok/req = 64 tokens) -> 960 // 4 = 240.
        (8, 0, 4, 0, 240),
        # 1 leftover running prefill + 4 queued -> 1024 // 5 = 204.
        (0, 1, 4, 0, 204),
        # Single queued prompt with no running prefill -> leave threshold at 0.
        (0, 0, 1, 0, 0),
        # Smaller explicit user threshold is preserved.
        (0, 0, 4, 128, 128),
    ],
)
def test_cadence_prefill_splits_budget_and_restores_threshold(
    monkeypatch, num_decode, num_prefill, num_waiting, user_thresh, expected_thresh
):
    monkeypatch.setattr(envs, "TPU_DP_SCHED_CADENCE_PREFILL", True)
    running = [_req(f"p{i}") for i in range(num_prefill)] + [
        SimpleNamespace(request_id=f"d{i}", is_prefill_chunk=False)
        for i in range(num_decode)
    ]
    for r in running[:num_prefill]:
        r.is_prefill_chunk = True
    scheduler = _make_scheduler(
        running=running,
        waiting=[_req(f"w{i}") for i in range(num_waiting)],
        num_spec_tokens=7,
    )
    scheduler.scheduler_config.long_prefill_token_threshold = user_thresh
    seen = {}

    def capture(*args, **kwargs):
        seen["threshold"] = scheduler.scheduler_config.long_prefill_token_threshold
        seen["max_num_active_reqs"] = scheduler.max_num_active_reqs
        return object()

    with patch.object(AsyncScheduler, "schedule", side_effect=capture):
        scheduler.schedule(throttle_prefills=False)

    assert seen["threshold"] == expected_thresh
    assert seen["max_num_active_reqs"] == 32
    assert scheduler.scheduler_config.long_prefill_token_threshold == user_thresh
    assert scheduler._drain_prefill is False

    # Exception still restores long_prefill_token_threshold.
    with (
        patch.object(AsyncScheduler, "schedule", side_effect=RuntimeError),
        pytest.raises(RuntimeError),
    ):
        scheduler.schedule(throttle_prefills=False)
    assert scheduler.scheduler_config.long_prefill_token_threshold == user_thresh


def test_cadence_prefill_respects_bucket_admission_cap(monkeypatch):
    """Cadence packing clamps admissions at the DP decode-bucket cap."""
    monkeypatch.setattr(envs, "TPU_DP_SCHED_CADENCE_PREFILL", True)
    # 1) Full at c=16 edge (K=7 -> 8 tok/req, bkt=32 -> cap=4): holds overflow.
    held = _make_scheduler(
        running=[
            SimpleNamespace(request_id=f"d{i}", is_prefill_chunk=False)
            for i in range(4)
        ],
        waiting=[_req(f"w{i}") for i in range(4)],
        compile_sizes=(16, 32, 64, 128, 256),
        num_spec_tokens=7,
    )
    _report_dp_bounds(held, 3, 4)
    seen = {}

    def capture(sched):
        def _fn(*args, **kwargs):
            seen["max_num_active_reqs"] = sched.max_num_active_reqs
            seen["threshold"] = sched.scheduler_config.long_prefill_token_threshold
            return object()

        return _fn

    with patch.object(AsyncScheduler, "schedule", side_effect=capture(held)):
        held.schedule(throttle_prefills=False)
    assert seen["max_num_active_reqs"] == 4
    assert seen["threshold"] == 0
    assert held._bucket_held_req_id == "w0"
    assert held._bucket_hold_steps == 1

    # Throttled steps advance hold counter; anti-starvation releases at limit.
    with patch.object(AsyncScheduler, "schedule", side_effect=capture(held)):
        for _ in range(_MAX_BUCKET_HOLD_STEPS - 2):
            held.schedule(throttle_prefills=True)
        held.schedule(throttle_prefills=False)
    assert seen["max_num_active_reqs"] == 32

    # 2) Partial room at c=32 edge (bkt=64 -> cap=8, running=6 -> slot_room=2):
    # cadence splits remaining budget across only the 2 seats that fit the bucket.
    partial = _make_scheduler(
        running=[
            SimpleNamespace(request_id=f"d{i}", is_prefill_chunk=False)
            for i in range(6)
        ],
        waiting=[_req(f"w{i}") for i in range(4)],
        compile_sizes=(16, 32, 64, 128, 256),
        num_spec_tokens=7,
    )
    _report_dp_bounds(partial, 5, 8)

    def admit_up_to_cap(*args, **kwargs):
        seen["max_num_active_reqs"] = partial.max_num_active_reqs
        seen["threshold"] = partial.scheduler_config.long_prefill_token_threshold
        while len(partial.running) < partial.max_num_active_reqs and partial.waiting:
            partial.running.append(partial.waiting.pop(0))
        return object()

    with patch.object(AsyncScheduler, "schedule", side_effect=admit_up_to_cap):
        partial.schedule(throttle_prefills=False)
    assert seen["max_num_active_reqs"] == 8
    # avail = 1024 - 6*8 = 976; 2 remaining seats -> 976 // 2 = 488.
    assert seen["threshold"] == 488
    assert len(partial.running) == 8
    assert [r.request_id for r in partial.waiting] == ["w2", "w3"]
    assert partial._bucket_held_req_id == "w2"
    assert partial._drain_prefill is False


def _build_real_dp_scheduler(
    model_config: ModelConfig,
    *,
    num_blocks: int = 1024,
    max_num_seqs: int = 32,
    max_num_batched_tokens: int = 1024,
    num_spec_tokens: int = 7,
) -> tuple[TpuDpScheduler, object]:
    block_size = 16
    vllm_config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=2048,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=True,
            policy="fcfs",
        ),
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=block_size,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=False,
        ),
        parallel_config=ParallelConfig(),
        device_config=DeviceConfig(device="cpu"),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer0"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float16,
                ),
            )
        ],
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    register_all_kvcache_specs(vllm_config)
    scheduler = TpuDpScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=block_size,
    )
    # Simulate spec decode K without loading draft weights on CPU.
    scheduler.num_spec_tokens = num_spec_tokens
    init_none_hash(sha256)
    hasher = get_request_block_hasher(block_size, sha256)
    return scheduler, hasher


def _make_real_request(
    req_id: str, prompt_len: int, hasher, *, max_tokens: int = 16, seed: int = 0
) -> Request:
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    prompt = [seed * 100_000 + i for i in range(prompt_len)]
    return Request(req_id, prompt, params, None, block_hasher=hasher)


def _step_real_scheduler(
    scheduler: TpuDpScheduler, throttle_prefills: bool
) -> tuple[list[str], object]:
    out = scheduler.schedule(throttle_prefills=throttle_prefills)
    admitted = [r.req_id for r in out.scheduled_new_reqs]
    req_ids = list(out.num_scheduled_tokens.keys())
    if req_ids:
        runner_out = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[
                [] if scheduler.requests[rid].is_prefill_chunk else [42]
                for rid in req_ids
            ],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None for _ in req_ids],
        )
        scheduler.update_from_output(out, runner_out)
    return admitted, out


def test_cadence_prefill_real_dp4_burst_and_backlog_alignment(monkeypatch):
    """4 DP ranks start equal batches on cadence steps; backlog admits >1 cleanly."""
    monkeypatch.setattr(envs, "TPU_DP_SCHED_CADENCE_PREFILL", True)
    model_config = ModelConfig(
        model="facebook/opt-125m", dtype="float16", seed=42, max_model_len=2048
    )
    psi = 8
    ranks = [_build_real_dp_scheduler(model_config) for _ in range(4)]

    # Burst: 8 queued 1800-token prompts on each DP rank (32 prompts across DP4).
    for dp_idx, (sched, hasher) in enumerate(ranks):
        for p in range(8):
            sched.add_request(
                _make_real_request(
                    f"dp{dp_idx}_r{p}",
                    1800,
                    hasher,
                    max_tokens=16,
                    seed=dp_idx * 10 + p,
                )
            )

    admitted_per_step: list[list[list[str]]] = []
    for step in range(psi + 1):
        throttle = step % psi != 0
        step_admitted = []
        for sched, _ in ranks:
            admitted, out = _step_real_scheduler(sched, throttle)
            step_admitted.append(admitted)
            if step == 0:
                # 4 prompts * 256 tokens = 1024 tokens on cadence step 0.
                assert out.total_num_scheduled_tokens == 1024
                assert all(out.num_scheduled_tokens[rid] == 256 for rid in admitted)
            # Async safety invariant: no completed prefill is ever held beyond
            # normal decode_stagger=1 (never breaks DSpark _pre_async_results).
            for req in sched.running:
                if not req.is_prefill_chunk:
                    assert req.next_decode_eligible_step <= sched.current_step + 1
        admitted_per_step.append(step_admitted)

    # Step 0 (cadence): all 4 ranks start the exact same count (4 prompts).
    assert [len(a) for a in admitted_per_step[0]] == [4, 4, 4, 4]
    # Steps 1..7 (throttled): zero off-cadence starts on any rank while chunks drain.
    for s in range(1, psi):
        assert [len(a) for a in admitted_per_step[s]] == [0, 0, 0, 0]
    # Step 8 (next cadence): all 4 ranks start the remaining 4 prompts together.
    assert [len(a) for a in admitted_per_step[psi]] == [4, 4, 4, 4]

    # Asymmetric arrivals during throttled steps wait until the next cadence tick;
    # a rank with a backlog (>1) starts more on that same cadence step.
    ranks2 = [_build_real_dp_scheduler(model_config) for _ in range(4)]
    counts = [1, 1, 1, 4]
    for dp_idx, ((sched, hasher), cnt) in enumerate(zip(ranks2, counts)):
        for p in range(cnt):
            sched.add_request(
                _make_real_request(
                    f"skew_dp{dp_idx}_r{p}",
                    1600,
                    hasher,
                    max_tokens=16,
                    seed=100 + dp_idx * 10 + p,
                )
            )
    # Throttled arrival step: all ranks defer admission.
    assert [_step_real_scheduler(s, True)[0] for s, _ in ranks2] == [[], [], [], []]
    # Next cadence step: ranks 0..2 start 1 each, rank 3 (backlog=4) starts 4.
    cadence_admitted = [_step_real_scheduler(s, False)[0] for s, _ in ranks2]
    assert [len(a) for a in cadence_admitted] == [1, 1, 1, 4]


def test_cadence_prefill_admits_even_with_leftover_running_prefill(monkeypatch):
    """A rank with a leftover prefill chunk still admits queued prompts on cadence."""
    monkeypatch.setattr(envs, "TPU_DP_SCHED_CADENCE_PREFILL", True)
    model_config = ModelConfig(
        model="facebook/opt-125m", dtype="float16", seed=42, max_model_len=2048
    )
    sched, hasher = _build_real_dp_scheduler(model_config, max_num_batched_tokens=512)
    sched.add_request(
        _make_real_request("inflight_long", 2000, hasher, max_tokens=16, seed=1)
    )
    # Cadence step 0: start inflight_long (512 tokens).
    admitted0, _ = _step_real_scheduler(sched, throttle_prefills=False)
    assert admitted0 == ["inflight_long"]
    assert sched.requests["inflight_long"].is_prefill_chunk is True

    # Add 2 queued requests during a throttled step: they must wait while
    # inflight_long drains another 512-token chunk (976 tokens still remaining).
    for p in range(2):
        sched.add_request(
            _make_real_request(f"queued_{p}", 1600, hasher, max_tokens=16, seed=10 + p)
        )
    admitted1, _ = _step_real_scheduler(sched, throttle_prefills=True)
    assert admitted1 == []
    assert sched.requests["inflight_long"].is_prefill_chunk is True

    # Next cadence step: inflight_long (still prefilling) shares budget with queued_0/1.
    admitted2, out2 = _step_real_scheduler(sched, throttle_prefills=False)
    assert admitted2 == ["queued_0", "queued_1"]
    assert set(out2.num_scheduled_tokens) == {"inflight_long", "queued_0", "queued_1"}

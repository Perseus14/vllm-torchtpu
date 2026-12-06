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
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState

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

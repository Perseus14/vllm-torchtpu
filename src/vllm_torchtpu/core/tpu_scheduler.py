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
from bisect import bisect_left
from collections.abc import Callable
from functools import wraps
from typing import Any

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput

from vllm_torchtpu import envs

logger = init_logger(__name__)

# Maximum consecutive steps to hold a waiting head at a bucket boundary while
# another DP rank has spare slots, bounding tail latency under skewed arrivals.
_MAX_BUCKET_HOLD_STEPS = 64
# Target minimum initial prefill chunk and max new prompts started together on
# a single cadence step under TPU_DP_SCHED_CADENCE_PREFILL=1.
_CADENCE_MIN_CHUNK_TOKENS = 192
_MAX_CADENCE_PREFILL_STARTS = 4
_MISSING = object()


def _bucket_for_tokens(compile_sizes: tuple[int, ...], num_tokens: int) -> int | None:
    """Return the smallest compiled bucket >= ``num_tokens``, or None."""
    idx = bisect_left(compile_sizes, num_tokens)
    if idx >= len(compile_sizes):
        return None
    return compile_sizes[idx]


class TpuDpScheduler(AsyncScheduler):
    """Scheduler that aligns prefill admission across DP ranks.

    vLLM passes a DP-synchronized scheduling signal through ``throttle_prefills``.
    This scheduler uses that signal to drain new prefill requests on aligned
    cadence steps while holding admissions that would spill the DP-wide decode
    bucket when another DP rank still has room in that bucket.
    """

    _drain_prefill: bool = False
    _dp_min_running_reqs: int | None = None
    _dp_max_running_reqs: int | None = None
    _bucket_held_req_id: object = None
    _bucket_hold_steps: int = 0
    _dp_prefill_sync: tuple[bool, int, bool] | None = None
    _prefill_wait_steps: int = 0

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._drain_prefill = False
        self._dp_min_running_reqs = None
        self._dp_max_running_reqs = None
        self._bucket_held_req_id = None
        self._bucket_hold_steps = 0
        self._dp_prefill_sync = None
        self._prefill_wait_steps = 0
        logger.info("TpuDpScheduler active")

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        bounds = getattr(model_runner_output, "dp_running_reqs_bounds", _MISSING)
        if bounds is None:
            # Explicit None from non-lockstep runners disables bucket clamping.
            self._dp_min_running_reqs = None
            self._dp_max_running_reqs = None
        elif bounds is not _MISSING:
            dp_min, dp_max = bounds  # type: ignore[misc]
            self._dp_min_running_reqs = int(dp_min)
            self._dp_max_running_reqs = int(dp_max)
        prefill_sync = getattr(model_runner_output, "dp_prefill_sync", _MISSING)
        if prefill_sync is None:
            self._dp_prefill_sync = None
        elif prefill_sync is not _MISSING:
            all_pf, wait_steps, any_dec = prefill_sync  # type: ignore[misc]
            self._dp_prefill_sync = (bool(all_pf), int(wait_steps), bool(any_dec))
        return super().update_from_output(scheduler_output, model_runner_output)

    def _compile_sizes(self) -> tuple[int, ...]:
        vllm_config = getattr(self, "vllm_config", None)
        compilation_config = getattr(vllm_config, "compilation_config", None)
        sizes = getattr(compilation_config, "compile_sizes", None)
        if not sizes:
            return ()
        return tuple(sorted(int(s) for s in sizes if int(s) > 0))

    def _num_active_reqs(self) -> int:
        return len(getattr(self, "running", ())) + int(
            getattr(self, "num_waiting_for_streaming_input", 0)
        )

    def _has_pending_waiting(self) -> bool:
        return bool(self.waiting or getattr(self, "kv_holding_waiting", None))

    def _num_pending_waiting(self) -> int:
        """Return total requests queued across waiting and KV-holding queues."""
        kv_holding = getattr(self, "kv_holding_waiting", None)
        return len(self.waiting) + (len(kv_holding) if kv_holding else 0)

    def _waiting_head_key(self) -> object:
        for queue in (getattr(self, "kv_holding_waiting", None), self.waiting):
            if not queue:
                continue
            req = queue.peek_request() if hasattr(queue, "peek_request") else queue[0]
            return getattr(req, "request_id", req)
        return None

    def _clear_bucket_hold(self) -> None:
        self._bucket_held_req_id = None
        self._bucket_hold_steps = 0

    def _advance_bucket_hold(self) -> None:
        head_key = self._waiting_head_key()
        if head_key is None or head_key != self._bucket_held_req_id:
            self._clear_bucket_hold()
            return
        self._bucket_hold_steps += 1

    def _bucket_admission_cap(self) -> int | None:
        if self._dp_max_running_reqs is None or self._dp_min_running_reqs is None:
            return None
        compile_sizes = self._compile_sizes()
        if not compile_sizes:
            return None
        n_active = self._num_active_reqs()
        if n_active <= 0:
            return None
        decode_tokens = 1 + max(0, int(getattr(self, "num_spec_tokens", 0)))
        effective_max = max(self._dp_max_running_reqs, n_active)
        dp_bucket = _bucket_for_tokens(compile_sizes, effective_max * decode_tokens)
        if dp_bucket is None:
            return None
        dp_cap = max(1, dp_bucket // decode_tokens)
        # No peer has spare capacity below dp_cap: allow admitting into the next
        # bucket rather than queuing requests for a seat.
        if self._dp_min_running_reqs >= dp_cap:
            next_bucket = _bucket_for_tokens(
                compile_sizes, (dp_cap + 1) * decode_tokens
            )
            if next_bucket is None:
                return None
            return max(dp_cap + 1, next_bucket // decode_tokens)
        head_key = self._waiting_head_key()
        max_hold_steps = int(envs.TPU_DP_SCHED_BUCKET_HOLD_MAX_STEPS)
        if (
            head_key is not None
            and head_key == self._bucket_held_req_id
            and self._bucket_hold_steps >= max_hold_steps
        ):
            return None
        return dp_cap

    def _schedule_paused_new(self) -> SchedulerOutput:
        """Run one step while keeping newly prefills buffered."""
        prev_pause_state = self._pause_state
        if prev_pause_state == PauseState.UNPAUSED:
            self._pause_state = PauseState.PAUSED_NEW
        try:
            return super().schedule(False)
        finally:
            self._pause_state = prev_pause_state

    def _cadence_chunk_cap(self) -> int | None:
        """Compute per-prompt chunk cap to pack backlog starts on a cadence step."""
        if self._pause_state != PauseState.UNPAUSED:
            return None
        sched_cfg = getattr(self, "scheduler_config", None)
        if sched_cfg is None or not getattr(sched_cfg, "enable_chunked_prefill", True):
            return None
        n_waiting = self._num_pending_waiting()
        if n_waiting <= 0:
            return None
        slot_room = max(0, int(self.max_num_active_reqs) - self._num_active_reqs())
        if slot_room <= 0:
            return None
        budget = getattr(self, "max_num_scheduled_tokens", None) or getattr(
            sched_cfg, "max_num_batched_tokens", 0
        )
        if budget <= 0:
            return None
        decode_cost = 1 + max(0, int(getattr(self, "num_spec_tokens", 0)))
        running = getattr(self, "running", ())
        n_running_prefill = sum(
            1 for r in running if getattr(r, "is_prefill_chunk", False)
        )
        n_running_decode = len(running) - n_running_prefill
        avail_budget = max(0, int(budget) - n_running_decode * decode_cost)
        if avail_budget <= 0:
            return None
        max_starts = min(
            _MAX_CADENCE_PREFILL_STARTS,
            max(1, avail_budget // _CADENCE_MIN_CHUNK_TOKENS),
        )
        target_admits = min(n_waiting, slot_room, max_starts)
        total_prefill_reqs = target_admits + n_running_prefill
        if total_prefill_reqs < 2:
            return None
        return max(1, avail_budget // total_prefill_reqs)

    def _schedule_unthrottled(self) -> SchedulerOutput:
        return super().schedule(False)

    def _run_with_bucket_cap(
        self, schedule_fn: Callable[[], SchedulerOutput]
    ) -> SchedulerOutput:
        """Clamp active requests via DP bucket cap and update hold state."""
        cap = self._bucket_admission_cap()
        if cap is None:
            self._clear_bucket_hold()
            return schedule_fn()

        prev_max_active = self.max_num_active_reqs
        effective_cap = min(prev_max_active, cap)
        self.max_num_active_reqs = effective_cap
        try:
            output = schedule_fn()
        finally:
            self.max_num_active_reqs = prev_max_active

        if (
            effective_cap < prev_max_active
            and self._has_pending_waiting()
            and self._num_active_reqs() >= effective_cap
        ):
            head_key = self._waiting_head_key()
            if head_key != self._bucket_held_req_id:
                self._bucket_held_req_id = head_key
                self._bucket_hold_steps = 1
            self._drain_prefill = False
        else:
            self._clear_bucket_hold()
        return output

    def _schedule_cadence_unthrottled(self) -> SchedulerOutput:
        """Run one cadence step with budget split across admissible new prefills."""
        chunk_cap = self._cadence_chunk_cap()
        if chunk_cap is None:
            return super().schedule(False)

        sched_cfg = self.scheduler_config
        prev_threshold = int(getattr(sched_cfg, "long_prefill_token_threshold", 0) or 0)
        effective_threshold = (
            min(prev_threshold, chunk_cap) if prev_threshold > 0 else chunk_cap
        )
        if effective_threshold == prev_threshold:
            return super().schedule(False)
        sched_cfg.long_prefill_token_threshold = effective_threshold
        try:
            return super().schedule(False)
        finally:
            sched_cfg.long_prefill_token_threshold = prev_threshold

    def _schedule_cadence_aligned(self, throttle_prefills: bool) -> SchedulerOutput:
        """Admit new prefills only on synchronized cadence steps without decode-hold."""
        self._drain_prefill = False
        if throttle_prefills:
            return self._schedule_paused_new()
        return self._run_with_bucket_cap(self._schedule_cadence_unthrottled)

    def _local_has_admissible_prefill(self) -> int:
        """Whether this rank has running prefill chunks or admissible waiting work."""
        running = getattr(self, "running", ())
        if any(getattr(r, "is_prefill_chunk", False) for r in running):
            return 1
        if not self._has_pending_waiting():
            return 0
        n_active = self._num_active_reqs()
        if n_active >= int(self.max_num_active_reqs):
            return 0
        cap = self._bucket_admission_cap()
        if cap is not None and n_active >= cap:
            return 0
        return 1

    def _attach_dp_prefill_state(
        self, output: SchedulerOutput, *, held: bool
    ) -> SchedulerOutput:
        """Update wait counter and attach ``dp_prefill_state`` for the runner."""
        local_has_prefill = self._local_has_admissible_prefill()
        if held and local_has_prefill:
            self._prefill_wait_steps += 1
        else:
            self._prefill_wait_steps = 0
        running = getattr(self, "running", ())
        local_has_decode = int(
            any(not getattr(r, "is_prefill_chunk", False) for r in running)
        )
        wait = self._prefill_wait_steps if local_has_prefill else 0
        # pyrefly: ignore[missing-attribute]
        output.dp_prefill_state = (local_has_prefill, wait, local_has_decode)
        return output

    def _schedule_barrier_open(self) -> SchedulerOutput:
        """Run an unheld prefill-enabled step within the DP bucket admission cap."""
        target_fn = (
            self._schedule_cadence_unthrottled
            if envs.TPU_DP_SCHED_CADENCE_PREFILL
            else self._schedule_unthrottled
        )
        output = self._run_with_bucket_cap(target_fn)
        return self._attach_dp_prefill_state(output, held=False)

    def _schedule_barrier_hold(self) -> SchedulerOutput:
        """Defer prefill chunks and new admissions while keeping decodes running."""
        running = self.running
        held = [r for r in running if getattr(r, "is_prefill_chunk", False)]
        if held:
            held_ids = {r.request_id for r in held}
            running[:] = [r for r in running if r.request_id not in held_ids]
            if hasattr(self, "max_num_running_reqs"):
                self.max_num_running_reqs -= len(held)
            self.max_num_active_reqs -= len(held)
        try:
            output = self._schedule_paused_new()
        finally:
            if held:
                if hasattr(self, "max_num_running_reqs"):
                    self.max_num_running_reqs += len(held)
                self.max_num_active_reqs += len(held)
                running.extend(held)

        # Never return a 0-token hold step when prefill work exists:
        # execute_dummy_batch() would report zeros and drop wait state.
        if getattr(output, "total_num_scheduled_tokens", 0) == 0:
            return self._schedule_barrier_open()
        return self._attach_dp_prefill_state(output, held=True)

    def _schedule_prefill_barrier(self) -> SchedulerOutput:
        """Coordinate DP-wide prefill execution and decode-only waits."""
        self._drain_prefill = False
        sync = self._dp_prefill_sync
        max_wait = int(envs.TPU_DP_SCHED_PREFILL_BARRIER_MAX_WAIT_STEPS)
        if sync is None:
            open_step = True
        else:
            all_have_prefill, max_wait_steps, any_decode_dp = sync
            open_step = (
                (not any_decode_dp) or all_have_prefill or (max_wait_steps >= max_wait)
            )
        if open_step:
            return self._schedule_barrier_open()
        return self._schedule_barrier_hold()

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self.prefill_capacity_bound = True
        self._advance_bucket_hold()
        if envs.TPU_DP_SCHED_PREFILL_BARRIER:
            return self._schedule_prefill_barrier()
        if envs.TPU_DP_SCHED_CADENCE_PREFILL:
            return self._schedule_cadence_aligned(throttle_prefills)
        if not throttle_prefills:
            # Open window for draining accumulated prefills.
            self._drain_prefill = True
        if self._drain_prefill and not self._has_pending_waiting():
            # In drain mode until all accumulated prefills are scheduled.
            self._drain_prefill = False
        if not self._drain_prefill:
            return self._schedule_paused_new()
        return self._run_with_bucket_cap(self._schedule_unthrottled)


def _apply_no_pad_spec_decode(scheduler: Any) -> None:
    """Install a neutral constant-K ``dynamic_sd_lookup`` when opted in.

    vLLM pads a 1-token first step to ``1 + K`` with ``K`` dummy ``[-1]`` drafts
    unless ``dynamic_sd_lookup`` is configured. With
    ``TPU_SCHED_NO_PAD_SPEC_DECODE=1`` and static speculative decoding
    (``num_spec_tokens > 0`` and ``dynamic_sd_lookup is None``), installing
    ``[K] * (max_num_seqs + 1)`` disables only that dummy-draft padding while
    preserving an identical static schedule.
    """
    if not envs.TPU_SCHED_NO_PAD_SPEC_DECODE:
        return
    k = int(getattr(scheduler, "num_spec_tokens", 0) or 0)
    if k <= 0 or getattr(scheduler, "dynamic_sd_lookup", None) is not None:
        return
    max_seqs = int(scheduler.scheduler_config.max_num_seqs)
    scheduler.dynamic_sd_lookup = [k] * (max_seqs + 1)
    logger.info(
        "TPU_SCHED_NO_PAD_SPEC_DECODE=1: disabled dummy-draft padding on "
        "1-token first steps (%s, K=%d).",
        type(scheduler).__name__,
        k,
    )


def patch_vllm_no_pad_spec_decode() -> None:
    """Wrap ``Scheduler.__init__`` for opt-in ``TPU_SCHED_NO_PAD_SPEC_DECODE``."""
    from vllm.v1.core.sched.scheduler import Scheduler

    marker = "_tpu_no_pad_spec_decode_patched"
    orig_init = getattr(Scheduler, "__init__", None)
    if orig_init is None or getattr(orig_init, marker, False):
        return

    @wraps(orig_init)
    def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        _apply_no_pad_spec_decode(self)

    setattr(_wrapped_init, marker, True)
    Scheduler.__init__ = _wrapped_init  # type: ignore[method-assign]
    logger.info("Applied TPU patch: opt-in TPU_SCHED_NO_PAD_SPEC_DECODE.")

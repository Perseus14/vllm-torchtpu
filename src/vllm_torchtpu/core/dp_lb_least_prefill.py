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
"""Prefill-aware DP front-end routing for ``DPLBAsyncMPClient``.

When ``TPU_DP_LB_LEAST_PREFILL=1``, selects the DP engine with the lowest
client-tracked pending prefill load first, breaking ties on total active/queued
load, KV pressure, and rotating ``eng_start_index``. A request's pending
prefill load is cleared as soon as its first generated token (or terminal finish/
abort) arrives so decodes do not block new prefills on idle ranks.
"""

from collections import Counter
from functools import wraps
from typing import TYPE_CHECKING

from vllm_torchtpu import envs

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest
    from vllm.v1.engine.core_client import EngineIdentity

_State = tuple[dict[str, tuple["EngineIdentity", int]], Counter["EngineIdentity"]]


def _request_prefill_weight(request: "EngineCoreRequest") -> int:
    """Return prompt length weight (>= 1) for a new request's prefill phase."""
    prompt_token_ids = getattr(request, "prompt_token_ids", None)
    if prompt_token_ids is not None:
        return max(1, len(prompt_token_ids))
    prompt_embeds = getattr(request, "prompt_embeds", None)
    if prompt_embeds is not None:
        return max(1, int(prompt_embeds.shape[0]))
    return 1


def _prefill_state(client: object) -> _State:
    """Lazily initialize per-client pending prefill tracking."""
    state: _State | None = getattr(client, "_tpu_least_pf_state", None)
    if state is None:
        state = ({}, Counter())
        # pyrefly: ignore[missing-attribute]
        client._tpu_least_pf_state = state
    return state


def _clear_prefill(state: _State, req_id: str) -> None:
    """Idempotently clear a request's pending prefill contribution."""
    req_prefill, engine_prefill = state
    entry = req_prefill.pop(req_id, None)
    if entry is None:
        return
    engine, weight = entry
    remaining = engine_prefill[engine] - weight
    if remaining > 0:
        engine_prefill[engine] = remaining
    else:
        engine_prefill.pop(engine, None)


def patch_dp_lb_least_prefill() -> None:
    """Patch ``DPLBAsyncMPClient`` for least-prefill DP routing when enabled."""
    if not envs.TPU_DP_LB_LEAST_PREFILL:
        return

    from vllm.v1.engine.core_client import DPLBAsyncMPClient
    from vllm.v1.pool.late_interaction import get_late_interaction_engine_index

    if getattr(DPLBAsyncMPClient, "_tpu_least_pf_patch", False):
        return

    orig_get_engine = DPLBAsyncMPClient.get_core_engine_for_request
    orig_process_outputs = DPLBAsyncMPClient.process_engine_outputs
    orig_abort = DPLBAsyncMPClient.abort_requests_async

    @wraps(orig_get_engine)
    def _get_core_engine_least_pf(
        self: DPLBAsyncMPClient, request: "EngineCoreRequest"
    ) -> "EngineIdentity":
        if not envs.TPU_DP_LB_LEAST_PREFILL:
            return orig_get_engine(self, request)

        if request.resumable:
            self.streaming_reqs.add(request.request_id)
        else:
            self.streaming_reqs.discard(request.request_id)

        if (engine := self.reqs_in_flight.get(request.request_id)) is not None:
            return engine

        state = _prefill_state(self)
        req_prefill, engine_prefill = state

        if (eng_index := request.data_parallel_rank) is None and (
            eng_index := get_late_interaction_engine_index(
                request.pooling_params, len(self.core_engines)
            )
        ) is None:
            current_counts = self.lb_engines
            num_engines = len(current_counts)
            max_load = int(envs.TPU_DP_LB_LEAST_PREFILL_MAX_LOAD)
            candidates: list[tuple[int, float, float]] = []
            for i in range(num_engines):
                idx = (self.eng_start_index + i) % num_engines
                waiting, running, kv_cache_usage = current_counts[idx]
                engine_id = self.core_engines[idx]
                inflight = self.engine_inflight[engine_id]
                total_load: float = max(self.client_count * inflight, waiting + running)
                if waiting:
                    total_load += waiting * 6.0 * max(0.0, kv_cache_usage - 0.5)
                prefill_load = float(self.client_count * engine_prefill[engine_id])
                candidates.append((idx, prefill_load, total_load))
            has_under_cap = max_load > 0 and any(
                total_load < max_load for _, _, total_load in candidates
            )
            eng_index, _, _ = min(
                candidates,
                key=lambda cand: (
                    1 if (has_under_cap and cand[2] >= max_load) else 0,
                    cand[1],
                    cand[2],
                ),
            )
            current_counts[eng_index][0] += self.client_count
            self.eng_start_index = (self.eng_start_index + 1) % num_engines

        chosen_engine = self.core_engines[eng_index]
        self.reqs_in_flight[request.request_id] = chosen_engine
        self.engine_inflight[chosen_engine] += 1
        if not getattr(request, "abort_immediately", False):
            weight = _request_prefill_weight(request)
            req_prefill[request.request_id] = (chosen_engine, weight)
            engine_prefill[chosen_engine] += weight
        return chosen_engine

    @wraps(orig_process_outputs)
    async def _process_engine_outputs_least_pf(
        self: DPLBAsyncMPClient, outputs: "EngineCoreOutputs"
    ) -> None:
        await orig_process_outputs(self, outputs)
        state = getattr(self, "_tpu_least_pf_state", None)
        if state is None:
            return
        for out in outputs.outputs or ():
            if (
                out.new_token_ids
                or out.pooling_output is not None
                or out.finish_reason is not None
            ):
                _clear_prefill(state, out.request_id)
        for req_id in outputs.finished_requests or ():
            _clear_prefill(state, req_id)

    @wraps(orig_abort)
    async def _abort_requests_least_pf(
        self: DPLBAsyncMPClient, request_ids: list[str]
    ) -> None:
        state = getattr(self, "_tpu_least_pf_state", None)
        if state is not None:
            for req_id in request_ids:
                _clear_prefill(state, req_id)
        await orig_abort(self, request_ids)

    # pyrefly: ignore[bad-assignment]
    DPLBAsyncMPClient.get_core_engine_for_request = _get_core_engine_least_pf
    # pyrefly: ignore[bad-assignment]
    DPLBAsyncMPClient.process_engine_outputs = _process_engine_outputs_least_pf
    # pyrefly: ignore[bad-assignment]
    DPLBAsyncMPClient.abort_requests_async = _abort_requests_least_pf
    # pyrefly: ignore[missing-attribute]
    DPLBAsyncMPClient._tpu_least_pf_patch = True

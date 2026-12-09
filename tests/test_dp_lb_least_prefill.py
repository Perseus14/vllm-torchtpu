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
"""Tests for opt-in least-prefill DP front-end routing (DPLBAsyncMPClient)."""

import asyncio
from collections import Counter
from types import SimpleNamespace

from vllm.config import ModelConfig
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.engine.core_client import DPLBAsyncMPClient

from tests.test_tpu_scheduler import (
    _build_real_dp_scheduler,
    _make_real_request,
    _step_dp4_barrier,
)
from vllm_torchtpu import envs, patch_registry
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core.dp_lb_least_prefill import patch_dp_lb_least_prefill


def _install_clean_patch(monkeypatch) -> None:
    """Install the DPLBAsyncMPClient patch with automatic teardown restore."""
    monkeypatch.setattr(
        DPLBAsyncMPClient,
        "get_core_engine_for_request",
        DPLBAsyncMPClient.get_core_engine_for_request,
    )
    monkeypatch.setattr(
        DPLBAsyncMPClient,
        "process_engine_outputs",
        DPLBAsyncMPClient.process_engine_outputs,
    )
    monkeypatch.setattr(
        DPLBAsyncMPClient,
        "abort_requests_async",
        DPLBAsyncMPClient.abort_requests_async,
    )
    monkeypatch.setattr(
        DPLBAsyncMPClient,
        "_tpu_least_pf_patch",
        getattr(DPLBAsyncMPClient, "_tpu_least_pf_patch", False),
        raising=False,
    )
    if hasattr(DPLBAsyncMPClient, "_tpu_least_pf_patch"):
        delattr(DPLBAsyncMPClient, "_tpu_least_pf_patch")
    patch_dp_lb_least_prefill()


def _make_lb_client(dp_size: int = 4, *, client_count: int = 1) -> DPLBAsyncMPClient:
    client = DPLBAsyncMPClient.__new__(DPLBAsyncMPClient)
    engines = [f"eng{i}".encode() for i in range(dp_size)]
    client.core_engines = engines
    client.lb_engines = [[0, 0, 0.0] for _ in range(dp_size)]
    client.reqs_in_flight = {}
    client.streaming_reqs = set()
    client.engine_inflight = Counter()
    client.client_count = client_count
    client.eng_start_index = 0
    client.resources = SimpleNamespace(engine_dead=False)
    return client


def _req(
    req_id: str,
    prompt_len: int = 8192,
    *,
    dp_rank: int | None = None,
    resumable: bool = False,
    abort_immediately: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=req_id,
        prompt_token_ids=list(range(prompt_len)),
        prompt_embeds=None,
        pooling_params=None,
        data_parallel_rank=dp_rank,
        resumable=resumable,
        abort_immediately=abort_immediately,
    )


def test_least_pf_default_off_and_compile_ignored(monkeypatch):
    """Flag defaults off, ignores compile hash, and leaves client unpatched."""
    assert envs.TPU_DP_LB_LEAST_PREFILL is False
    assert "TPU_DP_LB_LEAST_PREFILL" in tpu_compiler._TPU_COMPILE_ENV_IGNORED

    orig = DPLBAsyncMPClient.get_core_engine_for_request
    patch_dp_lb_least_prefill()
    assert DPLBAsyncMPClient.get_core_engine_for_request is orig


def test_patch_registry_installs_least_pf_at_platform_activation(monkeypatch):
    """Registered _ACTIVE patch installs cleanly and idempotently when enabled."""
    monkeypatch.setattr(envs, "TPU_DP_LB_LEAST_PREFILL", True)
    monkeypatch.setattr(patch_registry, "_applied", set())
    monkeypatch.setattr(patch_registry, "_applying", set())
    monkeypatch.setattr(patch_registry, "_active_stages", set())
    _install_clean_patch(monkeypatch)
    patched = DPLBAsyncMPClient.get_core_engine_for_request
    assert getattr(DPLBAsyncMPClient, "_tpu_least_pf_patch", False) is True
    # Calling again is idempotent.
    patch_dp_lb_least_prefill()
    assert DPLBAsyncMPClient.get_core_engine_for_request is patched


def test_least_pf_prefers_zero_prefill_over_fewer_total_requests(monkeypatch):
    """Prefill-in-flight beats smaller total load (avoids upstream decode collapse)."""
    monkeypatch.setattr(envs, "TPU_DP_LB_LEAST_PREFILL", True)
    _install_clean_patch(monkeypatch)
    client = _make_lb_client(dp_size=2)

    # First prompt goes to eng0 (0, 0).
    assert client.get_core_engine_for_request(_req("pf0", 8192)) == b"eng0"
    # Even if eng1 has 8 active decodes (prefill=0) and eng0 has only 1 active
    # request (which is still prefilling), eng1 must receive the next prompt!
    client.lb_engines = [[0, 1, 0.1], [0, 8, 0.2]]
    client.engine_inflight[b"eng0"] = 1
    client.engine_inflight[b"eng1"] = 8

    assert client.get_core_engine_for_request(_req("pf1", 8192)) == b"eng1"

    # When both engines have equal prefill weight, tie-breaks on total + kv_penalty.
    client.lb_engines = [[1, 1, 0.9], [1, 8, 0.2]]
    client.engine_inflight[b"eng0"] = 2
    client.engine_inflight[b"eng1"] = 9
    # eng0 total: 2 + 1*6*(0.9-0.5) = 4.4 < eng1 total: 9.0 -> picks eng0.
    assert client.get_core_engine_for_request(_req("pf2", 8192)) == b"eng0"

    # Toggle off dynamically restores upstream waiting+running routing.
    monkeypatch.setattr(envs, "TPU_DP_LB_LEAST_PREFILL", False)
    client.lb_engines = [[0, 1, 0.1], [0, 8, 0.2]]
    client.engine_inflight[b"eng0"] = 1
    client.engine_inflight[b"eng1"] = 8
    assert client.get_core_engine_for_request(_req("orig", 8192)) == b"eng0"


def test_least_pf_prompt_length_and_rotating_tie_break(monkeypatch):
    """Prefers shorter pending prefill tokens and rotates ties round-robin."""
    monkeypatch.setattr(envs, "TPU_DP_LB_LEAST_PREFILL", True)
    _install_clean_patch(monkeypatch)
    client = _make_lb_client(dp_size=4)

    routed = [
        client.get_core_engine_for_request(_req(f"r{i}", tok)).decode()
        for i, tok in enumerate((8192, 128, 8192, 8192))
    ]
    assert routed == ["eng0", "eng1", "eng2", "eng3"]

    # eng1 only holds 128 pending prefill tokens vs 8192 on peers -> gets next.
    assert client.get_core_engine_for_request(_req("r4", 256)) == b"eng1"


def test_least_pf_cleanup_on_first_token_error_and_abort(monkeypatch):
    """Clears prefill weight on first token, finish, error, and abort cleanly."""
    monkeypatch.setattr(envs, "TPU_DP_LB_LEAST_PREFILL", True)
    _install_clean_patch(monkeypatch)
    client = _make_lb_client(dp_size=2)

    aborted: list[tuple[list[str], bytes]] = []

    async def _no_send(req_ids, engine):
        aborted.append((list(req_ids), engine))

    monkeypatch.setattr(client, "_abort_requests", _no_send)

    async def _run() -> None:
        assert client.get_core_engine_for_request(_req("p0", 4096)) == b"eng0"
        assert client.get_core_engine_for_request(_req("p1", 4096)) == b"eng1"
        assert client.get_core_engine_for_request(_req("p2", 4096)) == b"eng0"

        _, engine_pf = client._tpu_least_pf_state
        assert engine_pf[b"eng0"] == 8192
        assert engine_pf[b"eng1"] == 4096

        # Intermediate empty-token output does NOT clear prefill weight.
        await client.process_engine_outputs(
            EngineCoreOutputs(
                outputs=[EngineCoreOutput(request_id="p0", new_token_ids=[])]
            )
        )
        assert engine_pf[b"eng0"] == 8192

        # First generated token clears p0 immediately (repeat tokens/finish safe).
        await client.process_engine_outputs(
            EngineCoreOutputs(
                outputs=[EngineCoreOutput(request_id="p0", new_token_ids=[11])],
            )
        )
        assert engine_pf[b"eng0"] == 4096
        await client.process_engine_outputs(
            EngineCoreOutputs(
                outputs=[EngineCoreOutput(request_id="p0", new_token_ids=[12])],
                finished_requests={"p0"},
            )
        )
        assert engine_pf[b"eng0"] == 4096

        # FinishReason.ERROR without tokens clears p1.
        await client.process_engine_outputs(
            EngineCoreOutputs(
                outputs=[
                    EngineCoreOutput(
                        request_id="p1",
                        new_token_ids=[],
                        finish_reason=FinishReason.ERROR,
                    )
                ]
            )
        )
        assert b"eng1" not in engine_pf

        # abort_requests_async clears p2 immediately before downstream confirm.
        await client.abort_requests_async(["p2"])
        assert b"eng0" not in engine_pf
        assert client._tpu_least_pf_state[0] == {}

        # Pinned rank tracks weight; abort_immediately & streaming reuse do not.
        assert (
            client.get_core_engine_for_request(_req("pinned", 1024, dp_rank=1))
            == b"eng1"
        )
        assert (
            client.get_core_engine_for_request(_req("pinned", 1024, resumable=True))
            == b"eng1"
        )
        client.get_core_engine_for_request(_req("imm", 1024, abort_immediately=True))
        assert engine_pf[b"eng1"] == 1024

    asyncio.run(_run())


def test_least_pf_with_dp4_barrier_keeps_ranks_balanced_under_stats_lag(
    monkeypatch,
):
    """Closed-loop DP4 simulation with real TpuDpScheduler keeps prefills balanced."""
    monkeypatch.setattr(envs, "TPU_DP_SCHED_PREFILL_BARRIER", True)
    monkeypatch.setattr(envs, "TPU_DP_SCHED_PREFILL_BARRIER_MAX_WAIT_STEPS", 64)
    monkeypatch.setattr(envs, "TPU_DP_LB_LEAST_PREFILL", True)
    _install_clean_patch(monkeypatch)

    model_config = ModelConfig(
        model="facebook/opt-125m", dtype="float16", seed=42, max_model_len=2048
    )

    def _run_sim(*, least_pf: bool) -> tuple[int, Counter[bytes], int]:
        monkeypatch.setattr(envs, "TPU_DP_LB_LEAST_PREFILL", least_pf)
        ranks = [_build_real_dp_scheduler(model_config) for _ in range(4)]
        client = _make_lb_client(dp_size=4)
        # Seed uneven decode loads (ranks 0..3 decoding 4, 2, 1, 1 reqs) so
        # naive upstream LB keeps hammering ranks 2..3 while ignoring prefill state.
        decode_counts = [4, 2, 1, 1]
        for dp_idx, ((sched, hasher), n_dec) in enumerate(zip(ranks, decode_counts)):
            for j in range(n_dec):
                rid = f"dec_{dp_idx}_{j}"
                sched.add_request(
                    _make_real_request(rid, 64, hasher, max_tokens=64, seed=j)
                )
        while any(
            any(r.is_prefill_chunk for r in s.running) or s.waiting for s, _ in ranks
        ):
            _step_dp4_barrier(ranks)

        # Client only receives coordinator stats every 3 steps (lagged snapshot).
        client.lb_engines = [[0, n, 0.1] for n in decode_counts]
        for dp_idx, n in enumerate(decode_counts):
            client.engine_inflight[client.core_engines[dp_idx]] = n

        async def _step_outputs(finished_ids: dict[int, list[str]]):
            for dp_idx, rids in finished_ids.items():
                await client.process_engine_outputs(
                    EngineCoreOutputs(
                        outputs=[
                            EngineCoreOutput(request_id=rid, new_token_ids=[42])
                            for rid in rids
                        ]
                    )
                )

        route_counts: Counter[bytes] = Counter()
        # Arrive 4 prompts -> then 4 more after step 2 -> observe max per-rank queue.
        max_queue_imbalance = 0
        for step in range(18):
            if step in (0, 2):
                for b in range(4):
                    rid = f"pf_{step}_{b}"
                    eng = client.get_core_engine_for_request(_req(rid, 1024))
                    route_counts[eng] += 1
                    dp_idx = int(eng.decode().removeprefix("eng"))
                    ranks[dp_idx][0].add_request(
                        _make_real_request(
                            rid,
                            1600,
                            ranks[dp_idx][1],
                            max_tokens=16,
                            seed=step * 10 + b,
                        )
                    )
            pf_loads = [
                len(s.waiting) + sum(1 for r in s.running if r.is_prefill_chunk)
                for s, _ in ranks
            ]
            max_queue_imbalance = max(
                max_queue_imbalance, max(pf_loads) - min(pf_loads)
            )
            step_res = _step_dp4_barrier(ranks)
            first_decode: dict[int, list[str]] = {}
            for dp_idx, (_, out, _) in enumerate(step_res):
                s = ranks[dp_idx][0]
                first_decode[dp_idx] = [
                    rid
                    for rid in out.num_scheduled_tokens
                    if rid not in s.requests or not s.requests[rid].is_prefill_chunk
                ]
            asyncio.run(_step_outputs(first_decode))
            if step % 3 == 2:
                client.lb_engines = [
                    [len(s.waiting), len(s.running), 0.1] for s, _ in ranks
                ]

        state = getattr(client, "_tpu_least_pf_state", None)
        leaked = len(state[0]) if state is not None else 0
        return max_queue_imbalance, route_counts, leaked

    imb_on, routes_on, leaked = _run_sim(least_pf=True)
    # Every rank gets exactly 2 prompts (zero imbalance) and 0 leaked prefill refs.
    assert imb_on == 0
    assert dict(routes_on) == {b"eng0": 2, b"eng1": 2, b"eng2": 2, b"eng3": 2}
    assert leaked == 0

    imb_off, _, _ = _run_sim(least_pf=False)
    assert imb_off > imb_on


def test_least_pf_max_load_guards_bucket_spill_without_distorting_under_cap(
    monkeypatch,
):
    """TPU_DP_LB_LEAST_PREFILL_MAX_LOAD avoids >=cap engines only when one is <cap."""
    assert envs.TPU_DP_LB_LEAST_PREFILL_MAX_LOAD == 0
    assert "TPU_DP_LB_LEAST_PREFILL_MAX_LOAD" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    monkeypatch.setenv("TPU_DP_LB_LEAST_PREFILL_MAX_LOAD", "-5")
    assert envs.TPU_DP_LB_LEAST_PREFILL_MAX_LOAD == 0

    monkeypatch.setattr(envs, "TPU_DP_LB_LEAST_PREFILL", True)
    _install_clean_patch(monkeypatch)
    client = _make_lb_client(dp_size=4)

    # Seed 8192 pending prefill tokens on eng1..3, 0 on eng0.
    client._tpu_least_pf_state = (
        {
            "s1": (b"eng1", 8192),
            "s2": (b"eng2", 8192),
            "s3": (b"eng3", 8192),
        },
        Counter({b"eng1": 8192, b"eng2": 8192, b"eng3": 8192}),
    )

    # Case 1 (c=64 skew): eng0 is at 16 (>=cap=16) with prefill=0, eng2 is at 13
    # (<cap=16) with prefill=8192 -> cap=16 avoids pushing eng0 into bkt=256!
    monkeypatch.setattr(envs, "TPU_DP_LB_LEAST_PREFILL_MAX_LOAD", 16)
    client.lb_engines = [[0, 16, 0.1], [0, 19, 0.1], [0, 13, 0.1], [0, 16, 0.1]]
    for idx, n in enumerate((16, 19, 13, 16)):
        client.engine_inflight[client.core_engines[idx]] = n
    assert client.get_core_engine_for_request(_req("r_cap", 8192)) == b"eng2"

    # Case 2 (c=16..48): all engines < cap=16 -> pure least_pf stays untouched
    # (picks eng0 at total=12, prefill=0 over eng2 at total=4, prefill=8192).
    client.lb_engines = [[0, 12, 0.1], [0, 8, 0.1], [0, 4, 0.1], [0, 8, 0.1]]
    for idx, n in enumerate((12, 8, 4, 8)):
        client.engine_inflight[client.core_engines[idx]] = n
    assert client.get_core_engine_for_request(_req("r_under", 8192)) == b"eng0"

    # Case 3: once r_under finishes prefill and all engines >= cap=16
    # (has_under_cap=False), pure least_pf resumes (eng0 at 18, prefill=0 beats
    # eng2 at 16, prefill=16384 and eng3 at 17, prefill=8192).
    asyncio.run(
        client.process_engine_outputs(
            EngineCoreOutputs(
                outputs=[EngineCoreOutput(request_id="r_under", new_token_ids=[1])]
            )
        )
    )
    client.lb_engines = [[0, 18, 0.1], [0, 19, 0.1], [0, 16, 0.1], [0, 17, 0.1]]
    for idx, n in enumerate((18, 19, 16, 17)):
        client.engine_inflight[client.core_engines[idx]] = n
    assert client.get_core_engine_for_request(_req("r_all_over", 8192)) == b"eng0"

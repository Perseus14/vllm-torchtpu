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
"""The decode report on the DP metadata all-reduce of _dp_coordinated_step.

SrptPrefillScheduler applies its attention work cap only while some DP rank
decodes, and learns about the other ranks from this report. The ranks are
simulated here: all_reduce is the element-wise MAX of what each rank sends.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.distributed import parallel_state

from vllm_torchtpu import envs
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

DP_SIZE = 4


def _runner() -> TPUModelRunner:
    runner = object.__new__(TPUModelRunner)
    runner._dp_lockstep_enabled = lambda: True
    runner.num_tokens_paddings = [16, 32, 64]
    return runner


def _step(monkeypatch, runner, rank, decodes, all_reduce):
    group = SimpleNamespace(rank_in_group=rank, world_size=DP_SIZE, cpu_group=None)
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: group)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    return runner._dp_coordinated_step(16, 1, local_any_decode=decodes)


def _other_decode_per_rank(monkeypatch, decoding: set[int]) -> list[bool]:
    runners = [_runner() for _ in range(DP_SIZE)]
    sent: list[torch.Tensor] = []
    for rank, runner in enumerate(runners):
        _step(
            monkeypatch,
            runner,
            rank,
            rank in decoding,
            lambda t, op=None, group=None: sent.append(t.clone()),
        )
    reduced = torch.stack(sent).amax(dim=0)
    for rank, runner in enumerate(runners):
        _step(
            monkeypatch,
            runner,
            rank,
            rank in decoding,
            lambda t, op=None, group=None: t.copy_(reduced),
        )
    return [runner._dp_step_other_decode for runner in runners]


@pytest.mark.parametrize(
    ("decoding", "expected"),
    [
        (set(), [False, False, False, False]),
        # The only decoding rank is not told that another one decodes.
        ({2}, [True, True, False, True]),
        ({0, 3}, [True, True, True, True]),
    ],
)
def test_each_rank_learns_whether_another_rank_decodes(monkeypatch, decoding, expected):
    assert _other_decode_per_rank(monkeypatch, decoding) == expected


def test_no_decode_report_without_dp_lockstep():
    runner = _runner()
    runner._dp_lockstep_enabled = lambda: False
    runner._dp_step_other_decode = True
    runner._dp_step_running_reqs_bounds = (3, 4)
    assert runner._dp_coordinated_step(
        16, 1, local_any_decode=True, local_running_reqs=4
    ) == (None, 1)
    assert runner._dp_step_other_decode is False
    assert runner._dp_step_running_reqs_bounds is None


def _step_running(monkeypatch, runner, rank, running_reqs, all_reduce):
    group = SimpleNamespace(rank_in_group=rank, world_size=DP_SIZE, cpu_group=None)
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: group)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    return runner._dp_coordinated_step(16, 1, local_running_reqs=running_reqs)


@pytest.mark.parametrize(
    ("running_reqs", "expected_bounds"),
    [
        ([8, 8, 8, 8], (8, 8)),
        ([8, 8, 8, 7], (7, 8)),
        ([4, 0, 0, 0], (0, 4)),
        ([0, 0, 0, 0], (0, 0)),
    ],
)
def test_each_rank_learns_dp_running_req_bounds(
    monkeypatch, running_reqs, expected_bounds
):
    runners = [_runner() for _ in range(DP_SIZE)]
    sent: list[torch.Tensor] = []
    for rank, (runner, count) in enumerate(zip(runners, running_reqs)):
        _step_running(
            monkeypatch,
            runner,
            rank,
            count,
            lambda t, op=None, group=None: sent.append(t.clone()),
        )
    reduced = torch.stack(sent).amax(dim=0)
    for rank, (runner, count) in enumerate(zip(runners, running_reqs)):
        _step_running(
            monkeypatch,
            runner,
            rank,
            count,
            lambda t, op=None, group=None: t.copy_(reduced),
        )
    assert [r._dp_step_running_reqs_bounds for r in runners] == [
        expected_bounds
    ] * DP_SIZE


@pytest.mark.parametrize(
    ("cap", "computed", "expected"),
    [
        # Off with the cap, which is the only reader.
        ("0", [8, 20], False),
        ("25000000", [8, 19], False),
        ("25000000", [8, 20], True),
    ],
)
def test_any_decode_means_a_request_past_its_prompt(
    monkeypatch, cap, computed, expected
):
    monkeypatch.setenv("VLLM_TPU_SRPT_ATTN_WORK_CAP", cap)
    runner = object.__new__(TPUModelRunner)
    runner.input_batch = SimpleNamespace(
        req_id_to_index={"a": 0, "b": 1},
        num_computed_tokens_cpu=np.array(computed),
        num_prompt_tokens=np.array([16, 20]),
    )
    scheduler_output = SimpleNamespace(num_scheduled_tokens={"a": 8, "b": 1})
    assert runner._any_decode(scheduler_output) is expected


def _step_prefill_sync(monkeypatch, runner, rank, state, all_reduce):
    group = SimpleNamespace(rank_in_group=rank, world_size=DP_SIZE, cpu_group=None)
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: group)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    if state is None:
        # Simulate execute_dummy_batch() calling _dp_coordinated_step(0, 0).
        return runner._dp_coordinated_step(0, 0)
    has_pf, wait, has_dec = state
    return runner._dp_coordinated_step(
        16,
        1,
        local_has_prefill=has_pf,
        local_prefill_wait_steps=wait,
        local_has_decode=has_dec,
    )


def test_prefill_sync_disabled_by_default(monkeypatch):
    monkeypatch.setattr(envs, "TPU_DP_SCHED_PREFILL_BARRIER", False)
    runner = _runner()
    runner._dp_step_prefill_sync = (True, 4, True)
    sent: list[torch.Tensor] = []
    _step_prefill_sync(
        monkeypatch,
        runner,
        0,
        (1, 5, 1),
        lambda t, op=None, group=None: sent.append(t.clone()),
    )
    assert sent[0].dtype == torch.int64
    assert runner._dp_step_prefill_sync is None

    runner._dp_lockstep_enabled = lambda: False
    runner._dp_step_prefill_sync = (True, 4, True)
    runner._dp_coordinated_step(
        16, 1, local_has_prefill=1, local_prefill_wait_steps=4, local_has_decode=1
    )
    assert runner._dp_step_prefill_sync is None


@pytest.mark.parametrize(
    ("per_rank_states", "expected_sync"),
    [
        # All 4 ranks have prefill, none decoding -> all_have_prefill=True.
        ([(1, 0, 0), (1, 2, 0), (1, 1, 0), (1, 0, 0)], (True, 2, False)),
        # Rank 3 runs execute_dummy_batch(0, 0) -> all_have_prefill=False.
        ([(1, 1, 1), (1, 3, 0), (1, 0, 0), None], (False, 3, True)),
        # All dummy batches -> (False, 0, False).
        ([None, None, None, None], (False, 0, False)),
    ],
)
def test_each_rank_learns_dp_prefill_sync(monkeypatch, per_rank_states, expected_sync):
    # Ensure local_has_decode reports independently of VLLM_TPU_SRPT_ATTN_WORK_CAP.
    monkeypatch.setenv("VLLM_TPU_SRPT_ATTN_WORK_CAP", "0")
    monkeypatch.setattr(envs, "TPU_DP_SCHED_PREFILL_BARRIER", True)
    runners = [_runner() for _ in range(DP_SIZE)]
    sent: list[torch.Tensor] = []
    for rank, (runner, state) in enumerate(zip(runners, per_rank_states)):
        _step_prefill_sync(
            monkeypatch,
            runner,
            rank,
            state,
            lambda t, op=None, group=None: sent.append(t.clone()),
        )
    assert all(t.dtype == torch.int64 for t in sent)
    reduced = torch.stack(sent).amax(dim=0)
    for rank, (runner, state) in enumerate(zip(runners, per_rank_states)):
        _step_prefill_sync(
            monkeypatch,
            runner,
            rank,
            state,
            lambda t, op=None, group=None: t.copy_(reduced),
        )
    assert [r._dp_step_prefill_sync for r in runners] == [expected_sync] * DP_SIZE

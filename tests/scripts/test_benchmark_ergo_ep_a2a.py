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
"""CPU unit and dry-run tests for ``scripts/benchmark_ergo_ep_a2a.py`` replay mode."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import benchmark_ergo_ep_a2a as bench


def _physical_slot_map(
    ep_size: int, num_experts: int, order: tuple[int, ...]
) -> np.ndarray:
    e_local = num_experts // ep_size
    ep_to_mesh = [0] * ep_size
    for mesh_idx, ep_r in enumerate(order):
        ep_to_mesh[ep_r] = mesh_idx
    return np.asarray(
        [
            ep_to_mesh[g // e_local] * e_local + (g % e_local)
            for g in range(num_experts)
        ],
        dtype=np.int32,
    )


def test_load_replay_counts_recovers_true_pullback_over_inv_bug(tmp_path: Path):
    """Pullback ``all_counts[:, :, expert_to_slot]`` undoes 3-cycle scramble."""
    ep, num_experts = 8, 16
    order = (0, 1, 6, 7, 2, 3, 4, 5)
    phys_map = _physical_slot_map(ep, num_experts, order)
    inv_map = np.argsort(phys_map)
    assert not np.array_equal(phys_map, inv_map)

    rng = np.random.default_rng(19)
    true_by_expert = rng.integers(0, 12, size=(2, ep, num_experts), dtype=np.int32)
    true_by_expert[1, :, 5] = 64  # Hot expert on 3-cycle rank 2 (slot != expert)

    all_counts = np.zeros_like(true_by_expert)
    for g in range(num_experts):
        all_counts[:, :, phys_map[g]] = true_by_expert[:, :, g]
    buggy_logged = all_counts[:, :, inv_map]
    assert not np.array_equal(buggy_logged, true_by_expert)

    npz_path = tmp_path / "counts_bug.npz"
    np.savez(
        npz_path,
        all_counts=all_counts,
        all_counts_by_expert=buggy_logged,
        expert_to_slot=phys_map,
        ep_rank_order=np.asarray(order, dtype=np.int32),
    )

    loaded, loaded_order = bench._load_replay_counts(str(npz_path))
    assert loaded_order == order
    np.testing.assert_array_equal(loaded, true_by_expert)

    slot_table, num_slots = bench._resolve_layer_slot_table(
        None,
        layer_idx=1,
        ep_size=ep,
        num_experts=num_experts,
        mesh_rank_order=order,
    )
    assert num_slots == num_experts
    rebuilt = bench._build_all_counts_from_expert_counts(
        loaded[1], slot_table, num_slots
    )
    np.testing.assert_array_equal(rebuilt, all_counts[1])


def test_replay_v1_and_v2_slot_table_projection():
    """Tests v1 LPT and v2 2-copy replica projection with non-identity rank order."""
    ep, num_experts = 4, 16
    order = (2, 0, 3, 1)
    rng = np.random.default_rng(7)
    counts = np.zeros((ep, num_experts), dtype=np.int32)
    counts[:, 0] = 32  # Replicated hot expert
    counts[:, 1:] = rng.integers(1, 5, size=(ep, num_experts - 1), dtype=np.int32)

    p0 = rng.permutation(num_experts).tolist()
    v1_payload = {
        "ep_size": ep,
        "num_experts": num_experts,
        "ep_rank_order_applied": False,
        "expert_to_slot": [p0],
    }
    t_v1, s_v1 = bench._resolve_layer_slot_table(
        v1_payload,
        layer_idx=0,
        ep_size=ep,
        num_experts=num_experts,
        mesh_rank_order=order,
    )
    assert s_v1 == num_experts
    ac_v1 = bench._build_all_counts_from_expert_counts(counts, t_v1, s_v1)
    np.testing.assert_array_equal(ac_v1.sum(axis=1), counts.sum(axis=1))

    # Schema v2: replicate expert 0 to both logical rank 0 (slot 0) and rank 1 (slot 9).
    s2e = [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        0,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        1,
        2,
        3,
    ]
    c0 = [s2e.index(g) for g in range(num_experts)]
    c1 = [len(s2e) - 1 - s2e[::-1].index(g) for g in range(num_experts)]
    v2_payload = {
        "schema_version": 2,
        "ep_size": ep,
        "num_experts": num_experts,
        "ep_rank_order_applied": False,
        "expert_to_slot": [[c0, c1]],
        "slot_to_expert": [s2e],
    }
    t_v2, s_v2 = bench._resolve_layer_slot_table(
        v2_payload,
        layer_idx=0,
        ep_size=ep,
        num_experts=num_experts,
        mesh_rank_order=order,
    )
    assert s_v2 == 20 and len(t_v2) == 2
    ac_v2 = bench._build_all_counts_from_expert_counts(counts, t_v2, s_v2)
    np.testing.assert_array_equal(ac_v2.sum(axis=1), counts.sum(axis=1))
    # Both physical copies of expert 0 receive 50% (64 each out of 4 * 32 = 128).
    assert ac_v2[:, t_v2[0][0]].sum() == 64
    assert ac_v2[:, t_v2[1][0]].sum() == 64


@pytest.mark.parametrize("mode", ["base", "v1", "v2"])
def test_benchmark_replay_dry_run_cpu_roundtrip(tmp_path: Path, mode: str):
    """Runs ``benchmark_ergo_ep_a2a.py --dry-run-cpu --replay-counts-npz``."""
    ep, num_experts = 4, 16
    order = (2, 0, 3, 1)
    phys_map = _physical_slot_map(ep, num_experts, order)
    rng = np.random.default_rng(101)
    true_counts = rng.integers(1, 6, size=(2, ep, num_experts), dtype=np.int32)
    # Give layer 1 unequal total routes on rank 3 to test partial prefix round-trip.
    true_counts[1, 3, :] = 1
    all_counts = np.zeros_like(true_counts)
    for g in range(num_experts):
        all_counts[:, :, phys_map[g]] = true_counts[:, :, g]

    npz_path = tmp_path / "step_000.npz"
    np.savez(
        npz_path,
        all_counts=all_counts,
        all_counts_by_expert=all_counts[:, :, np.argsort(phys_map)],
        expert_to_slot=phys_map,
        ep_rank_order=np.asarray(order, dtype=np.int32),
    )

    extra_args: list[str] = []
    if mode == "v1":
        p_path = tmp_path / "v1.json"
        p_path.write_text(
            json.dumps(
                {
                    "ep_size": ep,
                    "num_experts": num_experts,
                    "ep_rank_order_applied": False,
                    "expert_to_slot": [
                        rng.permutation(num_experts).tolist(),
                        rng.permutation(num_experts).tolist(),
                    ],
                }
            ),
            encoding="utf-8",
        )
        extra_args = ["--placement-json", str(p_path)]
    elif mode == "v2":
        p_path = tmp_path / "v2.json"
        s2e = [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            0,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            1,
            2,
            3,
        ]
        c0 = [s2e.index(g) for g in range(num_experts)]
        c1 = [len(s2e) - 1 - s2e[::-1].index(g) for g in range(num_experts)]
        p_path.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "ep_size": ep,
                    "num_experts": num_experts,
                    "ep_rank_order_applied": False,
                    "expert_to_slot": [[c0, c1], [c0, c1]],
                    "slot_to_expert": [s2e, s2e],
                }
            ),
            encoding="utf-8",
        )
        extra_args = ["--placement-json", str(p_path)]

    out_dir = tmp_path / f"out_{mode}"
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(repo_root), str(repo_root / "src")]),
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "benchmark_ergo_ep_a2a.py"),
            "--dry-run-cpu",
            "--cpu-devices",
            str(ep),
            "--hidden-size",
            "32",
            "--replay-counts-npz",
            str(npz_path),
            "--layers",
            "0,1",
            "--steps",
            "2",
            "--warmup",
            "1",
            "--out-dir",
            str(out_dir),
            *extra_args,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    res = json.loads((out_dir / "ep_a2a_results.json").read_text(encoding="utf-8"))
    assert len(res["results"]) == 2
    for layer_idx, r in zip((0, 1), res["results"], strict=True):
        assert r["roundtrip_exact"] is True
        assert r["moe_layer_idx"] == layer_idx
        assert r["send_rows_per_core"] == true_counts[layer_idx].sum(axis=1).tolist()
        if mode == "v2":
            assert r["num_slots"] == 20 and r["num_copies"] == 2
        else:
            assert r["num_slots"] == 16 and r["num_copies"] == 1


def test_interleave_dp_counts_conservation_and_xdp_reduction():
    """Tests DP peer grouping, cyclic count averaging, and ``xdp_slot_max``."""
    ep, dp_size, tp_size, num_experts = 32, 4, 8, 256
    base_perm = [0, 1, 6, 7, 2, 3, 4, 5]
    order = tuple(d * tp_size + p for d in range(dp_size) for p in base_perm)
    dp_groups = bench._dp_peer_groups(ep, dp_size, order)
    assert len(dp_groups) == tp_size
    assert dp_groups[0] == (0, 8, 16, 24)
    assert dp_groups[2] == (4, 12, 20, 28)

    rng = np.random.default_rng(7)
    counts = np.zeros((ep, num_experts), dtype=np.int32)
    # Expert 105 lives on DP host 1 (ep_rank 13), so DP0 bursting to E105 is remote.
    for core in range(ep):
        if order[core] // tp_size == 0:
            counts[core, 105] = 1024
        else:
            probs = np.ones(num_experts) / num_experts
            counts[core] = rng.multinomial(1024, probs).astype(np.int32)

    st, ns = bench._resolve_layer_slot_table(
        None,
        layer_idx=0,
        ep_size=ep,
        num_experts=num_experts,
        mesh_rank_order=order,
    )
    ac_before = bench._build_all_counts_from_expert_counts(counts, st, ns)
    xdp_before = bench._xdp_slot_max(ac_before, dp_size=dp_size, mesh_rank_order=order)
    interleaved = bench._interleave_dp_counts(counts, dp_groups)
    np.testing.assert_array_equal(interleaved.sum(axis=1), counts.sum(axis=1))
    for peers in dp_groups:
        np.testing.assert_array_equal(
            interleaved[list(peers), :].sum(axis=0),
            counts[list(peers), :].sum(axis=0),
        )
        per_e = counts[list(peers), :].sum(axis=0)
        lo = (per_e // dp_size)[None, :]
        assert np.all(interleaved[list(peers), :] >= lo)
        assert np.all(interleaved[list(peers), :] <= lo + 1)

    ac_after = bench._build_all_counts_from_expert_counts(interleaved, st, ns)
    xdp_after = bench._xdp_slot_max(ac_after, dp_size=dp_size, mesh_rank_order=order)
    assert xdp_before == 8192
    assert xdp_after < 2100


@pytest.mark.parametrize("mode", ["base", "v2"])
def test_benchmark_replay_interleave_dp_dry_run_cpu(tmp_path: Path, mode: str):
    """Runs ``--replay-counts-npz --interleave-dp`` end to end on CPU."""
    ep, num_experts, topk = 4, 16, 4
    order = (2, 0, 3, 1)
    phys_map = _physical_slot_map(ep, num_experts, order)
    true_counts = np.zeros((1, ep, num_experts), dtype=np.int32)
    # Give each rank 16 routes (4 tokens at topk=4, 1 per DP peer).
    true_counts[0, order.index(0), 0] = 16
    true_counts[0, order.index(1), 5] = 16
    true_counts[0, order.index(2), 9] = 16
    true_counts[0, order.index(3), 13] = 16
    all_counts = np.zeros_like(true_counts)
    for g in range(num_experts):
        all_counts[:, :, phys_map[g]] = true_counts[:, :, g]

    npz_path = tmp_path / "step_idp.npz"
    np.savez(
        npz_path,
        all_counts=all_counts,
        expert_to_slot=phys_map,
        ep_rank_order=np.asarray(order, dtype=np.int32),
    )

    extra_args: list[str] = []
    if mode == "v2":
        p_path = tmp_path / "v2.json"
        s2e = [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 9, 10, 11, 12, 13, 14, 15, 1, 2, 3]
        c0 = [s2e.index(g) for g in range(num_experts)]
        c1 = [len(s2e) - 1 - s2e[::-1].index(g) for g in range(num_experts)]
        p_path.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "ep_size": ep,
                    "num_experts": num_experts,
                    "ep_rank_order_applied": False,
                    "expert_to_slot": [[c0, c1]],
                    "slot_to_expert": [s2e],
                }
            ),
            encoding="utf-8",
        )
        extra_args = ["--placement-json", str(p_path)]

    out_dir = tmp_path / f"out_idp_{mode}"
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(repo_root), str(repo_root / "src")]),
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "benchmark_ergo_ep_a2a.py"),
            "--dry-run-cpu",
            "--cpu-devices",
            str(ep),
            "--hidden-size",
            "32",
            "--topk",
            str(topk),
            "--replay-counts-npz",
            str(npz_path),
            "--layers",
            "0",
            "--interleave-dp",
            "--dp-size",
            str(ep),
            "--steps",
            "2",
            "--warmup",
            "1",
            "--out-dir",
            str(out_dir),
            *extra_args,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    res = json.loads((out_dir / "ep_a2a_results.json").read_text(encoding="utf-8"))
    assert len(res["results"]) == 1
    r = res["results"][0]
    assert r["roundtrip_exact"] is True
    assert r["dp_interleave_roundtrip_exact"] is True
    assert r["interleave_dp"] is True
    assert r["dp_size"] == 4
    assert r["dp_interleave_token_rows"] == 4
    assert r["dp_interleave_2x_p50_us"] == pytest.approx(
        2.0 * r["dp_interleave_1x_us"]["p50_us"]
    )
    assert r["net_disp_comb_plus_2x_dp_p50_us"] == pytest.approx(
        r["dispatch_us"]["p50_us"]
        + r["combine_us"]["p50_us"]
        + r["dp_interleave_2x_p50_us"]
    )
    assert r["send_rows_per_core"] == [16, 16, 16, 16]
    assert r["xdp_slot_max"] == 4

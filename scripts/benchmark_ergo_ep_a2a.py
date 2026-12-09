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
"""Microbenchmark for Ergo EP ``ragged_all_to_all`` dispatch and combine on TPU.

Measures one layer of the stock ``ErgoMoE`` EP All-to-All transport
(``compute_a2a_routing_tables`` + ``lax.ragged_all_to_all``) across 16 chips
(32 TPU cores = EP32 on TP8xDP4+EP32) with random BF16 activations, timing
``dispatch`` and ``combine`` separately via ``jax.block_until_ready`` with
compile time excluded.

Sweeps:
  (i) Uniform rows per sender: ``256, 1024, 4096, 8192``.
  (ii) Skew at fixed total global rows (``M=1024``): uniform vs one hot
       expert core receiving ``2x`` and ``4x`` the mean row count.
  (iii) Payload layout: one ``[M, 2, 4096]`` collective vs two un-chained
        ``[M, 4096]`` collectives per direction.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from typing import Any

# Enable multi-device CPU simulation before importing JAX when requested.
if "--dry-run-cpu" in sys.argv:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    _xla_flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_force_host_platform_device_count" not in _xla_flags:
        _cpu_n = "4"
        for _idx, _arg in enumerate(sys.argv):
            if _arg == "--cpu-devices" and _idx + 1 < len(sys.argv):
                _cpu_n = sys.argv[_idx + 1]
                break
        os.environ["XLA_FLAGS"] = (
            f"{_xla_flags} --xla_force_host_platform_device_count={_cpu_n}".strip()
        )

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import multihost_utils
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME
from vllm_torchtpu.models.ergo.ops.ep_all_to_all import (
    build_expert_to_slot_map,
    compute_a2a_routing_tables,
)

_DEFAULT_HIDDEN_SIZE = 8192
_DEFAULT_NUM_EXPERTS = 256
_DEFAULT_TOPK = 8


@dataclasses.dataclass(frozen=True)
class SweepCase:
    """One (sweep_group, payload_mode, rows_per_sender, skew, recv_cap) point."""

    group: str
    label: str
    rows_per_sender: int
    recv_cap: int
    skew_factor: float
    transfer_mode: str  # "single_2x4096" or "two_1x4096"
    hot_core: int = 0


def _log(msg: str) -> None:
    if jax.process_index() == 0:
        print(msg, flush=True)


def _sync_all(tag: str) -> None:
    if jax.process_count() > 1:
        multihost_utils.sync_global_devices(tag)


def _semantic_ragged_all_to_all(
    operand: jax.Array,
    output: jax.Array,
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    *,
    axis_name: str,
) -> jax.Array:
    """Pure-JAX semantic reference for ``lax.ragged_all_to_all`` on CPU."""
    del recv_sizes
    axis_size = lax.axis_size(axis_name)
    slices_per_dev = len(input_offsets) // axis_size

    all_ops = lax.all_gather(operand, axis_name=axis_name, axis=0, tiled=False)
    all_in_off = lax.all_gather(input_offsets, axis_name=axis_name, axis=0, tiled=False)
    all_send = lax.all_gather(send_sizes, axis_name=axis_name, axis=0, tiled=False)
    all_out_off = lax.all_gather(
        output_offsets, axis_name=axis_name, axis=0, tiled=False
    )

    me = lax.axis_index(axis_name)
    sz = lax.dynamic_slice(
        all_send, (0, me * slices_per_dev), (axis_size, slices_per_dev)
    )
    in_s = lax.dynamic_slice(
        all_in_off, (0, me * slices_per_dev), (axis_size, slices_per_dev)
    )
    out_s = lax.dynamic_slice(
        all_out_off, (0, me * slices_per_dev), (axis_size, slices_per_dev)
    )
    row_offsets = jnp.arange(operand.shape[0], dtype=jnp.int32)

    def body(k: jax.Array, buf: jax.Array) -> jax.Array:
        src = k // slices_per_dev
        s = k % slices_per_dev
        active = row_offsets < sz[src, s]
        src_rows = jnp.clip(in_s[src, s] + row_offsets, 0, operand.shape[0] - 1)
        dst_rows = jnp.where(active, out_s[src, s] + row_offsets, output.shape[0])
        return buf.at[dst_rows].set(all_ops[src, src_rows], mode="drop")

    return lax.fori_loop(0, axis_size * slices_per_dev, body, output)


def _ragged_a2a(use_cpu_ref: bool) -> Any:
    return _semantic_ragged_all_to_all if use_cpu_ref else lax.ragged_all_to_all


def _build_routing_topk_ids(
    *,
    ep_size: int,
    num_experts: int,
    topk: int,
    rows_per_sender: int,
    skew_factor: float,
    hot_core: int,
    slot_map: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic ``(ep_size, t_shard, topk)`` expert IDs matching skew.

    Returns ``(topk_ids, expected_recv_rows_per_core)`` while holding total
    global routed rows constant at ``ep_size * rows_per_sender``.
    """
    if rows_per_sender % topk != 0:
        raise ValueError(
            f"rows_per_sender={rows_per_sender} must be divisible by topk={topk}"
        )
    if not (0 <= hot_core < ep_size):
        raise ValueError(f"hot_core={hot_core} out of range [0, {ep_size})")
    t_shard = rows_per_sender // topk
    e_local = num_experts // ep_size

    core_experts: list[list[int]] = [[] for _ in range(ep_size)]
    for g_id, slot_id in enumerate(slot_map):
        core_experts[slot_id // e_local].append(g_id)

    total_global_rows = ep_size * rows_per_sender
    send_to_core = np.zeros((ep_size, ep_size), dtype=np.int32)

    if skew_factor <= 1.0:
        base = rows_per_sender // ep_size
        rem = rows_per_sender % ep_size
        for s in range(ep_size):
            send_to_core[s, :] = base
            for k in range(rem):
                dst = (s + k) % ep_size
                send_to_core[s, dst] += 1
    else:
        r_hot = min(total_global_rows, int(round(skew_factor * rows_per_sender)))
        hot_base = r_hot // ep_size
        hot_rem = r_hot % ep_size
        other_cores = [c for c in range(ep_size) if c != hot_core]
        n_other = len(other_cores)
        if n_other == 0:
            send_to_core[:, hot_core] = rows_per_sender
        else:
            for s in range(ep_size):
                to_hot = hot_base + (1 if s < hot_rem else 0)
                to_hot = min(to_hot, rows_per_sender)
                send_to_core[s, hot_core] = to_hot
                rest = rows_per_sender - to_hot
                q, r = divmod(rest, n_other)
                for idx, dst in enumerate(other_cores):
                    send_to_core[s, dst] = q
                for k in range(r):
                    dst = other_cores[(s + k) % n_other]
                    send_to_core[s, dst] += 1

    assert np.all(send_to_core.sum(axis=1) == rows_per_sender)
    expected_recv = send_to_core.sum(axis=0, dtype=np.int32)
    assert int(expected_recv.sum()) == total_global_rows

    topk_ids = np.empty((ep_size, t_shard, topk), dtype=np.int32)
    expert_rr = [0] * ep_size
    for s in range(ep_size):
        flat_experts: list[int] = []
        # Interleave hot core first so routes spread across tokens cleanly.
        order = [hot_core] + [c for c in range(ep_size) if c != hot_core]
        for dst in order:
            cnt = int(send_to_core[s, dst])
            exps = core_experts[dst]
            for _ in range(cnt):
                idx = expert_rr[dst] % len(exps)
                expert_rr[dst] += 1
                flat_experts.append(exps[idx])
        # Transpose-fill (topk, t_shard) -> (t_shard, topk) to balance columns.
        mat = np.asarray(flat_experts, dtype=np.int32).reshape(topk, t_shard).T
        topk_ids[s] = mat
    return topk_ids, expected_recv


def _compute_case_tables(
    mesh: Mesh,
    *,
    ep_size: int,
    num_experts: int,
    slot_map: tuple[int, ...],
    topk_ids_np: np.ndarray,
    use_cpu_ref: bool,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    np.ndarray,
    np.ndarray,
]:
    """Compute dispatch & combine ``ragged_all_to_all`` metadata via stock code."""
    spec = P(EP_AXIS_NAME)
    sharding = NamedSharding(mesh, spec)
    slot_map_arr = jnp.asarray(slot_map, dtype=jnp.int32)
    e_local = num_experts // ep_size

    def _build_local(
        ti: jax.Array, rank_arr: jax.Array
    ) -> tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        me = rank_arr[0, 0]
        if use_cpu_ref:
            # Mirror ep_all_to_all.compute_a2a_routing_tables with CPU ref a2a.
            flat_ids = ti.reshape(-1)
            valid_flat = (flat_ids >= 0) & (flat_ids < num_experts)
            clipped_ids = jnp.clip(flat_ids, 0, num_experts - 1)
            flat_slots = jnp.where(valid_flat, slot_map_arr[clipped_ids], num_experts)
            slot_counts = (
                flat_slots[:, None] == jnp.arange(num_experts, dtype=jnp.int32)[None, :]
            ).sum(axis=0, dtype=jnp.int32)
            ones = jnp.ones((ep_size,), dtype=jnp.int32)
            all_counts = _semantic_ragged_all_to_all(
                slot_counts[None, :],
                jnp.empty((ep_size, num_experts), dtype=jnp.int32),
                jnp.zeros((ep_size,), dtype=jnp.int32),
                ones,
                jnp.full((ep_size,), me, dtype=jnp.int32),
                ones,
                axis_name=EP_AXIS_NAME,
            )
            all_send_offsets = jnp.cumsum(all_counts, axis=1, dtype=jnp.int32) - (
                all_counts
            )
            counts_by_dst_e_src = jnp.transpose(
                all_counts.reshape((ep_size, ep_size, e_local)), (1, 2, 0)
            )
            flat_dst = counts_by_dst_e_src.reshape((ep_size, e_local * ep_size))
            dst_offsets_by_dst_e_src = (
                jnp.cumsum(flat_dst, axis=1, dtype=jnp.int32) - flat_dst
            ).reshape((ep_size, e_local, ep_size))
        else:
            (
                _,
                _,
                _,
                all_counts,
                all_send_offsets,
                dst_offsets_by_dst_e_src,
            ) = compute_a2a_routing_tables(
                ti, slot_map_arr, ep_size, num_experts, EP_AXIS_NAME, me=me
            )

        in_off_1 = lax.dynamic_slice(
            all_send_offsets, (me, 0), (1, num_experts)
        ).reshape((num_experts,))
        send_sz_1 = lax.dynamic_slice(all_counts, (me, 0), (1, num_experts)).reshape(
            (num_experts,)
        )
        out_off_1 = lax.dynamic_slice(
            dst_offsets_by_dst_e_src, (0, 0, me), (ep_size, e_local, 1)
        ).reshape((num_experts,))
        recv_sz_1 = lax.dynamic_slice(
            all_counts, (0, me * e_local), (ep_size, e_local)
        ).reshape((num_experts,))
        in_off_2 = (
            lax.dynamic_slice(
                dst_offsets_by_dst_e_src, (me, 0, 0), (1, e_local, ep_size)
            )
            .reshape((e_local, ep_size))
            .T.reshape((num_experts,))
        )
        out_off_2 = lax.dynamic_slice(
            all_send_offsets, (0, me * e_local), (ep_size, e_local)
        ).reshape((num_experts,))
        return (
            in_off_1,
            send_sz_1,
            out_off_1,
            recv_sz_1,
            in_off_2,
            out_off_2,
            all_counts,
        )

    ti_dev = jax.device_put(topk_ids_np, sharding)
    rank_dev = jax.device_put(np.arange(ep_size, dtype=np.int32)[:, None], sharding)
    fn = jax.jit(
        jax.shard_map(
            _build_local,
            mesh=mesh,
            in_specs=(spec, spec),
            out_specs=(spec,) * 7,
            check_vma=False,
        ),
        out_shardings=(sharding,) * 7,
    )
    in1, ss1, out1, rs1, in2, out2, all_cnt = fn(ti_dev, rank_dev)
    jax.block_until_ready((in1, ss1, out1, rs1, in2, out2, all_cnt))
    ti_dev.delete()
    rank_dev.delete()

    # Extract host/process-0 copy of all_counts (identical across all shards).
    all_cnt_np = np.asarray(all_cnt.addressable_shards[0].data)
    all_cnt.delete()
    send_by_core = all_cnt_np.sum(axis=1, dtype=np.int32)
    recv_by_core = all_cnt_np.reshape(ep_size, ep_size, e_local).sum(
        axis=(0, 2), dtype=np.int32
    )
    return in1, ss1, out1, rs1, in2, out2, send_by_core, recv_by_core


def _compile_direction_pair(
    mesh: Mesh,
    *,
    rows_per_sender: int,
    recv_cap: int,
    hidden_size: int,
    transfer_mode: str,
    use_cpu_ref: bool,
) -> tuple[Any, Any]:
    """Compile separate ``dispatch`` and ``combine`` functions over ``mesh``."""
    if hidden_size % 2 != 0:
        raise ValueError(f"hidden_size={hidden_size} must be even")
    half_h = hidden_size // 2
    spec = P(EP_AXIS_NAME)
    sharding = NamedSharding(mesh, spec)
    a2a = _ragged_a2a(use_cpu_ref)

    def _disp_single(
        src: jax.Array,
        in_off: jax.Array,
        send_sz: jax.Array,
        out_off: jax.Array,
        recv_sz: jax.Array,
    ) -> jax.Array:
        return a2a(
            src,
            jnp.empty((recv_cap, 2, half_h), dtype=src.dtype),
            in_off,
            send_sz,
            out_off,
            recv_sz,
            axis_name=EP_AXIS_NAME,
        )

    def _comb_single(
        src: jax.Array,
        in_off: jax.Array,
        recv_sz: jax.Array,
        out_off: jax.Array,
        send_sz: jax.Array,
    ) -> jax.Array:
        return a2a(
            src,
            jnp.empty((rows_per_sender, 2, half_h), dtype=src.dtype),
            in_off,
            recv_sz,
            out_off,
            send_sz,
            axis_name=EP_AXIS_NAME,
        )

    def _disp_two(
        src0: jax.Array,
        src1: jax.Array,
        in_off: jax.Array,
        send_sz: jax.Array,
        out_off: jax.Array,
        recv_sz: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        r0 = a2a(
            src0,
            jnp.empty((recv_cap, half_h), dtype=src0.dtype),
            in_off,
            send_sz,
            out_off,
            recv_sz,
            axis_name=EP_AXIS_NAME,
        )
        r1 = a2a(
            src1,
            jnp.empty((recv_cap, half_h), dtype=src1.dtype),
            in_off,
            send_sz,
            out_off,
            recv_sz,
            axis_name=EP_AXIS_NAME,
        )
        return r0, r1

    def _comb_two(
        src0: jax.Array,
        src1: jax.Array,
        in_off: jax.Array,
        recv_sz: jax.Array,
        out_off: jax.Array,
        send_sz: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        o0 = a2a(
            src0,
            jnp.empty((rows_per_sender, half_h), dtype=src0.dtype),
            in_off,
            recv_sz,
            out_off,
            send_sz,
            axis_name=EP_AXIS_NAME,
        )
        o1 = a2a(
            src1,
            jnp.empty((rows_per_sender, half_h), dtype=src1.dtype),
            in_off,
            recv_sz,
            out_off,
            send_sz,
            axis_name=EP_AXIS_NAME,
        )
        return o0, o1

    if transfer_mode == "single_2x4096":
        disp_sm = jax.jit(
            jax.shard_map(
                _disp_single,
                mesh=mesh,
                in_specs=(spec,) * 5,
                out_specs=spec,
                check_vma=False,
            ),
            out_shardings=sharding,
        )
        comb_sm = jax.jit(
            jax.shard_map(
                _comb_single,
                mesh=mesh,
                in_specs=(spec,) * 5,
                out_specs=spec,
                check_vma=False,
            ),
            out_shardings=sharding,
        )
    elif transfer_mode == "two_1x4096":
        disp_sm = jax.jit(
            jax.shard_map(
                _disp_two,
                mesh=mesh,
                in_specs=(spec,) * 6,
                out_specs=(spec, spec),
                check_vma=False,
            ),
            out_shardings=(sharding, sharding),
        )
        comb_sm = jax.jit(
            jax.shard_map(
                _comb_two,
                mesh=mesh,
                in_specs=(spec,) * 6,
                out_specs=(spec, spec),
                check_vma=False,
            ),
            out_shardings=(sharding, sharding),
        )
    else:
        raise ValueError(f"Unsupported transfer_mode={transfer_mode!r}")

    return disp_sm, comb_sm


def _summarize_us(samples_ms: list[float]) -> dict[str, float]:
    s = sorted(samples_ms)
    n = len(s)
    p50_ms = float(statistics.median(s))
    p90_idx = min(n - 1, int(round(0.90 * (n - 1))))
    return {
        "p50_us": p50_ms * 1000.0,
        "mean_us": float(statistics.fmean(s)) * 1000.0,
        "min_us": s[0] * 1000.0,
        "p90_us": s[p90_idx] * 1000.0,
        "max_us": s[-1] * 1000.0,
    }


def _time_fn(
    fn: Any,
    args: tuple[Any, ...],
    *,
    warmup: int,
    steps: int,
    sync_tag: str,
) -> dict[str, float]:
    """Warm up, barrier-sync multi-host workers, and time ``fn(*args)``."""
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)
        if isinstance(out, tuple):
            for x in out:
                x.delete()
        else:
            out.delete()
    if jax.process_count() > 1:
        multihost_utils.sync_global_devices(sync_tag)

    times_ms: list[float] = []
    for _ in range(steps):
        t0 = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if isinstance(out, tuple):
            for x in out:
                x.delete()
        else:
            out.delete()
    return _summarize_us(times_ms)


def _allocate_random_bf16(
    mesh: Mesh,
    *,
    rows: int,
    hidden_size: int,
    split_two: bool,
    seed: int,
) -> tuple[jax.Array, ...]:
    """Allocate sharded random BF16 payload(s) on device."""
    spec = P(EP_AXIS_NAME)
    sharding = NamedSharding(mesh, spec)
    half_h = hidden_size // 2

    def _make_one(offset: int) -> jax.Array:
        def _shard_rng() -> jax.Array:
            me = lax.axis_index(EP_AXIS_NAME)
            key = jax.random.fold_in(jax.random.PRNGKey(seed + offset), me)
            shape = (rows, half_h) if split_two else (rows, 2, half_h)
            return (jax.random.normal(key, shape, dtype=jnp.float32) * 0.02).astype(
                jnp.bfloat16
            )

        return jax.jit(
            jax.shard_map(
                _shard_rng,
                mesh=mesh,
                in_specs=(),
                out_specs=spec,
                check_vma=False,
            ),
            out_shardings=sharding,
        )()

    arrs = (_make_one(0), _make_one(1)) if split_two else (_make_one(0),)
    jax.block_until_ready(arrs)
    return arrs


def _build_default_cases(
    *,
    uniform_rows: list[int],
    skew_rows: int,
    skew_factors: list[float],
    split_rows: list[int],
    include_split_skew: bool,
) -> list[SweepCase]:
    cases: list[SweepCase] = []
    # (i) Uniform rows per sender sweep: single [M, 2, 4096].
    for m in uniform_rows:
        cases.append(
            SweepCase(
                group="sweep_i_uniform_rows",
                label=f"uniform_m{m}_cap{m}_single",
                rows_per_sender=m,
                recv_cap=m,
                skew_factor=1.0,
                transfer_mode="single_2x4096",
            )
        )

    # (ii) Skew sweep at fixed total global rows (M=skew_rows):
    # Compare uniform vs 2x vs 4x at both tight recv_cap=max_recv and matched
    # fixed recv_cap=max_skew_cap so buffer size and traffic skew separate cleanly.
    max_skew_cap = max(int(round(f * skew_rows)) for f in skew_factors)
    if max_skew_cap != skew_rows:
        cases.append(
            SweepCase(
                group="sweep_ii_skew",
                label=f"uniform_m{skew_rows}_cap{max_skew_cap}_single",
                rows_per_sender=skew_rows,
                recv_cap=max_skew_cap,
                skew_factor=1.0,
                transfer_mode="single_2x4096",
            )
        )
    for f in skew_factors:
        tag = f"hot{int(round(f))}x" if f > 1.0 else "uniform"
        tight_cap = int(round(f * skew_rows))
        if f > 1.0:
            cases.append(
                SweepCase(
                    group="sweep_ii_skew",
                    label=f"{tag}_m{skew_rows}_cap{tight_cap}_single",
                    rows_per_sender=skew_rows,
                    recv_cap=tight_cap,
                    skew_factor=f,
                    transfer_mode="single_2x4096",
                )
            )
            if tight_cap != max_skew_cap:
                cases.append(
                    SweepCase(
                        group="sweep_ii_skew",
                        label=f"{tag}_m{skew_rows}_cap{max_skew_cap}_single",
                        rows_per_sender=skew_rows,
                        recv_cap=max_skew_cap,
                        skew_factor=f,
                        transfer_mode="single_2x4096",
                    )
                )

    # (iii) Single [M, 2, 4096] vs two [M, 4096] transfers.
    for m in split_rows:
        cases.append(
            SweepCase(
                group="sweep_iii_split",
                label=f"uniform_m{m}_cap{m}_two1x4096",
                rows_per_sender=m,
                recv_cap=m,
                skew_factor=1.0,
                transfer_mode="two_1x4096",
            )
        )
    if include_split_skew:
        for f in skew_factors:
            if f <= 1.0:
                continue
            tag = f"hot{int(round(f))}x"
            cases.append(
                SweepCase(
                    group="sweep_iii_split",
                    label=f"{tag}_m{skew_rows}_cap{max_skew_cap}_two1x4096",
                    rows_per_sender=skew_rows,
                    recv_cap=max_skew_cap,
                    skew_factor=f,
                    transfer_mode="two_1x4096",
                )
            )
    return cases


def _read_uri_bytes(uri: str) -> bytes:
    if uri.startswith("gs://"):
        return subprocess.run(
            ["gcloud", "storage", "cat", uri],
            check=True,
            capture_output=True,
            timeout=60,
        ).stdout
    with open(uri, "rb") as f:
        return f.read()


def _load_replay_counts(
    npz_uri: str,
) -> tuple[np.ndarray, tuple[int, ...] | None]:
    """Load true ``(layers, ep_size, num_experts)`` counts and mesh rank order.

    ``ep_counts_logger.py`` originally indexed ``all_counts`` with
    ``argsort(expert_to_slot)`` instead of ``expert_to_slot``; when raw
    ``all_counts`` and ``expert_to_slot`` are present in the ``.npz``, derive
    the exact ground-truth per-expert counts directly via pullback
    ``all_counts[:, :, expert_to_slot]``.
    """
    with np.load(io.BytesIO(_read_uri_bytes(npz_uri)), allow_pickle=False) as d:
        if "all_counts" in d and "expert_to_slot" in d:
            slot_map = np.asarray(d["expert_to_slot"], dtype=np.int64)
            counts_by_expert = np.asarray(d["all_counts"], dtype=np.int32)[
                :, :, slot_map
            ]
        elif "all_counts_by_expert" in d:
            counts_by_expert = np.asarray(d["all_counts_by_expert"], dtype=np.int32)
        else:
            raise ValueError(
                f"{npz_uri}: missing 'all_counts'+'expert_to_slot' and "
                "'all_counts_by_expert'"
            )
        rank_order = (
            tuple(int(x) for x in d["ep_rank_order"].tolist())
            if "ep_rank_order" in d
            else None
        )
    return counts_by_expert, rank_order


def _resolve_layer_slot_table(
    placement: Any | None,
    *,
    layer_idx: int,
    ep_size: int,
    num_experts: int,
    mesh_rank_order: tuple[int, ...],
) -> tuple[tuple[tuple[int, ...], ...], int]:
    """Return ``(physical_slot_table, num_slots)`` for one MoE layer."""
    ep_to_mesh = [0] * ep_size
    for mesh_idx, ep_r in enumerate(mesh_rank_order):
        ep_to_mesh[ep_r] = mesh_idx

    def _to_phys(logical_row: Sequence[int], e_local: int) -> tuple[int, ...]:
        return tuple(
            ep_to_mesh[int(s) // e_local] * e_local + (int(s) % e_local)
            for s in logical_row
        )

    if placement is None:
        e_local = num_experts // ep_size
        return (_to_phys(range(num_experts), e_local),), num_experts

    if isinstance(placement, dict):
        if placement.get("ep_rank_order_applied", False):
            raise ValueError(
                "Placement JSON with ep_rank_order_applied=true is not supported"
            )
        if (
            placement.get("ep_size") is not None
            and int(placement["ep_size"]) != ep_size
        ):
            raise ValueError(
                f"Placement ep_size={placement['ep_size']} != mesh ep_size={ep_size}"
            )
        if (
            placement.get("num_experts") is not None
            and int(placement["num_experts"]) != num_experts
        ):
            raise ValueError(
                f"Placement num_experts={placement['num_experts']} != {num_experts}"
            )
        table = placement["expert_to_slot"]
    else:
        table = placement

    if not (0 <= layer_idx < len(table)):
        raise ValueError(f"layer_idx={layer_idx} out of range [0, {len(table)})")

    is_v2 = isinstance(placement, dict) and (
        placement.get("schema_version") == 2 or "slot_to_expert" in placement
    )
    if is_v2:
        assert isinstance(placement, dict)
        num_slots = len(placement["slot_to_expert"][layer_idx])
        if num_slots % ep_size != 0:
            raise ValueError(
                f"Layer {layer_idx}: num_slots={num_slots} not divisible by {ep_size}"
            )
        e_local = num_slots // ep_size
        copies = tuple(_to_phys(row, e_local) for row in table[layer_idx])
        return copies, num_slots

    e_local = num_experts // ep_size
    return (_to_phys(table[layer_idx], e_local),), num_experts


def _build_all_counts_from_expert_counts(
    counts_by_expert_layer: np.ndarray,
    slot_table: tuple[tuple[int, ...], ...],
    num_slots: int,
) -> np.ndarray:
    """Project ``(ep_size, num_experts)`` counts onto ``(ep_size, num_slots)``."""
    ep_size, num_experts = counts_by_expert_layer.shape
    all_counts = np.zeros((ep_size, num_slots), dtype=np.int32)
    num_copies = len(slot_table)
    if num_copies == 1:
        phys = np.asarray(slot_table[0], dtype=np.int64)
        np.add.at(all_counts.T, phys, counts_by_expert_layer.T)
        return all_counts

    slots_mat = np.asarray(slot_table, dtype=np.int64)
    for src in range(ep_size):
        odd_phase = src & 1
        for g in range(num_experts):
            cnt = int(counts_by_expert_layer[src, g])
            if cnt <= 0:
                continue
            targets = slots_mat[:, g]
            if int(targets.min()) == int(targets.max()):
                all_counts[src, int(targets[0])] += cnt
                continue
            q, rem = divmod(cnt, num_copies)
            if q:
                for c in range(num_copies):
                    all_counts[src, int(targets[c])] += q
            for j in range(rem):
                all_counts[src, int(targets[(odd_phase + j) % num_copies])] += 1
            if rem:
                odd_phase += 1
    return all_counts


def _dp_peer_groups(
    ep_size: int, dp_size: int, mesh_rank_order: tuple[int, ...]
) -> tuple[tuple[int, ...], ...]:
    """Return ``tp_size`` mesh-index tuples pairing each TP rank across DP."""
    if dp_size < 2 or ep_size % dp_size != 0:
        raise ValueError(f"dp_size={dp_size} must be >= 2 and divide ep_size={ep_size}")
    if len(mesh_rank_order) != ep_size:
        raise ValueError(
            f"len(mesh_rank_order)={len(mesh_rank_order)} != ep_size={ep_size}"
        )
    tp_size = ep_size // dp_size
    ep_to_mesh = [0] * ep_size
    for mesh_idx, ep_r in enumerate(mesh_rank_order):
        ep_to_mesh[ep_r] = mesh_idx
    return tuple(
        tuple(ep_to_mesh[dp * tp_size + tp] for dp in range(dp_size))
        for tp in range(tp_size)
    )


def _interleave_dp_counts(
    counts_by_expert_layer: np.ndarray, dp_groups: Sequence[Sequence[int]]
) -> np.ndarray:
    """Average per-expert counts across DP peers at fixed TP rank.

    Uses cyclic remainder apportionment so expert sums across DP peers are exact
    and per-core routed row totals remain balanced (exact when inputs match).
    """
    ep_size, num_experts = counts_by_expert_layer.shape
    out = np.zeros((ep_size, num_experts), dtype=np.int32)
    dp_size = len(dp_groups[0])
    for peers in dp_groups:
        peer_idx = np.asarray(peers, dtype=np.int64)
        totals = counts_by_expert_layer[peer_idx, :].sum(axis=0, dtype=np.int64)
        cursor = 0
        for e in range(num_experts):
            q, rem = divmod(int(totals[e]), dp_size)
            if q:
                out[peer_idx, e] = q
            if rem:
                for r in range(rem):
                    out[peer_idx[(cursor + r) % dp_size], e] += 1
                cursor = (cursor + rem) % dp_size
    return out


def _xdp_slot_max(
    all_counts: np.ndarray, *, dp_size: int, mesh_rank_order: tuple[int, ...]
) -> int:
    """Max routed rows sent from one remote DP host into a single expert slot."""
    ep_size, num_slots = all_counts.shape
    if dp_size < 2 or ep_size % dp_size != 0:
        return int(all_counts.max())
    tp_size = ep_size // dp_size
    e_local = num_slots // ep_size
    ep_to_mesh = [0] * ep_size
    for mesh_idx, ep_r in enumerate(mesh_rank_order):
        ep_to_mesh[ep_r] = mesh_idx
    dp_slot = np.zeros((dp_size, num_slots), dtype=np.int32)
    for dp in range(dp_size):
        cores = [ep_to_mesh[dp * tp_size + tp] for tp in range(tp_size)]
        dp_slot[dp] = all_counts[cores].sum(axis=0, dtype=np.int32)
    best = 0
    for dst_m in range(ep_size):
        dst_dp = mesh_rank_order[dst_m] // tp_size
        s0, s1 = dst_m * e_local, (dst_m + 1) * e_local
        for src_dp in range(dp_size):
            if src_dp != dst_dp:
                val = int(dp_slot[src_dp, s0:s1].max())
                if val > best:
                    best = val
    return best


def _compile_dp_interleave(
    mesh: Mesh,
    *,
    dp_groups: tuple[tuple[int, ...], ...],
) -> Any:
    """Build sharded 4-way DP-axis ``all_to_all`` over ``[token_rows, hidden]``."""
    spec = P(EP_AXIS_NAME)
    sharding = NamedSharding(mesh, spec)

    def _dp_a2a(x: jax.Array) -> jax.Array:
        return lax.all_to_all(
            x,
            axis_name=EP_AXIS_NAME,
            split_axis=0,
            concat_axis=0,
            axis_index_groups=dp_groups,
            tiled=True,
        )

    return jax.jit(
        jax.shard_map(
            _dp_a2a,
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=False,
        ),
        out_shardings=sharding,
    )


def _allocate_dp_interleave_bf16(
    mesh: Mesh,
    *,
    token_rows: int,
    hidden_size: int,
    seed: int = 303,
) -> jax.Array:
    """Allocate sharded ``(token_rows, hidden_size)`` BF16 activations."""
    spec = P(EP_AXIS_NAME)
    sharding = NamedSharding(mesh, spec)

    def _make_shard() -> jax.Array:
        me = lax.axis_index(EP_AXIS_NAME)
        key = jax.random.fold_in(jax.random.PRNGKey(seed), me)
        return (
            jax.random.normal(key, (token_rows, hidden_size), dtype=jnp.float32) * 0.02
        ).astype(jnp.bfloat16)

    arr = jax.jit(
        jax.shard_map(
            _make_shard,
            mesh=mesh,
            in_specs=(),
            out_specs=spec,
            check_vma=False,
        ),
        out_shardings=sharding,
    )()
    jax.block_until_ready(arr)
    return arr


def _routing_tables_from_all_counts(
    mesh: Mesh, all_counts: np.ndarray
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    np.ndarray,
    np.ndarray,
]:
    """Compute sharded dispatch/combine ``ragged_all_to_all`` offset/size tables."""
    ep_size, num_slots = all_counts.shape
    e_local = num_slots // ep_size
    all_send_offsets = np.cumsum(all_counts, axis=1, dtype=np.int32) - all_counts
    counts_by_dst_e_src = np.transpose(
        all_counts.reshape((ep_size, ep_size, e_local)), (1, 2, 0)
    )
    flat_dst = counts_by_dst_e_src.reshape((ep_size, e_local * ep_size))
    dst_offsets_by_dst_e_src = (
        np.cumsum(flat_dst, axis=1, dtype=np.int32) - flat_dst
    ).reshape((ep_size, e_local, ep_size))

    in_off_1 = all_send_offsets.copy()
    send_sz_1 = all_counts.copy()
    out_off_1 = np.empty((ep_size, num_slots), dtype=np.int32)
    recv_sz_1 = np.empty((ep_size, num_slots), dtype=np.int32)
    in_off_2 = np.empty((ep_size, num_slots), dtype=np.int32)
    out_off_2 = np.empty((ep_size, num_slots), dtype=np.int32)
    for me in range(ep_size):
        out_off_1[me] = dst_offsets_by_dst_e_src[:, :, me].reshape((num_slots,))
        recv_sz_1[me] = all_counts[:, me * e_local : (me + 1) * e_local].reshape(
            (num_slots,)
        )
        in_off_2[me] = dst_offsets_by_dst_e_src[me, :, :].T.reshape((num_slots,))
        out_off_2[me] = all_send_offsets[:, me * e_local : (me + 1) * e_local].reshape(
            (num_slots,)
        )

    sharding = NamedSharding(mesh, P(EP_AXIS_NAME))
    tensors = tuple(
        jax.device_put(arr.reshape((-1,)), sharding)
        for arr in (in_off_1, send_sz_1, out_off_1, recv_sz_1, in_off_2, out_off_2)
    )
    jax.block_until_ready(tensors)
    send_by_core = all_counts.sum(axis=1, dtype=np.int32)
    recv_by_core = all_counts.reshape((ep_size, ep_size, e_local)).sum(
        axis=(0, 2), dtype=np.int32
    )
    return (*tensors, send_by_core, recv_by_core)


def _verify_dp_interleave_roundtrip(dp_c: Any, dp_in: jax.Array) -> bool:
    dp_mid = dp_c(dp_in)
    dp_back = dp_c(dp_mid)
    jax.block_until_ready(dp_back)
    ok = True
    for s_exp, s_got in zip(
        dp_in.addressable_shards, dp_back.addressable_shards, strict=True
    ):
        if not np.array_equal(
            np.asarray(s_exp.data, dtype=jnp.float32),
            np.asarray(s_got.data, dtype=jnp.float32),
        ):
            ok = False
            break
    dp_mid.delete()
    dp_back.delete()
    if jax.process_count() > 1:
        gathered = multihost_utils.process_allgather(
            np.asarray([int(ok)], dtype=np.int32), tiled=True
        )
        ok = bool(np.all(np.asarray(gathered) == 1))
    return ok


def _benchmark_tables(
    mesh: Mesh,
    *,
    group: str,
    label: str,
    rows_per_sender: int,
    recv_cap: int,
    skew_factor: float,
    transfer_mode: str,
    hidden_size: int,
    tables: tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        np.ndarray,
        np.ndarray,
    ],
    warmup: int,
    steps: int,
    use_cpu_ref: bool,
    xprof_dir: str | None,
    xprof_steps: int,
    extra_meta: dict[str, Any] | None = None,
    dp_groups: tuple[tuple[int, ...], ...] | None = None,
    topk: int = _DEFAULT_TOPK,
) -> dict[str, Any]:
    in1, ss1, out1, rs1, in2, out2, send_by_core, recv_by_core = tables
    eff_cap = max(recv_cap, int(recv_by_core.max()))
    split_two = transfer_mode == "two_1x4096"

    disp_sm, comb_sm = _compile_direction_pair(
        mesh,
        rows_per_sender=rows_per_sender,
        recv_cap=eff_cap,
        hidden_size=hidden_size,
        transfer_mode=transfer_mode,
        use_cpu_ref=use_cpu_ref,
    )
    disp_inputs = _allocate_random_bf16(
        mesh,
        rows=rows_per_sender,
        hidden_size=hidden_size,
        split_two=split_two,
        seed=101,
    )
    comb_inputs = _allocate_random_bf16(
        mesh,
        rows=eff_cap,
        hidden_size=hidden_size,
        split_two=split_two,
        seed=202,
    )

    disp_args = (*disp_inputs, in1, ss1, out1, rs1)
    comb_args = (*comb_inputs, in2, rs1, out2, ss1)

    tc0 = time.perf_counter()
    disp_c = disp_sm.lower(*disp_args).compile()
    disp_compile_s = time.perf_counter() - tc0

    tc1 = time.perf_counter()
    comb_c = comb_sm.lower(*comb_args).compile()
    comb_compile_s = time.perf_counter() - tc1

    dp_c: Any = None
    dp_in: jax.Array | None = None
    dp_compile_s = 0.0
    dp_token_rows = 0
    dp_size = len(dp_groups[0]) if dp_groups else 0
    dp_roundtrip_exact = False
    if dp_groups is not None:
        if rows_per_sender <= 0 or rows_per_sender % topk != 0:
            raise ValueError(
                f"rows_per_sender={rows_per_sender} must be divisible by topk={topk} "
                "for --interleave-dp"
            )
        dp_token_rows = rows_per_sender // topk
        if dp_token_rows <= 0 or dp_token_rows % dp_size != 0:
            raise ValueError(
                f"dp_token_rows={dp_token_rows} must be divisible by dp_size={dp_size}"
            )
        dp_sm = _compile_dp_interleave(mesh, dp_groups=dp_groups)
        dp_in = _allocate_dp_interleave_bf16(
            mesh, token_rows=dp_token_rows, hidden_size=hidden_size
        )
        tc2 = time.perf_counter()
        dp_c = dp_sm.lower(dp_in).compile()
        dp_compile_s = time.perf_counter() - tc2
        dp_roundtrip_exact = _verify_dp_interleave_roundtrip(dp_c, dp_in)
        if not dp_roundtrip_exact:
            raise AssertionError(f"{label}: DP interleave round-trip mismatch")

    # Single un-timed round-trip identity check over each rank's sent prefix.
    disp_probe = disp_c(*disp_args)
    disp_probe_tuple = disp_probe if isinstance(disp_probe, tuple) else (disp_probe,)
    comb_probe = comb_c(*disp_probe_tuple, in2, rs1, out2, ss1)
    comb_probe_tuple = comb_probe if isinstance(comb_probe, tuple) else (comb_probe,)
    jax.block_until_ready(comb_probe_tuple)
    roundtrip_exact = True
    for exp_arr, got_arr in zip(disp_inputs, comb_probe_tuple, strict=True):
        for s_exp, s_got in zip(
            exp_arr.addressable_shards, got_arr.addressable_shards, strict=True
        ):
            shard_idx = s_exp.index[0].start // rows_per_sender
            sent_n = int(send_by_core[shard_idx])
            if not np.array_equal(
                np.asarray(s_exp.data, dtype=np.float32)[:sent_n],
                np.asarray(s_got.data, dtype=np.float32)[:sent_n],
            ):
                roundtrip_exact = False
                break
        if not roundtrip_exact:
            break
    for obj in (*disp_probe_tuple, *comb_probe_tuple):
        obj.delete()
    if jax.process_count() > 1:
        gathered_exact = multihost_utils.process_allgather(
            np.asarray([int(roundtrip_exact)], dtype=np.int32),
            tiled=True,
        )
        roundtrip_exact = bool(np.all(np.asarray(gathered_exact) == 1))
    if not roundtrip_exact:
        raise AssertionError(f"{label}: dispatch -> combine round-trip mismatch")

    disp_stats = _time_fn(
        disp_c,
        disp_args,
        warmup=warmup,
        steps=steps,
        sync_tag=f"disp_{label}",
    )
    comb_stats = _time_fn(
        comb_c,
        comb_args,
        warmup=warmup,
        steps=steps,
        sync_tag=f"comb_{label}",
    )
    dp_stats: dict[str, float] | None = None
    if dp_c is not None and dp_in is not None:
        dp_stats = _time_fn(
            dp_c,
            (dp_in,),
            warmup=warmup,
            steps=steps,
            sync_tag=f"dp_a2a_{label}",
        )

    if xprof_dir is not None:
        case_xp_dir = os.path.join(xprof_dir, label)
        if not case_xp_dir.startswith("gs://"):
            os.makedirs(case_xp_dir, exist_ok=True)
        started = False
        try:
            _sync_all(f"pre_xprof_{label}")
            if jax.process_index() == 0:
                jax.profiler.start_trace(case_xp_dir)
                started = True
            _sync_all(f"xprof_started_{label}")
            for x_idx in range(xprof_steps):
                if dp_c is not None and dp_in is not None:
                    with jax.profiler.StepTraceAnnotation(
                        "dp_interleave", step_num=x_idx
                    ):
                        dp_out = dp_c(dp_in)
                        jax.block_until_ready(dp_out)
                    dp_out.delete()
                with jax.profiler.StepTraceAnnotation("dispatch", step_num=x_idx):
                    d_out = disp_c(*disp_args)
                    jax.block_until_ready(d_out)
                with jax.profiler.StepTraceAnnotation("combine", step_num=x_idx):
                    c_out = comb_c(*comb_args)
                    jax.block_until_ready(c_out)
                for obj in (d_out, c_out):
                    if isinstance(obj, tuple):
                        for t in obj:
                            t.delete()
                    else:
                        obj.delete()
            _sync_all(f"xprof_done_{label}")
            if started:
                jax.profiler.stop_trace()
            _log(f"[xprof] captured {xprof_steps} steps for {label} -> {case_xp_dir}")
        except Exception as exc:  # noqa: BLE001
            if started:
                with suppress(Exception):
                    jax.profiler.stop_trace()
            _log(f"[xprof] capture failed for {label}: {exc}")

    # Release device arrays cleanly before next case.
    for arr in (*disp_inputs, *comb_inputs, in1, ss1, out1, rs1, in2, out2):
        arr.delete()
    if dp_in is not None:
        dp_in.delete()

    row_bytes = hidden_size * 2  # BF16 payload per routed row
    own_bytes = rows_per_sender * row_bytes
    max_recv_rows = int(recv_by_core.max())
    hot_bytes = max_recv_rows * row_bytes
    disp_gbs_own = (
        (own_bytes / (disp_stats["p50_us"] * 1e-6)) / 1e9
        if disp_stats["p50_us"] > 0
        else 0.0
    )
    comb_gbs_own = (
        (own_bytes / (comb_stats["p50_us"] * 1e-6)) / 1e9
        if comb_stats["p50_us"] > 0
        else 0.0
    )
    comb_gbs_hot = (
        (hot_bytes / (comb_stats["p50_us"] * 1e-6)) / 1e9
        if comb_stats["p50_us"] > 0
        else 0.0
    )

    rec: dict[str, Any] = {
        "group": group,
        "label": label,
        "transfer_mode": transfer_mode,
        "rows_per_sender": rows_per_sender,
        "recv_cap": eff_cap,
        "skew_factor": skew_factor,
        "total_global_rows": int(send_by_core.sum()),
        "send_rows_per_core": send_by_core.tolist(),
        "recv_rows_per_core": recv_by_core.tolist(),
        "send_rows_summary": {
            "min": int(send_by_core.min()),
            "p50": float(np.median(send_by_core)),
            "max": int(send_by_core.max()),
        },
        "recv_rows_summary": {
            "min": int(recv_by_core.min()),
            "p50": float(np.median(recv_by_core)),
            "max": max_recv_rows,
        },
        "compile_s": {
            "dispatch": disp_compile_s,
            "combine": comb_compile_s,
            **({"dp_interleave": dp_compile_s} if dp_stats is not None else {}),
        },
        "dispatch_us": disp_stats,
        "combine_us": comb_stats,
        "roundtrip_exact": roundtrip_exact,
        "disp_eff_gbs_own": disp_gbs_own,
        "comb_eff_gbs_own": comb_gbs_own,
        "comb_eff_gbs_hot_sender": comb_gbs_hot,
    }
    if dp_stats is not None:
        dp_remote_bytes = (dp_token_rows * (dp_size - 1) // dp_size) * hidden_size * 2
        dp_gbs = (
            (dp_remote_bytes / (dp_stats["p50_us"] * 1e-6)) / 1e9
            if dp_stats["p50_us"] > 0
            else 0.0
        )
        net_p50 = disp_stats["p50_us"] + comb_stats["p50_us"] + 2.0 * dp_stats["p50_us"]
        rec.update(
            {
                "interleave_dp": True,
                "dp_size": dp_size,
                "dp_interleave_token_rows": dp_token_rows,
                "dp_interleave_remote_bytes_per_core": dp_remote_bytes,
                "dp_interleave_1x_us": dp_stats,
                "dp_interleave_2x_p50_us": 2.0 * dp_stats["p50_us"],
                "dp_interleave_2x_mean_us": 2.0 * dp_stats["mean_us"],
                "dp_interleave_eff_gbs": dp_gbs,
                "dp_interleave_roundtrip_exact": dp_roundtrip_exact,
                "net_disp_comb_plus_2x_dp_p50_us": net_p50,
            }
        )
    if extra_meta:
        rec.update(extra_meta)
    dp_msg = ""
    if dp_stats is not None:
        net_p50_us = (
            disp_stats["p50_us"] + comb_stats["p50_us"] + 2.0 * dp_stats["p50_us"]
        )
        dp_msg = (
            f" | dp_2x_p50={2.0 * dp_stats['p50_us']:.1f}us (net={net_p50_us:.1f}us)"
        )
    _log(
        f"[{group}] {label}: "
        f"disp_p50={disp_stats['p50_us']:.1f}us ({disp_gbs_own:.1f} GB/s) | "
        f"comb_p50={comb_stats['p50_us']:.1f}us (own={comb_gbs_own:.1f}, "
        f"hot={comb_gbs_hot:.1f} GB/s){dp_msg} | exact={roundtrip_exact} | "
        f"send_rows={send_by_core.tolist()} | "
        f"recv_rows={recv_by_core.tolist()}"
    )
    return rec


def _run_case(
    mesh: Mesh,
    case: SweepCase,
    *,
    ep_size: int,
    num_experts: int,
    topk: int,
    hidden_size: int,
    slot_map: tuple[int, ...],
    warmup: int,
    steps: int,
    use_cpu_ref: bool,
    xprof_dir: str | None,
    xprof_steps: int,
) -> dict[str, Any]:
    topk_ids_np, expected_recv = _build_routing_topk_ids(
        ep_size=ep_size,
        num_experts=num_experts,
        topk=topk,
        rows_per_sender=case.rows_per_sender,
        skew_factor=case.skew_factor,
        hot_core=case.hot_core,
        slot_map=slot_map,
    )
    tables = _compute_case_tables(
        mesh,
        ep_size=ep_size,
        num_experts=num_experts,
        slot_map=slot_map,
        topk_ids_np=topk_ids_np,
        use_cpu_ref=use_cpu_ref,
    )
    assert np.array_equal(tables[-1], expected_recv), (
        f"recv_by_core={tables[-1].tolist()} != expected={expected_recv.tolist()}"
    )
    return _benchmark_tables(
        mesh,
        group=case.group,
        label=case.label,
        rows_per_sender=case.rows_per_sender,
        recv_cap=case.recv_cap,
        skew_factor=case.skew_factor,
        transfer_mode=case.transfer_mode,
        hidden_size=hidden_size,
        tables=tables,
        warmup=warmup,
        steps=steps,
        use_cpu_ref=use_cpu_ref,
        xprof_dir=xprof_dir,
        xprof_steps=xprof_steps,
    )


def _run_replay_layer(
    mesh: Mesh,
    *,
    layer_idx: int,
    counts_by_expert_layer: np.ndarray,
    placement: Any | None,
    placement_tag: str,
    ep_size: int,
    num_experts: int,
    hidden_size: int,
    mesh_rank_order: tuple[int, ...],
    rows_per_sender_floor: int,
    recv_cap_override: int,
    warmup: int,
    steps: int,
    use_cpu_ref: bool,
    xprof_dir: str | None,
    xprof_steps: int,
    interleave_dp: bool = False,
    dp_size: int = 4,
    topk: int = _DEFAULT_TOPK,
) -> dict[str, Any]:
    dp_groups: tuple[tuple[int, ...], ...] | None = None
    eff_counts = counts_by_expert_layer
    if interleave_dp:
        dp_groups = _dp_peer_groups(ep_size, dp_size, mesh_rank_order)
        eff_counts = _interleave_dp_counts(counts_by_expert_layer, dp_groups)

    slot_table, num_slots = _resolve_layer_slot_table(
        placement,
        layer_idx=layer_idx,
        ep_size=ep_size,
        num_experts=num_experts,
        mesh_rank_order=mesh_rank_order,
    )
    all_counts = _build_all_counts_from_expert_counts(eff_counts, slot_table, num_slots)
    tables = _routing_tables_from_all_counts(mesh, all_counts)
    send_by_core, recv_by_core = tables[-2], tables[-1]
    rows_per_sender = max(rows_per_sender_floor, int(send_by_core.max()))
    recv_cap = (
        recv_cap_override
        if recv_cap_override > 0
        else max(rows_per_sender, int(recv_by_core.max()))
    )
    max_recv = int(recv_by_core.max())
    mean_recv = max(1.0, float(recv_by_core.mean()))
    idp_tag = f"_idp{dp_size}" if interleave_dp else ""
    label = f"replay_L{layer_idx}_{placement_tag}{idp_tag}_s{num_slots}"
    extra_meta: dict[str, Any] = {
        "moe_layer_idx": layer_idx,
        "placement": placement_tag,
        "num_slots": num_slots,
        "num_copies": len(slot_table),
    }
    if dp_size >= 2 and ep_size % dp_size == 0 and len(mesh_rank_order) == ep_size:
        extra_meta["xdp_slot_max"] = _xdp_slot_max(
            all_counts, dp_size=dp_size, mesh_rank_order=mesh_rank_order
        )
    return _benchmark_tables(
        mesh,
        group="replay_counts",
        label=label,
        rows_per_sender=rows_per_sender,
        recv_cap=recv_cap,
        skew_factor=max_recv / mean_recv,
        transfer_mode="single_2x4096",
        hidden_size=hidden_size,
        tables=tables,
        warmup=warmup,
        steps=steps,
        use_cpu_ref=use_cpu_ref,
        xprof_dir=xprof_dir,
        xprof_steps=xprof_steps,
        extra_meta=extra_meta,
        dp_groups=dp_groups,
        topk=topk,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--coordinator-addr", type=str, default="")
    p.add_argument("--num-processes", type=int, default=1)
    p.add_argument("--process-id", type=int, default=0)
    p.add_argument("--hidden-size", type=int, default=_DEFAULT_HIDDEN_SIZE)
    p.add_argument("--num-experts", type=int, default=_DEFAULT_NUM_EXPERTS)
    p.add_argument("--topk", type=int, default=_DEFAULT_TOPK)
    p.add_argument("--uniform-rows", type=str, default="256,1024,4096,8192")
    p.add_argument("--skew-rows", type=int, default=1024)
    p.add_argument("--skew-factors", type=str, default="1,2,4")
    p.add_argument("--split-rows", type=str, default="256,1024,4096,8192")
    p.add_argument("--skip-split-skew", action="store_true")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--capture-xprof", action="store_true")
    p.add_argument("--xprof-steps", type=int, default=5)
    p.add_argument("--replay-counts-npz", type=str, default="")
    p.add_argument("--layers", type=str, default="16,22,37,50")
    p.add_argument("--placement-json", type=str, default="")
    p.add_argument("--recv-cap", type=int, default=0)
    p.add_argument("--interleave-dp", action="store_true")
    p.add_argument("--dp-size", type=int, default=4)
    p.add_argument("--dry-run-cpu", action="store_true")
    p.add_argument("--cpu-devices", type=int, default=4)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.interleave_dp and not args.replay_counts_npz:
        raise ValueError("--interleave-dp requires --replay-counts-npz")
    if args.num_processes > 1:
        if not args.coordinator_addr:
            raise ValueError("--coordinator-addr is required when --num-processes > 1")
        jax.distributed.initialize(
            coordinator_address=args.coordinator_addr,
            num_processes=args.num_processes,
            process_id=args.process_id,
        )

    use_cpu = bool(args.dry_run_cpu)
    backend = "cpu" if use_cpu else "tpu"
    devs = sorted(jax.devices(backend), key=lambda d: int(d.id))
    ep_size = len(devs)
    if ep_size == 0:
        raise RuntimeError(f"No JAX devices found for backend={backend!r}")
    mesh = Mesh(np.asarray(devs), axis_names=(EP_AXIS_NAME,))

    if use_cpu:
        hidden_size = (
            256 if args.hidden_size == _DEFAULT_HIDDEN_SIZE else args.hidden_size
        )
        num_experts = (
            min(_DEFAULT_NUM_EXPERTS, ep_size * 8)
            if args.num_experts == _DEFAULT_NUM_EXPERTS
            else args.num_experts
        )
        topk = min(args.topk, max(2, ep_size))
        uniform_rows = (
            [16, 32]
            if args.uniform_rows == "256,1024,4096,8192"
            else ([int(x) for x in args.uniform_rows.split(",") if x.strip()])
        )
        skew_rows = 16 if args.skew_rows == 1024 else args.skew_rows
        skew_factors = [float(x) for x in args.skew_factors.split(",") if x.strip()]
        split_rows = (
            [16, 32]
            if args.split_rows == "256,1024,4096,8192"
            else ([int(x) for x in args.split_rows.split(",") if x.strip()])
        )
        steps = min(args.steps, 4)
        warmup = min(args.warmup, 2)
    else:
        hidden_size = args.hidden_size
        num_experts = args.num_experts
        topk = args.topk
        uniform_rows = [int(x) for x in args.uniform_rows.split(",") if x.strip()]
        skew_rows = args.skew_rows
        skew_factors = [float(x) for x in args.skew_factors.split(",") if x.strip()]
        split_rows = [int(x) for x in args.split_rows.split(",") if x.strip()]
        steps = args.steps
        warmup = args.warmup

    if not args.out_dir.startswith("gs://"):
        os.makedirs(args.out_dir, exist_ok=True)
    if jax.process_count() > 1:
        multihost_utils.sync_global_devices("init")

    xprof_root: str | None = None
    if args.capture_xprof and not use_cpu:
        xp_dir_candidate = os.path.join(args.out_dir, "xprof")
        if not xp_dir_candidate.startswith("gs://"):
            os.makedirs(xp_dir_candidate, exist_ok=True)
        xprof_root = xp_dir_candidate

    results: list[dict[str, Any]] = []
    if args.replay_counts_npz:
        counts_by_expert, npz_rank_order = _load_replay_counts(args.replay_counts_npz)
        if counts_by_expert.shape[1] != ep_size:
            raise ValueError(
                f"Replay npz ep_size={counts_by_expert.shape[1]} != mesh {ep_size}"
            )
        num_experts = int(counts_by_expert.shape[2])
        if num_experts % ep_size != 0:
            raise ValueError(
                f"num_experts={num_experts} must be divisible by ep_size={ep_size}"
            )
        if npz_rank_order is not None and len(npz_rank_order) == ep_size:
            mesh_rank_order = npz_rank_order
        elif not use_cpu:
            from vllm_torchtpu.distributed.ep_mesh import ep_rank_order

            detected_order = ep_rank_order()
            mesh_rank_order = (
                detected_order if detected_order is not None else tuple(range(ep_size))
            )
        else:
            mesh_rank_order = tuple(range(ep_size))

        placement = (
            json.loads(_read_uri_bytes(args.placement_json).decode("utf-8"))
            if args.placement_json
            else None
        )
        placement_tag = (
            os.path.splitext(os.path.basename(args.placement_json))[0]
            if args.placement_json
            else "base"
        )
        replay_layers = [int(x) for x in args.layers.split(",") if x.strip()]
        rows_floor = 0 if use_cpu else 1024
        _log(
            f"[init-replay] backend={backend} ep_size={ep_size} hidden={hidden_size} "
            f"experts={num_experts} layers={replay_layers} placement={placement_tag} "
            f"interleave_dp={args.interleave_dp} dp_size={args.dp_size} "
            f"warmup={warmup} steps={steps} processes={jax.process_count()}"
        )
        for layer_idx in replay_layers:
            rec = _run_replay_layer(
                mesh,
                layer_idx=layer_idx,
                counts_by_expert_layer=counts_by_expert[layer_idx],
                placement=placement,
                placement_tag=placement_tag,
                ep_size=ep_size,
                num_experts=num_experts,
                hidden_size=hidden_size,
                mesh_rank_order=mesh_rank_order,
                rows_per_sender_floor=rows_floor,
                recv_cap_override=args.recv_cap,
                warmup=warmup,
                steps=steps,
                use_cpu_ref=use_cpu,
                xprof_dir=xprof_root,
                xprof_steps=args.xprof_steps,
                interleave_dp=bool(args.interleave_dp),
                dp_size=args.dp_size,
                topk=topk,
            )
            results.append(rec)
    else:
        if num_experts % ep_size != 0:
            raise ValueError(
                f"num_experts={num_experts} must be divisible by ep_size={ep_size}"
            )
        slot_map = build_expert_to_slot_map(ep_size, num_experts, None)
        cases = _build_default_cases(
            uniform_rows=uniform_rows,
            skew_rows=skew_rows,
            skew_factors=skew_factors,
            split_rows=split_rows,
            include_split_skew=not args.skip_split_skew,
        )
        _log(
            f"[init] backend={backend} ep_size={ep_size} hidden={hidden_size} "
            f"experts={num_experts} topk={topk} cases={len(cases)} "
            f"warmup={warmup} steps={steps} processes={jax.process_count()}"
        )
        for case in cases:
            xp_dir = (
                xprof_root
                if (xprof_root is not None and case.rows_per_sender == skew_rows)
                else None
            )
            rec = _run_case(
                mesh,
                case,
                ep_size=ep_size,
                num_experts=num_experts,
                topk=topk,
                hidden_size=hidden_size,
                slot_map=slot_map,
                warmup=warmup,
                steps=steps,
                use_cpu_ref=use_cpu,
                xprof_dir=xp_dir,
                xprof_steps=args.xprof_steps,
            )
            results.append(rec)

    if jax.process_index() == 0:
        out_path = os.path.join(args.out_dir, "ep_a2a_results.json")
        payload = {
            "status": "OK",
            "backend": backend,
            "ep_size": ep_size,
            "hidden_size": hidden_size,
            "num_experts": num_experts,
            "topk": topk,
            "warmup": warmup,
            "steps": steps,
            "results": results,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        _log(f"[done] wrote {out_path}")

    if jax.process_count() > 1:
        multihost_utils.sync_global_devices("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

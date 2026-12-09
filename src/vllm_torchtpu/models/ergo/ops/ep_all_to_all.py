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
"""All-to-All EP dispatch/combine custom op for ErgoMoE on TPU."""

import functools
from collections.abc import Callable, Sequence
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.sharding import PartitionSpec
from torch_tpu._internal.pallas import jax_op

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    ep_rank_order,
)
from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    Dimensions,
    InputConfigs,
    TileSizes,
    calculate_tiling,
    get_packing_factor,
)
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ERGO_EP_A2A_OP_NAME = "pallas::ergo_ep_all_to_all"
_PREFIX_FAST_TILE_M = 64
_PREFIX_TILE_M = 128
# Below this capacity (e.g. T=16 where m=512), lax.switch over (64, 128, full)
# avoids lax.fori_loop overhead while halving active tile work at c=1..16.
_PREFIX_MIN_ROWS = 512
# Tiered bucket policy for quantized GMM on TPU:
# - m <= 1024 (T<=32 on EP32): static tm=64 (at HBM SOL, zero reload risk).
# - 1024 < m <= 4096 (T=64/128): per-layer lax.cond(max(group_sizes) <= 64,
#   tm=64, tm=128) so unskewed layers get spill-free tm=64 while hot-expert
#   layers keep 128-row headroom without multi-tile weight reloads.
# - m > 4096 (prefill) or BF16: keep default calculate_tiling (tm=256).
_SMALL_GMM_MAX_ROWS = 1024
_MID_GMM_MAX_ROWS = 4096
# XLA:TPU ragged_all_to_all splits trailing dim > 4096 into (2, hidden // 2) with
# T(2,128). Convert dispatch (M, 2, hidden // 2) -> (M, hidden) and combine norm
# (M, hidden) -> (M, 2, hidden // 2) only over active prefix tiles (64 rows at
# m <= _PREFIX_MIN_ROWS, 128 rows above) so XLA skips full-capacity copies.
_RAGGED_A2A_CHUNK_COLS = 4096
# Keep dispatch/combine gathers at <=16 MiB (1024 x 8192 x 2 B) so XLA keeps
# them on TC/VPU instead of contending on SparseCore alongside ragged_all_to_all.
_GATHER_CHUNK_ROWS = 1024
# Dynamic receive capacity tiers selected from global max_recv for large
# buckets (full_cap > _MID_GMM_MAX_ROWS), avoiding 1 GiB+ HBM transfers when
# live rows per core are small (e.g. steady-state single-prompt prefill).
_RECV_CAPACITY_TIERS = (512, 1024, 4096, 8192)
_DP_INTERLEAVE_MIN_T_SHARD = 8
_OPS: dict[tuple[Any, ...], Callable[..., torch.Tensor]] = {}
_RANK_BUFFERS: dict[tuple[int, str], torch.Tensor] = {}


def build_dp_peer_groups(
    ep_size: int,
    dp_size: int,
    mesh_rank_order: tuple[int, ...] | None,
) -> tuple[tuple[int, ...], ...]:
    """Return mesh-index peer groups pairing matching TP ranks across DP."""
    if dp_size <= 1 or ep_size <= 0 or ep_size % dp_size != 0:
        raise ValueError(
            f"dp_size ({dp_size}) must be > 1 and divide ep_size ({ep_size})"
        )
    tp_size = ep_size // dp_size
    order = tuple(range(ep_size)) if mesh_rank_order is None else tuple(mesh_rank_order)
    if tuple(sorted(order)) != tuple(range(ep_size)):
        raise ValueError(f"EP rank order must permute range({ep_size}); got {order}")
    ep_to_mesh = [0] * ep_size
    for mesh_idx, ep_r in enumerate(order):
        ep_to_mesh[ep_r] = mesh_idx
    return tuple(
        tuple(ep_to_mesh[dp * tp_size + tp] for dp in range(dp_size))
        for tp in range(tp_size)
    )


def _dp_all_to_all(
    arr: jax.Array,
    *,
    axis_name: str,
    dp_groups: tuple[tuple[int, ...], ...],
) -> jax.Array:
    """Self-inverse DP-axis ``all_to_all`` interleaving tokens across peers."""
    return lax.all_to_all(
        arr,
        axis_name=axis_name,
        split_axis=0,
        concat_axis=0,
        axis_index_groups=dp_groups,
        tiled=True,
    )


def _resolve_dp_world_size() -> int:
    try:
        from vllm.distributed.parallel_state import get_dp_group

        dp_group = get_dp_group()
        return int(dp_group.world_size) if dp_group is not None else 1
    except (AssertionError, AttributeError, ImportError, RuntimeError):
        return 1


def build_expert_to_slot_map(
    ep_size: int,
    num_experts: int,
    mesh_rank_order: tuple[int, ...] | None,
    logical_expert_to_slot: Sequence[int] | None = None,
    *,
    num_slots: int | None = None,
) -> tuple[int, ...]:
    """Map global expert id ``g`` to ``mesh_idx * e_local + local_e``.

    When ``ep_mesh`` is ordered by ascending TPU device id, mesh position ``m``
    holds the experts of EP rank ``mesh_rank_order[m]``. When
    ``logical_expert_to_slot`` is provided, ``g`` first maps to logical slot
    ``s = logical_expert_to_slot[g]`` (with rank ``s // e_local`` and local
    slot ``s % e_local``), then composes with ``mesh_rank_order``.
    """
    effective_slots = num_experts if num_slots is None else num_slots
    if (
        ep_size <= 0
        or num_experts <= 0
        or effective_slots < num_experts
        or effective_slots % ep_size != 0
    ):
        raise ValueError(
            f"num_slots ({effective_slots}) must be >= num_experts ({num_experts}) "
            f"and divisible by ep_size ({ep_size})"
        )
    e_local = effective_slots // ep_size
    order = tuple(range(ep_size)) if mesh_rank_order is None else tuple(mesh_rank_order)
    if tuple(sorted(order)) != tuple(range(ep_size)):
        raise ValueError(f"EP rank order must permute range({ep_size}); got {order}")
    if logical_expert_to_slot is None:
        if effective_slots != num_experts:
            raise ValueError(
                "num_slots != num_experts requires explicit logical_expert_to_slot"
            )
        logical_slots = tuple(range(num_experts))
    else:
        logical_slots = tuple(int(s) for s in logical_expert_to_slot)
        if len(logical_slots) != num_experts:
            raise ValueError(
                f"logical_expert_to_slot length ({len(logical_slots)}) "
                f"must equal {num_experts}"
            )
        if num_slots is None:
            if sorted(logical_slots) != list(range(num_experts)):
                raise ValueError(
                    f"logical_expert_to_slot must permute range({num_experts})"
                )
        elif any(not (0 <= s < effective_slots) for s in logical_slots):
            raise ValueError(
                f"logical_expert_to_slot entries must be in [0, {effective_slots})"
            )
    ep_to_mesh = [0] * ep_size
    for mesh_idx, ep_r in enumerate(order):
        ep_to_mesh[ep_r] = mesh_idx
    return tuple(
        ep_to_mesh[s // e_local] * e_local + (s % e_local) for s in logical_slots
    )


def compute_a2a_routing_tables(
    topk_ids: jax.Array,
    slot_map: jax.Array,
    ep_size: int,
    num_experts: int,
    axis_name: str,
    *,
    num_slots: int | None = None,
    topk: int | None = None,
    me: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sort local routes by destination slot and gather global send/recv tables."""
    effective_slots = num_experts if num_slots is None else num_slots
    flat_ids = topk_ids.reshape(-1)
    n_routes = flat_ids.shape[0]
    valid_flat = (flat_ids >= 0) & (flat_ids < num_experts)
    clipped_ids = jnp.clip(flat_ids, 0, num_experts - 1)
    if slot_map.ndim == 2 and slot_map.shape[0] > 1:
        num_copies = slot_map.shape[0]
        k_eff = topk_ids.shape[1] if topk is None else topk
        route_idx = jnp.arange(n_routes, dtype=jnp.int32)
        parity = (
            ((route_idx // k_eff) + (route_idx % k_eff)) & 1
            if num_copies == 2
            else ((route_idx // k_eff) + (route_idx % k_eff)) % num_copies
        )
        flat_slots = jnp.where(
            valid_flat, slot_map[parity, clipped_ids], effective_slots
        )
    else:
        slot_1d = slot_map.reshape((num_experts,))
        flat_slots = jnp.where(valid_flat, slot_1d[clipped_ids], effective_slots)
    slot_counts = (
        flat_slots[:, None] == jnp.arange(effective_slots, dtype=jnp.int32)[None, :]
    ).sum(axis=0, dtype=jnp.int32)

    # Use 2D ragged_all_to_all instead of all_gather so ep_counts always lowers
    # to async SparseCore comms (unaffected by the SC all_gather offload floor),
    # letting XLA LHS overlap argsort/gather/send_buf with the collective wait.
    rank_idx = lax.axis_index(axis_name) if me is None else me
    ones = jnp.ones((ep_size,), dtype=jnp.int32)
    all_counts = lax.ragged_all_to_all(
        slot_counts[None, :],
        jnp.empty((ep_size, effective_slots), dtype=jnp.int32),
        jnp.zeros((ep_size,), dtype=jnp.int32),
        ones,
        jnp.full((ep_size,), rank_idx, dtype=jnp.int32),
        ones,
        axis_name=axis_name,
    )

    perm = jnp.argsort(flat_slots, stable=True)
    inv_perm = jnp.empty_like(perm).at[perm].set(jnp.arange(n_routes, dtype=jnp.int32))
    all_send_offsets = jnp.cumsum(all_counts, axis=1, dtype=jnp.int32) - all_counts

    e_local = effective_slots // ep_size
    counts_by_dst_e_src = jnp.transpose(
        all_counts.reshape((ep_size, ep_size, e_local)), (1, 2, 0)
    )
    flat_dst = counts_by_dst_e_src.reshape((ep_size, e_local * ep_size))
    dst_offsets_by_dst_e_src = (
        jnp.cumsum(flat_dst, axis=1, dtype=jnp.int32) - flat_dst
    ).reshape((ep_size, e_local, ep_size))

    return (
        perm,
        inv_perm,
        valid_flat.reshape(topk_ids.shape),
        all_counts,
        all_send_offsets,
        dst_offsets_by_dst_e_src,
    )


def _retile_tile_step(
    tile_idx: jax.Array,
    dst: jax.Array,
    *,
    src: jax.Array,
    cols: int,
    tile_m: int = _PREFIX_TILE_M,
) -> jax.Array:
    start = tile_idx * tile_m
    tile = lax.dynamic_slice(src, (start, 0, 0), (tile_m, 2, cols // 2))
    return lax.dynamic_update_slice(dst, tile.reshape((tile_m, cols)), (start, 0))


def _retile_full(recv_buf: jax.Array, *, cols: int) -> jax.Array:
    return recv_buf.reshape((recv_buf.shape[0], cols))


@jax.jit
def _retile_dispatch_prefix(recv_buf: jax.Array, valid_count: jax.Array) -> jax.Array:
    """Convert 3D dispatch ``(m, 2, cols // 2)`` -> ``(m, cols)`` on active tiles."""
    if recv_buf.ndim == 2:
        return recv_buf
    m = recv_buf.shape[0]
    cols = recv_buf.shape[1] * recv_buf.shape[2]
    tile_m = _PREFIX_FAST_TILE_M if m <= _PREFIX_MIN_ROWS else _PREFIX_TILE_M
    if m <= _PREFIX_TILE_M or m % tile_m != 0:
        return _retile_full(recv_buf, cols=cols)
    num_tiles = (valid_count + (tile_m - 1)) // tile_m
    dst = jnp.empty((m, cols), dtype=recv_buf.dtype)
    return lax.fori_loop(
        0,
        num_tiles,
        functools.partial(_retile_tile_step, src=recv_buf, cols=cols, tile_m=tile_m),
        dst,
    )


def _small_batch_branch_idx(valid_count: jax.Array) -> jax.Array:
    """Map ``valid_count`` at ``m <= _PREFIX_MIN_ROWS`` to 64 / 128 / full branch."""
    return jnp.where(
        valid_count <= _PREFIX_FAST_TILE_M,
        jnp.int32(0),
        jnp.where(valid_count <= _PREFIX_TILE_M, jnp.int32(1), jnp.int32(2)),
    )


def _relu2_tile_step(
    tile_idx: jax.Array, buf: jax.Array, *, cols: int, tile_m: int = _PREFIX_TILE_M
) -> jax.Array:
    start = tile_idx * tile_m
    tile = lax.dynamic_slice(buf, (start, 0), (tile_m, cols))
    act = jnp.square(jax.nn.relu(tile.astype(jnp.float32))).astype(buf.dtype)
    return lax.dynamic_update_slice(buf, act, (start, 0))


def _relu2_full(x: jax.Array) -> jax.Array:
    return jnp.square(jax.nn.relu(x.astype(jnp.float32))).astype(x.dtype)


def _relu2_single_tile(x: jax.Array, *, cols: int, tile_m: int) -> jax.Array:
    return _relu2_tile_step(jnp.int32(0), x, cols=cols, tile_m=tile_m)


@jax.jit
def _apply_relu2_prefix(x: jax.Array, valid_count: jax.Array) -> jax.Array:
    """Apply ``relu(x) ** 2`` only over the valid ``[0:valid_count)`` prefix."""
    m, cols = x.shape
    if m <= _PREFIX_TILE_M or m % _PREFIX_TILE_M != 0:
        return _relu2_full(x)
    if m <= _PREFIX_MIN_ROWS:
        return lax.switch(
            _small_batch_branch_idx(valid_count),
            [
                functools.partial(
                    _relu2_single_tile, cols=cols, tile_m=_PREFIX_FAST_TILE_M
                ),
                functools.partial(_relu2_single_tile, cols=cols, tile_m=_PREFIX_TILE_M),
                _relu2_full,
            ],
            x,
        )
    num_tiles = (valid_count + (_PREFIX_TILE_M - 1)) // _PREFIX_TILE_M
    return lax.fori_loop(
        0, num_tiles, functools.partial(_relu2_tile_step, cols=cols), x
    )


def _norm_prefix_rows(
    rows: jax.Array,
    row_offset: jax.Array | int,
    valid_count: jax.Array,
    ends: jax.Array | None,
    expert_output_scale: jax.Array,
    e_local: int,
    *,
    eps: float,
    out_dtype: jnp.dtype,
) -> jax.Array:
    row_idx = row_offset + jnp.arange(rows.shape[0], dtype=jnp.int32)
    is_valid = row_idx < valid_count
    rows_f32 = jnp.where(is_valid[:, None], rows, 0).astype(jnp.float32)
    inv_rms = lax.rsqrt(jnp.mean(jnp.square(rows_f32), axis=-1, keepdims=True) + eps)
    if e_local == 1:
        scales = expert_output_scale[0][None, :].astype(jnp.float32)
    else:
        assert ends is not None
        local_exp = jnp.minimum(
            (row_idx[:, None] >= ends[None, :]).sum(axis=1), e_local - 1
        )
        scales = expert_output_scale[local_exp].astype(jnp.float32)
    return (rows_f32 * inv_rms * scales).astype(out_dtype)


def _norm_tile_step(
    tile_idx: jax.Array,
    dst_buf: jax.Array,
    *,
    src: jax.Array,
    valid_count: jax.Array,
    ends: jax.Array | None,
    expert_output_scale: jax.Array,
    e_local: int,
    scale_hidden: int,
    eps: float,
    out_dtype: jnp.dtype,
    tile_m: int = _PREFIX_TILE_M,
) -> jax.Array:
    start = tile_idx * tile_m
    tile = lax.dynamic_slice(src, (start, 0), (tile_m, scale_hidden))
    normed_tile = _norm_prefix_rows(
        tile,
        start,
        valid_count,
        ends,
        expert_output_scale,
        e_local,
        eps=eps,
        out_dtype=out_dtype,
    )
    if dst_buf.ndim == 3:
        split_tile = normed_tile.reshape((tile_m, 2, scale_hidden // 2))
        return lax.dynamic_update_slice(dst_buf, split_tile, (start, 0, 0))
    return lax.dynamic_update_slice(dst_buf, normed_tile, (start, 0))


def _norm_single_tile_branch(
    operands: tuple[jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array],
    *,
    e_local: int,
    scale_hidden: int,
    eps: float,
    out_dtype: jnp.dtype,
    tile_m: int,
) -> jax.Array:
    dst_buf, gmm2_res, valid_count, ends, expert_output_scale = operands
    return _norm_tile_step(
        jnp.int32(0),
        dst_buf,
        src=gmm2_res,
        valid_count=valid_count,
        ends=ends,
        expert_output_scale=expert_output_scale,
        e_local=e_local,
        scale_hidden=scale_hidden,
        eps=eps,
        out_dtype=out_dtype,
        tile_m=tile_m,
    )


def _norm_full_branch(
    operands: tuple[
        jax.Array | None, jax.Array, jax.Array, jax.Array | None, jax.Array
    ],
    *,
    m: int,
    e_local: int,
    scale_hidden: int,
    split_combine: bool,
    eps: float,
    out_dtype: jnp.dtype,
) -> jax.Array:
    _, gmm2_res, valid_count, ends, expert_output_scale = operands
    out = _norm_prefix_rows(
        gmm2_res[:, :scale_hidden],
        0,
        valid_count,
        ends,
        expert_output_scale,
        e_local,
        eps=eps,
        out_dtype=out_dtype,
    )
    if split_combine:
        return out.reshape((m, 2, scale_hidden // 2))
    return out


@functools.partial(jax.jit, static_argnames=("eps", "out_dtype", "combine_chunk_cols"))
def _apply_expert_output_norm(
    gmm2_res: jax.Array,
    group_sizes: jax.Array,
    expert_output_scale: jax.Array,
    *,
    eps: float,
    out_dtype: jnp.dtype,
    combine_chunk_cols: int | None = None,
) -> jax.Array:
    """Compact FP32 RMSNorm + per-expert scale over ``[0:valid_count)``."""
    e_local, scale_hidden = expert_output_scale.shape
    m, cols = gmm2_res.shape
    chunk_cols = (
        _RAGGED_A2A_CHUNK_COLS if combine_chunk_cols is None else combine_chunk_cols
    )
    split_combine = scale_hidden == cols and cols > chunk_cols and cols % 2 == 0
    valid_count = group_sizes.sum(dtype=jnp.int32)
    ends = jnp.cumsum(group_sizes, dtype=jnp.int32) if e_local > 1 else None
    if scale_hidden != cols or m <= _PREFIX_TILE_M or m % _PREFIX_TILE_M != 0:
        return _norm_full_branch(
            (None, gmm2_res, valid_count, ends, expert_output_scale),
            m=m,
            e_local=e_local,
            scale_hidden=scale_hidden,
            split_combine=split_combine,
            eps=eps,
            out_dtype=out_dtype,
        )
    # Allocate split_combine output buffer outside lax.switch so XLA keeps it
    # in HBM S(0) for downstream ragged_all_to_all instead of promoting the
    # conditional output to VMEM S(1) and inserting a full-buffer S(1)->HBM copy.
    dst_buf = (
        jnp.empty((m, 2, scale_hidden // 2), dtype=out_dtype)
        if split_combine
        else gmm2_res
    )
    if m <= _PREFIX_MIN_ROWS:
        tile_kw = dict(
            e_local=e_local,
            scale_hidden=scale_hidden,
            eps=eps,
            out_dtype=out_dtype,
        )
        return lax.switch(
            _small_batch_branch_idx(valid_count),
            [
                functools.partial(
                    _norm_single_tile_branch, tile_m=_PREFIX_FAST_TILE_M, **tile_kw
                ),
                functools.partial(
                    _norm_single_tile_branch, tile_m=_PREFIX_TILE_M, **tile_kw
                ),
                functools.partial(
                    _norm_full_branch,
                    m=m,
                    e_local=e_local,
                    scale_hidden=scale_hidden,
                    split_combine=split_combine,
                    eps=eps,
                    out_dtype=out_dtype,
                ),
            ],
            (dst_buf, gmm2_res, valid_count, ends, expert_output_scale),
        )
    num_tiles = (valid_count + (_PREFIX_TILE_M - 1)) // _PREFIX_TILE_M
    step = functools.partial(
        _norm_tile_step,
        src=gmm2_res,
        valid_count=valid_count,
        ends=ends,
        expert_output_scale=expert_output_scale,
        e_local=e_local,
        scale_hidden=scale_hidden,
        eps=eps,
        out_dtype=out_dtype,
    )
    return lax.fori_loop(0, num_tiles, step, dst_buf)


def _capped_bucket_tiling(
    dims: Dimensions,
    lhs_cfgs: InputConfigs,
    rhs_cfgs: InputConfigs,
    vmem_limit_bytes: int,
    fuse_act: str | None = None,
    *,
    max_buckets: int,
) -> TileSizes:
    """Cap ``calculate_tiling`` bucket count to bound VMEM spills and reloads."""
    base = calculate_tiling(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act)
    if base.bucket_base is not None:
        return TileSizes(
            tile_m=min(base.tile_m, max_buckets * base.bucket_base),
            tile_k=base.tile_k,
            tile_n=base.tile_n,
            bucket_base=base.bucket_base,
        )
    return base


_small_m_mx_tiling = functools.partial(_capped_bucket_tiling, max_buckets=1)
_mid_m_mx_tiling = functools.partial(_capped_bucket_tiling, max_buckets=2)

_GmmPairOperands = tuple[
    jax.Array,
    jax.Array,
    jax.Array | None,
    jax.Array,
    jax.Array | None,
    jax.Array,
    jax.Array,
    jax.Array,
]


def _run_moe_gmm_pair(
    operands: _GmmPairOperands,
    *,
    out_dtype: jnp.dtype,
    rhs_quant_dtype: jnp.dtype | None,
    tile_info: Any = None,
) -> jax.Array:
    """Execute GMM1 -> prefix ReLU^2 -> GMM2 with an optional tiling policy."""
    (
        gmm1_in,
        w1,
        w1_scale,
        w2,
        w2_scale,
        group_sizes,
        group_offset,
        valid_count,
    ) = operands
    tile_kw = {"tile_info": tile_info} if tile_info is not None else {}
    gmm1_res = fused_moe_gmm.gmm_wrapper(
        gmm1_in,
        w1,
        w1_scale,
        None,
        group_sizes,
        group_offset,
        zero_initialize=False,
        preferred_element_type=out_dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        **tile_kw,
    )
    gmm1_act = _apply_relu2_prefix(gmm1_res, valid_count)
    return fused_moe_gmm.gmm_wrapper(
        gmm1_act,
        w2,
        w2_scale,
        None,
        group_sizes,
        group_offset,
        zero_initialize=False,
        preferred_element_type=out_dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        **tile_kw,
    )


def _run_moe_gmm_ffn(
    operands: _GmmPairOperands,
    *,
    recv_capacity: int,
    out_dtype: jnp.dtype,
    rhs_quant_dtype: jnp.dtype | None,
) -> jax.Array:
    """Dispatch tiered MXFP4 tiling across small, dynamic mid-M, and large batches."""
    if rhs_quant_dtype is not None and recv_capacity <= _SMALL_GMM_MAX_ROWS:
        return _run_moe_gmm_pair(
            operands,
            out_dtype=out_dtype,
            rhs_quant_dtype=rhs_quant_dtype,
            tile_info=_small_m_mx_tiling,
        )
    if rhs_quant_dtype is not None and recv_capacity <= _MID_GMM_MAX_ROWS:
        group_sizes = operands[5]
        branch_kw = dict(out_dtype=out_dtype, rhs_quant_dtype=rhs_quant_dtype)
        return lax.cond(
            jnp.max(group_sizes) <= _PREFIX_FAST_TILE_M,
            functools.partial(
                _run_moe_gmm_pair, tile_info=_small_m_mx_tiling, **branch_kw
            ),
            functools.partial(
                _run_moe_gmm_pair, tile_info=_mid_m_mx_tiling, **branch_kw
            ),
            operands,
        )
    return _run_moe_gmm_pair(
        operands,
        out_dtype=out_dtype,
        rhs_quant_dtype=rhs_quant_dtype,
        tile_info=None,
    )


def _gather_rows_chunked(src: jax.Array, indices: jax.Array) -> jax.Array:
    """Gather rows in ``_GATHER_CHUNK_ROWS`` slices to avoid SC gather offload."""
    n = indices.shape[0]
    if n <= _GATHER_CHUNK_ROWS:
        return src[indices]
    return jnp.concatenate(
        [
            src[indices[s : min(s + _GATHER_CHUNK_ROWS, n)]]
            for s in range(0, n, _GATHER_CHUNK_ROWS)
        ],
        axis=0,
    )


def _select_recv_capacity_tiers(full_cap: int, *, min_cap: int) -> tuple[int, ...]:
    """Return ascending receive capacity tiers for large buckets."""
    if full_cap <= _MID_GMM_MAX_ROWS:
        return (full_cap,)
    return tuple(c for c in _RECV_CAPACITY_TIERS if min_cap < c < full_cap) + (
        full_cap,
    )


def _select_tier_branch_idx(max_recv: jax.Array, tiers: tuple[int, ...]) -> jax.Array:
    """Map scalar ``max_recv`` to the smallest tier index ``tiers[i] >= max_recv``."""
    bounds = jnp.asarray(tiers[:-1], dtype=jnp.int32)
    return jnp.sum(max_recv > bounds, dtype=jnp.int32)


def _reduce_combine_outputs(
    combine_out: jax.Array,
    inv_perm: jax.Array,
    valid_2d: jax.Array,
    topk_weights: jax.Array,
    *,
    t_shard: int,
    topk: int,
    hidden_size: int,
    topk_weights_float32: bool,
    out_dtype: jnp.dtype,
) -> jax.Array:
    """Unpermute combined rows in their native shape, weight, and sum in chunks."""
    out_tail = combine_out.shape[1:]
    bcast_tail = (1,) * len(out_tail)
    weight_dtype = jnp.float32 if topk_weights_float32 else out_dtype
    w = jnp.where(valid_2d, topk_weights.astype(weight_dtype), 0)
    n_routes = t_shard * topk
    chunk_tok = max(1, _GATHER_CHUNK_ROWS // topk)
    if n_routes <= _GATHER_CHUNK_ROWS or t_shard <= chunk_tok:
        unpermuted = combine_out[inv_perm].reshape((t_shard, topk, *out_tail))
        valid_mask = valid_2d.reshape((t_shard, topk, *bcast_tail))
        unpermuted = jnp.where(valid_mask, unpermuted, 0)
        summed = (
            (unpermuted * w.reshape((t_shard, topk, *bcast_tail)))
            .sum(axis=1)
            .astype(out_dtype)
        )
        return summed.reshape((t_shard, hidden_size))

    inv_2d = inv_perm.reshape((t_shard, topk))
    chunks = []
    for s in range(0, t_shard, chunk_tok):
        e = min(s + chunk_tok, t_shard)
        rows = e - s
        sub_inv = inv_2d[s:e].reshape((-1,))
        sub_unperm = combine_out[sub_inv].reshape((rows, topk, *out_tail))
        sub_valid = valid_2d[s:e].reshape((rows, topk, *bcast_tail))
        sub_unperm = jnp.where(sub_valid, sub_unperm, 0)
        sub_w = w[s:e].reshape((rows, topk, *bcast_tail))
        chunks.append((sub_unperm * sub_w).sum(axis=1).astype(out_dtype))
    return jnp.concatenate(chunks, axis=0).reshape((t_shard, hidden_size))


def ergo_ep_all_to_all_local(
    x_shard: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    expert_output_scale: jax.Array,
    rank: jax.Array,
    *,
    ep_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    expert_to_slot: tuple[int, ...],
    rhs_quant_dtype: jnp.dtype | None,
    topk_weights_float32: bool,
    expert_output_norm_eps: float,
    axis_name: str = EP_AXIS_NAME,
    slot_map_override: jax.Array | None = None,
    num_slots: int | None = None,
    dp_groups: tuple[tuple[int, ...], ...] | None = None,
    dp_interleave: bool | None = None,
) -> jax.Array:
    """Shard body: dispatch -> local GMM + output norm -> combine -> weighted sum."""
    if activation != "relu2_no_mul":
        raise NotImplementedError(
            f"Ergo EP all-to-all supports relu2_no_mul only, got {activation!r}"
        )
    if dp_interleave is True and dp_groups is None:
        raise ValueError("dp_interleave=True requires explicit dp_groups")
    t_shard, hidden_size = x_shard.shape
    dp_size = len(dp_groups[0]) if dp_groups else 0
    idp_active = bool(dp_groups) if dp_interleave is None else bool(dp_interleave)
    use_dp_interleave = (
        idp_active
        and dp_groups is not None
        and dp_size > 1
        and t_shard > _DP_INTERLEAVE_MIN_T_SHARD
        and t_shard % dp_size == 0
    )
    if use_dp_interleave:
        assert dp_groups is not None
        x_shard = _dp_all_to_all(x_shard, axis_name=axis_name, dp_groups=dp_groups)
        topk_weights = _dp_all_to_all(
            topk_weights, axis_name=axis_name, dp_groups=dp_groups
        )
        topk_ids = _dp_all_to_all(topk_ids, axis_name=axis_name, dp_groups=dp_groups)
    effective_slots = num_experts if num_slots is None else num_slots
    e_local = effective_slots // ep_size
    n_routes = t_shard * topk
    me = rank[0, 0]
    slot_map = (
        slot_map_override.reshape((-1, num_experts))
        if slot_map_override is not None
        else jnp.asarray(expert_to_slot, dtype=jnp.int32)
    )

    (
        perm,
        inv_perm,
        valid_2d,
        all_counts,
        all_send_offsets,
        dst_offsets_by_dst_e_src,
    ) = compute_a2a_routing_tables(
        topk_ids,
        slot_map,
        ep_size,
        num_experts,
        axis_name,
        num_slots=effective_slots,
        topk=topk,
        me=me,
    )

    input_offsets_1 = lax.dynamic_slice(
        all_send_offsets, (me, 0), (1, effective_slots)
    ).reshape((effective_slots,))
    send_sizes_1 = lax.dynamic_slice(all_counts, (me, 0), (1, effective_slots)).reshape(
        (effective_slots,)
    )
    output_offsets_1 = lax.dynamic_slice(
        dst_offsets_by_dst_e_src, (0, 0, me), (ep_size, e_local, 1)
    ).reshape((effective_slots,))
    recv_sizes_1 = lax.dynamic_slice(
        all_counts, (0, me * e_local), (ep_size, e_local)
    ).reshape((effective_slots,))

    # Distinct top-k experts per token (and at most one copy per rank) bound any
    # rank's received rows to global_tokens * min(topk, e_local) without dropping.
    full_recv_capacity = ep_size * t_shard * min(topk, e_local)
    split_dispatch = (
        full_recv_capacity > _PREFIX_TILE_M
        and hidden_size > _RAGGED_A2A_CHUNK_COLS
        and hidden_size % 2 == 0
    )
    # Compute token index directly from sorted route index:
    # pair_tok[perm] == perm // topk, avoiding a gather on SC.
    tok_idx = perm // topk
    dispatch_src = (
        x_shard.reshape((t_shard, 2, hidden_size // 2)) if split_dispatch else x_shard
    )
    dispatch_buf = _gather_rows_chunked(dispatch_src, tok_idx)

    if w1_scale is not None and w1_scale.ndim == 3:
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if w2_scale is not None and w2_scale.ndim == 3:
        w2_scale = jnp.expand_dims(w2_scale, 2)
    padded_hidden_size = w1.shape[1] * get_packing_factor(w1.dtype, rhs_quant_dtype)
    group_sizes = lax.dynamic_slice(
        all_counts, (0, me * e_local), (ep_size, e_local)
    ).sum(axis=0, dtype=jnp.int32)
    valid_count = group_sizes.sum(dtype=jnp.int32)
    group_offset = jnp.array([0], dtype=jnp.int32)

    input_offsets_2 = (
        lax.dynamic_slice(dst_offsets_by_dst_e_src, (me, 0, 0), (1, e_local, ep_size))
        .reshape((e_local, ep_size))
        .T.reshape((effective_slots,))
    )
    output_offsets_2 = lax.dynamic_slice(
        all_send_offsets, (0, me * e_local), (ep_size, e_local)
    ).reshape((effective_slots,))

    def run_tier(_unused: None = None, *, tier_cap: int) -> jax.Array:
        recv_buf = lax.ragged_all_to_all(
            dispatch_buf,
            jnp.empty((tier_cap, *dispatch_buf.shape[1:]), dtype=x_shard.dtype),
            input_offsets_1,
            send_sizes_1,
            output_offsets_1,
            recv_sizes_1,
            axis_name=axis_name,
        )
        gmm1_in = _retile_dispatch_prefix(recv_buf, valid_count)
        if padded_hidden_size > hidden_size:
            gmm1_in = jnp.pad(gmm1_in, ((0, 0), (0, padded_hidden_size - hidden_size)))
        gmm2_res = _run_moe_gmm_ffn(
            (
                gmm1_in,
                w1,
                w1_scale,
                w2,
                w2_scale,
                group_sizes,
                group_offset,
                valid_count,
            ),
            recv_capacity=tier_cap,
            out_dtype=x_shard.dtype,
            rhs_quant_dtype=rhs_quant_dtype,
        )
        normed = _apply_expert_output_norm(
            gmm2_res,
            group_sizes,
            expert_output_scale,
            eps=expert_output_norm_eps,
            out_dtype=x_shard.dtype,
            combine_chunk_cols=_RAGGED_A2A_CHUNK_COLS,
        )
        return lax.ragged_all_to_all(
            normed,
            jnp.empty((n_routes, *normed.shape[1:]), dtype=x_shard.dtype),
            input_offsets_2,
            recv_sizes_1,
            output_offsets_2,
            send_sizes_1,
            axis_name=axis_name,
        )

    tiers = _select_recv_capacity_tiers(
        full_recv_capacity, min_cap=_PREFIX_TILE_M if split_dispatch else 0
    )
    if len(tiers) == 1:
        combine_out = run_tier(tier_cap=tiers[0])
    else:
        recv_by_rank = all_counts.reshape((ep_size, ep_size, e_local)).sum(
            axis=(0, 2), dtype=jnp.int32
        )
        max_recv = jnp.max(recv_by_rank)
        branch_idx = _select_tier_branch_idx(max_recv, tiers)
        combine_out = lax.switch(
            branch_idx,
            [functools.partial(run_tier, tier_cap=c) for c in tiers],
            None,
        )

    out_shard = _reduce_combine_outputs(
        combine_out,
        inv_perm,
        valid_2d,
        topk_weights,
        t_shard=t_shard,
        topk=topk,
        hidden_size=hidden_size,
        topk_weights_float32=topk_weights_float32,
        out_dtype=x_shard.dtype,
    )
    if use_dp_interleave:
        assert dp_groups is not None
        out_shard = _dp_all_to_all(out_shard, axis_name=axis_name, dp_groups=dp_groups)
    return out_shard


def ergo_ep_all_to_all(
    x_shard: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    expert_output_scale: jax.Array,
    rank: jax.Array,
    *,
    mesh: Any,
    ep_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    expert_to_slot: tuple[int, ...],
    rhs_quant_dtype: jnp.dtype | None,
    topk_weights_float32: bool,
    expert_output_norm_eps: float,
    axis_name: str = EP_AXIS_NAME,
    slot_map_override: jax.Array | None = None,
    num_slots: int | None = None,
    dp_groups: tuple[tuple[int, ...], ...] | None = None,
    dp_interleave: bool | None = None,
) -> jax.Array:
    """Run ``ergo_ep_all_to_all_local`` under ``jax.shard_map`` over ``mesh``."""
    spec = PartitionSpec(axis_name)
    has_scales = w1_scale is not None and w2_scale is not None
    has_slot_map = slot_map_override is not None
    common_kw = dict(
        ep_size=ep_size,
        num_experts=num_experts,
        topk=topk,
        activation=activation,
        expert_to_slot=expert_to_slot,
        rhs_quant_dtype=rhs_quant_dtype,
        topk_weights_float32=topk_weights_float32,
        expert_output_norm_eps=expert_output_norm_eps,
        axis_name=axis_name,
        num_slots=num_slots,
        dp_groups=dp_groups,
        dp_interleave=dp_interleave,
    )

    base_args: tuple[jax.Array, ...] = (
        (
            x_shard,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
        )
        if has_scales
        else (
            x_shard,
            w1,
            w2,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
        )
    )
    if has_scales:
        assert w1_scale is not None and w2_scale is not None
    args = (
        (*base_args, slot_map_override) if slot_map_override is not None else base_args
    )

    def body(*shard_args: jax.Array) -> jax.Array:
        if has_scales:
            xs, w1_l, w2_l, w1s_l, w2s_l, tw, ti, eos, r = shard_args[:9]
        else:
            xs, w1_l, w2_l, tw, ti, eos, r = shard_args[:7]
            w1s_l = w2s_l = None
        sm_override = shard_args[-1] if has_slot_map else None
        return ergo_ep_all_to_all_local(
            xs,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            tw,
            ti,
            eos,
            r,
            slot_map_override=sm_override,
            **common_kw,
        )

    sm = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(spec,) * len(args),
        out_specs=spec,
        check_vma=False,
    )
    return sm(*args)


def _build_ergo_ep_a2a_op(
    mesh: Any,
    *,
    ep_size: int,
    num_experts: int,
    topk: int,
    activation: str,
    expert_to_slot: tuple[int, ...],
    rhs_quant_dtype: jnp.dtype | None,
    topk_weights_float32: bool,
    expert_output_norm_eps: float,
    has_scales: bool,
    use_slot_map_input: bool = False,
    num_slots: int | None = None,
    slot_map_copies: int = 1,
    dp_groups: tuple[tuple[int, ...], ...] | None = None,
) -> Callable[..., torch.Tensor]:
    effective_slots = num_experts if num_slots is None else num_slots
    copies_key = slot_map_copies if use_slot_map_input else 0
    key = (
        ep_size,
        num_experts,
        effective_slots,
        topk,
        activation,
        expert_to_slot,
        rhs_quant_dtype,
        topk_weights_float32,
        expert_output_norm_eps,
        has_scales,
        use_slot_map_input,
        copies_key,
        dp_groups,
    )
    cached = _OPS.get(key)
    if cached is not None:
        return cached

    name = ERGO_EP_A2A_OP_NAME if not _OPS else f"{ERGO_EP_A2A_OP_NAME}_{len(_OPS)}"
    kw = dict(
        mesh=mesh,
        ep_size=ep_size,
        num_experts=num_experts,
        topk=topk,
        activation=activation,
        expert_to_slot=expert_to_slot,
        rhs_quant_dtype=rhs_quant_dtype,
        topk_weights_float32=topk_weights_float32,
        expert_output_norm_eps=expert_output_norm_eps,
        num_slots=effective_slots,
        dp_groups=dp_groups,
    )

    def run_bf16(
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return ergo_ep_all_to_all(
            x_shard,
            w1,
            w2,
            None,
            None,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
            **kw,
        )

    def run_bf16_slot_map(
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        rank: jax.Array,
        slot_map: jax.Array,
    ) -> jax.Array:
        return ergo_ep_all_to_all(
            x_shard,
            w1,
            w2,
            None,
            None,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
            slot_map_override=slot_map,
            **kw,
        )

    def run_mxfp4(
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return ergo_ep_all_to_all(
            x_shard,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
            **kw,
        )

    def run_mxfp4_slot_map(
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        rank: jax.Array,
        slot_map: jax.Array,
    ) -> jax.Array:
        return ergo_ep_all_to_all(
            x_shard,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_output_scale,
            rank,
            slot_map_override=slot_map,
            **kw,
        )

    spec = PartitionSpec(EP_AXIS_NAME)
    num_inputs = (9 if has_scales else 7) + (1 if use_slot_map_input else 0)
    if has_scales:
        op_fn: Any = run_mxfp4_slot_map if use_slot_map_input else run_mxfp4
    else:
        op_fn = run_bf16_slot_map if use_slot_map_input else run_bf16
    op = jax_op(
        name,
        op_fn,
        mesh=mesh,
        input_partition_specs=cast(Any, (spec,) * num_inputs),
        output_partition_specs=cast(Any, spec),
    )
    op.register_fake(lambda x_shard, *_args, **_kwargs: torch.empty_like(x_shard))
    _OPS[key] = op
    return op


def get_rank_buffer(mesh_index: int, device: torch.device) -> torch.Tensor:
    """Return a cached ``(1, 1)`` int32 tensor holding this rank's EP mesh index."""
    key = (mesh_index, str(device))
    buf = _RANK_BUFFERS.get(key)
    if buf is None:
        buf = torch.tensor([[mesh_index]], dtype=torch.int32, device=device)
        _RANK_BUFFERS[key] = buf
    return buf


def build_slot_map_buffer(
    ep_size: int,
    num_experts: int,
    logical_expert_to_slot: Sequence[int] | Sequence[Sequence[int]],
    device: torch.device,
    *,
    num_slots: int | None = None,
) -> torch.Tensor:
    """Build ``(1, num_experts)`` or ``(1, num_copies, num_experts)`` slot map."""
    order = ep_rank_order()
    if logical_expert_to_slot and isinstance(logical_expert_to_slot[0], Sequence):
        rows = [
            list(
                build_expert_to_slot_map(
                    ep_size,
                    num_experts,
                    order,
                    cast(Sequence[int], row),
                    num_slots=num_slots,
                )
            )
            for row in logical_expert_to_slot
        ]
        return torch.tensor([rows], dtype=torch.int32, device=device)
    slot_map = build_expert_to_slot_map(
        ep_size,
        num_experts,
        order,
        cast(Sequence[int], logical_expert_to_slot),
        num_slots=num_slots,
    )
    return torch.tensor([list(slot_map)], dtype=torch.int32, device=device)


def prebuild_ergo_ep_all_to_all(
    *,
    num_experts: int,
    topk: int,
    activation: str,
    rhs_quant_dtype: jnp.dtype | None,
    topk_weights_float32: bool,
    expert_output_norm_eps: float,
    has_scales: bool,
    device: torch.device,
    use_slot_map_input: bool = False,
    num_slots: int | None = None,
    slot_map_copies: int = 1,
    dp_interleave: bool | None = None,
    dp_size: int | None = None,
) -> tuple[Callable[..., torch.Tensor], torch.Tensor] | None:
    """Resolve ``ep_mesh`` outside compile tracing and build the Ergo A2A op."""
    mesh = build_ep_mesh()
    if mesh is None:
        return None
    ep_size = int(mesh.shape[EP_AXIS_NAME])
    mesh_index = ep_mesh_index()
    assert mesh_index is not None
    order = ep_rank_order()
    expert_to_slot = build_expert_to_slot_map(ep_size, num_experts, order)
    effective_slots = num_experts if num_slots is None else num_slots
    use_idp = (
        bool(envs.VLLM_TPU_ERGO_EP_DP_INTERLEAVE)
        if dp_interleave is None
        else bool(dp_interleave)
    )
    resolved_dp_size = _resolve_dp_world_size() if dp_size is None else int(dp_size)
    dp_groups = (
        build_dp_peer_groups(ep_size, resolved_dp_size, order)
        if (use_idp and resolved_dp_size > 1)
        else None
    )
    op = _build_ergo_ep_a2a_op(
        mesh,
        ep_size=ep_size,
        num_experts=num_experts,
        topk=topk,
        activation=activation,
        expert_to_slot=expert_to_slot,
        rhs_quant_dtype=rhs_quant_dtype,
        topk_weights_float32=topk_weights_float32,
        expert_output_norm_eps=expert_output_norm_eps,
        has_scales=has_scales,
        use_slot_map_input=use_slot_map_input,
        num_slots=effective_slots,
        slot_map_copies=slot_map_copies,
        dp_groups=dp_groups,
    )
    rank_buf = get_rank_buffer(mesh_index, device)
    logger.info_once(
        "Ergo EP all-to-all armed | ep=%d | experts=%d | slots=%d | topk=%d"
        " | mxfp4=%s | slot_map=%s | dp_interleave=%s (dp=%d)",
        ep_size,
        num_experts,
        effective_slots,
        topk,
        has_scales,
        use_slot_map_input,
        dp_groups is not None,
        resolved_dp_size,
    )
    return op, rank_buf

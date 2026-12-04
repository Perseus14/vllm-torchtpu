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
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.sharding import PartitionSpec
from torch_tpu._internal.pallas import jax_op

from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    ep_rank_order,
    ep_token_replica_groups,
)
from vllm_torchtpu.kernels.megablox.gmm_v2 import get_packing_factor
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ERGO_EP_A2A_OP_NAME = "pallas::ergo_ep_all_to_all"
_PREFIX_TILE_M = 128
_OPS: dict[tuple[Any, ...], Callable[..., torch.Tensor]] = {}
_RANK_BUFFERS: dict[tuple[int, str], torch.Tensor] = {}


def build_expert_to_slot_map(
    ep_size: int,
    num_experts: int,
    mesh_rank_order: tuple[int, ...] | None,
) -> tuple[int, ...]:
    """Map global expert id ``g`` to ``mesh_idx * e_local + local_e``.

    When ``ep_mesh`` is ordered by ascending TPU device id, mesh position ``m``
    holds the experts of EP rank ``mesh_rank_order[m]``. Sending to slot
    ``m * e_local + local_e`` delivers rows directly to the mesh index owning
    that expert without remapping expert ids on the receiver.
    """
    if ep_size <= 0 or num_experts <= 0 or num_experts % ep_size != 0:
        raise ValueError(
            f"num_experts ({num_experts}) must be divisible by ep_size ({ep_size})"
        )
    e_local = num_experts // ep_size
    order = tuple(range(ep_size)) if mesh_rank_order is None else tuple(mesh_rank_order)
    if tuple(sorted(order)) != tuple(range(ep_size)):
        raise ValueError(f"EP rank order must permute range({ep_size}); got {order}")
    ep_to_mesh = [0] * ep_size
    for mesh_idx, ep_r in enumerate(order):
        ep_to_mesh[ep_r] = mesh_idx
    return tuple(
        ep_to_mesh[g // e_local] * e_local + (g % e_local) for g in range(num_experts)
    )


def compute_a2a_routing_tables(
    topk_ids: jax.Array,
    slot_map: jax.Array,
    ep_size: int,
    num_experts: int,
    axis_name: str,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sort local routes by destination slot and gather global send/recv tables."""
    flat_ids = topk_ids.reshape(-1)
    n_routes = flat_ids.shape[0]
    valid_flat = (flat_ids >= 0) & (flat_ids < num_experts)
    clipped_ids = jnp.clip(flat_ids, 0, num_experts - 1)
    flat_slots = jnp.where(valid_flat, slot_map[clipped_ids], num_experts)
    slot_counts = (
        jnp.zeros((num_experts + 1,), dtype=jnp.int32)
        .at[flat_slots]
        .add(1)[:num_experts]
    )

    perm = jnp.argsort(flat_slots, stable=True)
    inv_perm = jnp.empty_like(perm).at[perm].set(jnp.arange(n_routes, dtype=jnp.int32))

    all_counts = lax.all_gather(
        slot_counts[None, :], axis_name=axis_name, axis=0, tiled=True
    )
    all_send_offsets = jnp.cumsum(all_counts, axis=1, dtype=jnp.int32) - all_counts

    e_local = num_experts // ep_size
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


def _relu2_tile_step(tile_idx: jax.Array, buf: jax.Array, *, cols: int) -> jax.Array:
    start = tile_idx * _PREFIX_TILE_M
    tile = lax.dynamic_slice(buf, (start, 0), (_PREFIX_TILE_M, cols))
    act = jnp.square(jax.nn.relu(tile.astype(jnp.float32))).astype(buf.dtype)
    return lax.dynamic_update_slice(buf, act, (start, 0))


@jax.jit
def _apply_relu2_prefix(x: jax.Array, valid_count: jax.Array) -> jax.Array:
    """Apply ``relu(x) ** 2`` only over the valid ``[0:valid_count)`` prefix."""
    m, cols = x.shape
    if m <= _PREFIX_TILE_M or m % _PREFIX_TILE_M != 0:
        return jnp.square(jax.nn.relu(x.astype(jnp.float32))).astype(x.dtype)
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
    buf: jax.Array,
    *,
    valid_count: jax.Array,
    ends: jax.Array | None,
    expert_output_scale: jax.Array,
    e_local: int,
    scale_hidden: int,
    eps: float,
    out_dtype: jnp.dtype,
) -> jax.Array:
    start = tile_idx * _PREFIX_TILE_M
    tile = lax.dynamic_slice(buf, (start, 0), (_PREFIX_TILE_M, scale_hidden))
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
    return lax.dynamic_update_slice(buf, normed_tile, (start, 0))


@functools.partial(jax.jit, static_argnames=("eps", "out_dtype"))
def _apply_expert_output_norm(
    gmm2_res: jax.Array,
    group_sizes: jax.Array,
    expert_output_scale: jax.Array,
    *,
    eps: float,
    out_dtype: jnp.dtype,
) -> jax.Array:
    """Compact FP32 RMSNorm + per-expert scale over ``[0:valid_count)``."""
    e_local, scale_hidden = expert_output_scale.shape
    m, cols = gmm2_res.shape
    valid_count = group_sizes.sum(dtype=jnp.int32)
    ends = jnp.cumsum(group_sizes, dtype=jnp.int32) if e_local > 1 else None
    if m <= _PREFIX_TILE_M or m % _PREFIX_TILE_M != 0 or scale_hidden != cols:
        return _norm_prefix_rows(
            gmm2_res[:, :scale_hidden],
            0,
            valid_count,
            ends,
            expert_output_scale,
            e_local,
            eps=eps,
            out_dtype=out_dtype,
        )
    num_tiles = (valid_count + (_PREFIX_TILE_M - 1)) // _PREFIX_TILE_M
    step = functools.partial(
        _norm_tile_step,
        valid_count=valid_count,
        ends=ends,
        expert_output_scale=expert_output_scale,
        e_local=e_local,
        scale_hidden=scale_hidden,
        eps=eps,
        out_dtype=out_dtype,
    )
    return lax.fori_loop(0, num_tiles, step, gmm2_res)


def _compute_shared_expert(
    x_full: jax.Array,
    shared_up_w: jax.Array,
    shared_down_w: jax.Array,
    shared_norm_scale: jax.Array,
    *,
    eps: float,
    axis_name: str,
    tp_replica_groups: tuple[tuple[int, ...], ...] | None,
) -> jax.Array:
    """TP-sharded shared expert (up -> relu2 -> down -> TP psum -> RMSNorm)."""
    up = jnp.matmul(x_full, shared_up_w, preferred_element_type=x_full.dtype)
    act = jnp.square(jax.nn.relu(up))
    partial = jnp.matmul(act, shared_down_w, preferred_element_type=x_full.dtype)
    if tp_replica_groups is not None:
        shared_sum = lax.psum(
            partial, axis_name=axis_name, axis_index_groups=tp_replica_groups
        )
    else:
        shared_sum = partial
    rows_f32 = shared_sum.astype(jnp.float32)
    inv_rms = lax.rsqrt(jnp.mean(jnp.square(rows_f32), axis=-1, keepdims=True) + eps)
    return (rows_f32 * inv_rms * shared_norm_scale[None, :].astype(jnp.float32)).astype(
        x_full.dtype
    )


def ergo_ep_all_to_all_local(
    x_full: jax.Array,
    x_shard: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    expert_output_scale: jax.Array,
    shared_up_w: jax.Array,
    shared_down_w: jax.Array,
    shared_norm_scale: jax.Array,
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
    shared_output_norm_eps: float,
    tp_replica_groups: tuple[tuple[int, ...], ...] | None = None,
    axis_name: str = EP_AXIS_NAME,
) -> jax.Array:
    """Shard body: dispatch -> local GMM + norm + shared expert -> combine."""
    if activation != "relu2_no_mul":
        raise NotImplementedError(
            f"Ergo EP all-to-all supports relu2_no_mul only, got {activation!r}"
        )
    t_shard, hidden_size = x_shard.shape
    e_local = num_experts // ep_size
    n_routes = t_shard * topk
    me = rank[0, 0]
    slot_map = jnp.asarray(expert_to_slot, dtype=jnp.int32)

    # Independent of EP routing/collectives, so XLA LHS can overlap its MXU
    # matmuls and TP psum with the slot_counts all_gather and ragged_all_to_all.
    shared_out = _compute_shared_expert(
        x_full,
        shared_up_w,
        shared_down_w,
        shared_norm_scale,
        eps=shared_output_norm_eps,
        axis_name=axis_name,
        tp_replica_groups=tp_replica_groups,
    )

    (
        perm,
        inv_perm,
        valid_2d,
        all_counts,
        all_send_offsets,
        dst_offsets_by_dst_e_src,
    ) = compute_a2a_routing_tables(topk_ids, slot_map, ep_size, num_experts, axis_name)

    pair_tok = jnp.arange(n_routes, dtype=jnp.int32) // topk
    send_buf = x_shard[pair_tok[perm]]

    input_offsets_1 = lax.dynamic_slice(
        all_send_offsets, (me, 0), (1, num_experts)
    ).reshape((num_experts,))
    send_sizes_1 = lax.dynamic_slice(all_counts, (me, 0), (1, num_experts)).reshape(
        (num_experts,)
    )
    output_offsets_1 = lax.dynamic_slice(
        dst_offsets_by_dst_e_src, (0, 0, me), (ep_size, e_local, 1)
    ).reshape((num_experts,))
    recv_sizes_1 = lax.dynamic_slice(
        all_counts, (0, me * e_local), (ep_size, e_local)
    ).reshape((num_experts,))

    # Distinct top-k experts per token bound any rank's received rows to
    # global_tokens * min(topk, e_local) without dropping tokens.
    recv_capacity = ep_size * t_shard * min(topk, e_local)
    recv_buf = lax.ragged_all_to_all(
        send_buf,
        jnp.empty((recv_capacity, hidden_size), dtype=x_shard.dtype),
        input_offsets_1,
        send_sizes_1,
        output_offsets_1,
        recv_sizes_1,
        axis_name=axis_name,
    )

    if w1_scale is not None and w1_scale.ndim == 3:
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if w2_scale is not None and w2_scale.ndim == 3:
        w2_scale = jnp.expand_dims(w2_scale, 2)
    padded_hidden_size = w1.shape[1] * get_packing_factor(w1.dtype, rhs_quant_dtype)
    if padded_hidden_size > hidden_size:
        gmm1_in = jnp.pad(recv_buf, ((0, 0), (0, padded_hidden_size - hidden_size)))
    else:
        gmm1_in = recv_buf

    group_sizes = lax.dynamic_slice(
        all_counts, (0, me * e_local), (ep_size, e_local)
    ).sum(axis=0, dtype=jnp.int32)
    valid_count = group_sizes.sum(dtype=jnp.int32)
    group_offset = jnp.array([0], dtype=jnp.int32)
    gmm1_res = fused_moe_gmm.gmm_wrapper(
        gmm1_in,
        w1,
        w1_scale,
        None,
        group_sizes,
        group_offset,
        zero_initialize=False,
        preferred_element_type=x_shard.dtype,
        rhs_quant_dtype=rhs_quant_dtype,
    )
    gmm1_act = _apply_relu2_prefix(gmm1_res, valid_count)
    gmm2_res = fused_moe_gmm.gmm_wrapper(
        gmm1_act,
        w2,
        w2_scale,
        None,
        group_sizes,
        group_offset,
        zero_initialize=False,
        preferred_element_type=x_shard.dtype,
        rhs_quant_dtype=rhs_quant_dtype,
    )
    normed = _apply_expert_output_norm(
        gmm2_res,
        group_sizes,
        expert_output_scale,
        eps=expert_output_norm_eps,
        out_dtype=x_shard.dtype,
    )

    input_offsets_2 = (
        lax.dynamic_slice(dst_offsets_by_dst_e_src, (me, 0, 0), (1, e_local, ep_size))
        .reshape((e_local, ep_size))
        .T.reshape((num_experts,))
    )
    output_offsets_2 = lax.dynamic_slice(
        all_send_offsets, (0, me * e_local), (ep_size, e_local)
    ).reshape((num_experts,))
    combine_out = lax.ragged_all_to_all(
        normed,
        jnp.empty((n_routes, hidden_size), dtype=x_shard.dtype),
        input_offsets_2,
        recv_sizes_1,
        output_offsets_2,
        send_sizes_1,
        axis_name=axis_name,
    )

    unpermuted = combine_out[inv_perm].reshape((t_shard, topk, hidden_size))
    unpermuted = jnp.where(valid_2d[:, :, None], unpermuted, 0)
    weight_dtype = jnp.float32 if topk_weights_float32 else x_shard.dtype
    w = jnp.where(valid_2d, topk_weights.astype(weight_dtype), 0)
    routed_shard = (
        (unpermuted * jnp.expand_dims(w, axis=-1)).sum(axis=1).astype(x_shard.dtype)
    )
    if tp_replica_groups is not None:
        routed = lax.all_gather(
            routed_shard,
            axis_name=axis_name,
            axis=0,
            tiled=True,
            axis_index_groups=tp_replica_groups,
        )[: x_full.shape[0]]
    else:
        routed = routed_shard
    return (routed.astype(x_full.dtype) + shared_out).astype(x_full.dtype)


def ergo_ep_all_to_all(
    x_full: jax.Array,
    x_shard: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    expert_output_scale: jax.Array,
    shared_up_w: jax.Array,
    shared_down_w: jax.Array,
    shared_norm_scale: jax.Array,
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
    shared_output_norm_eps: float,
    tp_replica_groups: tuple[tuple[int, ...], ...] | None = None,
    axis_name: str = EP_AXIS_NAME,
) -> jax.Array:
    """Run ``ergo_ep_all_to_all_local`` under ``jax.shard_map`` over ``mesh``."""
    spec = PartitionSpec(axis_name)
    has_scales = w1_scale is not None and w2_scale is not None
    common_kw = dict(
        ep_size=ep_size,
        num_experts=num_experts,
        topk=topk,
        activation=activation,
        expert_to_slot=expert_to_slot,
        rhs_quant_dtype=rhs_quant_dtype,
        topk_weights_float32=topk_weights_float32,
        expert_output_norm_eps=expert_output_norm_eps,
        shared_output_norm_eps=shared_output_norm_eps,
        tp_replica_groups=tp_replica_groups,
        axis_name=axis_name,
    )

    def body_bf16(
        xf: jax.Array,
        xs: jax.Array,
        w1_l: jax.Array,
        w2_l: jax.Array,
        tw: jax.Array,
        ti: jax.Array,
        eos: jax.Array,
        su: jax.Array,
        sd: jax.Array,
        sns: jax.Array,
        r: jax.Array,
    ) -> jax.Array:
        return ergo_ep_all_to_all_local(
            xf,
            xs,
            w1_l,
            w2_l,
            None,
            None,
            tw,
            ti,
            eos,
            su,
            sd,
            sns,
            r,
            **common_kw,
        )

    def body_mxfp4(
        xf: jax.Array,
        xs: jax.Array,
        w1_l: jax.Array,
        w2_l: jax.Array,
        w1s_l: jax.Array,
        w2s_l: jax.Array,
        tw: jax.Array,
        ti: jax.Array,
        eos: jax.Array,
        su: jax.Array,
        sd: jax.Array,
        sns: jax.Array,
        r: jax.Array,
    ) -> jax.Array:
        return ergo_ep_all_to_all_local(
            xf,
            xs,
            w1_l,
            w2_l,
            w1s_l,
            w2s_l,
            tw,
            ti,
            eos,
            su,
            sd,
            sns,
            r,
            **common_kw,
        )

    if has_scales:
        assert w1_scale is not None and w2_scale is not None
        args: tuple[jax.Array, ...] = (
            x_full,
            x_shard,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_output_scale,
            shared_up_w,
            shared_down_w,
            shared_norm_scale,
            rank,
        )
        body = body_mxfp4
    else:
        args = (
            x_full,
            x_shard,
            w1,
            w2,
            topk_weights,
            topk_ids,
            expert_output_scale,
            shared_up_w,
            shared_down_w,
            shared_norm_scale,
            rank,
        )
        body = body_bf16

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
    shared_output_norm_eps: float,
    tp_replica_groups: tuple[tuple[int, ...], ...] | None,
    has_scales: bool,
) -> Callable[..., torch.Tensor]:
    key = (
        ep_size,
        num_experts,
        topk,
        activation,
        expert_to_slot,
        rhs_quant_dtype,
        topk_weights_float32,
        expert_output_norm_eps,
        shared_output_norm_eps,
        tp_replica_groups,
        has_scales,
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
        shared_output_norm_eps=shared_output_norm_eps,
        tp_replica_groups=tp_replica_groups,
    )

    def run_bf16(
        x_full: jax.Array,
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        shared_up_w: jax.Array,
        shared_down_w: jax.Array,
        shared_norm_scale: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return ergo_ep_all_to_all(
            x_full,
            x_shard,
            w1,
            w2,
            None,
            None,
            topk_weights,
            topk_ids,
            expert_output_scale,
            shared_up_w,
            shared_down_w,
            shared_norm_scale,
            rank,
            **kw,
        )

    def run_mxfp4(
        x_full: jax.Array,
        x_shard: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        topk_weights: jax.Array,
        topk_ids: jax.Array,
        expert_output_scale: jax.Array,
        shared_up_w: jax.Array,
        shared_down_w: jax.Array,
        shared_norm_scale: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return ergo_ep_all_to_all(
            x_full,
            x_shard,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_output_scale,
            shared_up_w,
            shared_down_w,
            shared_norm_scale,
            rank,
            **kw,
        )

    spec = PartitionSpec(EP_AXIS_NAME)
    num_inputs = 13 if has_scales else 11
    op = jax_op(
        name,
        run_mxfp4 if has_scales else run_bf16,
        mesh=mesh,
        input_partition_specs=cast(Any, (spec,) * num_inputs),
        output_partition_specs=cast(Any, spec),
    )
    op.register_fake(lambda x_full, *_args, **_kwargs: torch.empty_like(x_full))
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


def prebuild_ergo_ep_all_to_all(
    *,
    num_experts: int,
    topk: int,
    activation: str,
    rhs_quant_dtype: jnp.dtype | None,
    topk_weights_float32: bool,
    expert_output_norm_eps: float,
    shared_output_norm_eps: float | None = None,
    tp_size: int = 1,
    has_scales: bool,
    device: torch.device,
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
    tp_replica_groups = ep_token_replica_groups() if tp_size > 1 else None
    shared_eps = (
        expert_output_norm_eps
        if shared_output_norm_eps is None
        else shared_output_norm_eps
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
        shared_output_norm_eps=shared_eps,
        tp_replica_groups=tp_replica_groups,
        has_scales=has_scales,
    )
    rank_buf = get_rank_buffer(mesh_index, device)
    logger.info_once(
        "Ergo EP all-to-all armed | ep=%d | tp=%d | experts=%d | topk=%d | mxfp4=%s",
        ep_size,
        tp_size,
        num_experts,
        topk,
        has_scales,
    )
    return op, rank_buf

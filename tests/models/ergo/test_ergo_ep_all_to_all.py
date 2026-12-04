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
"""CPU parity and gating tests for Ergo EP All-to-All."""

import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.distributed as dist

import vllm_torchtpu.envs as envs
from tests.models.ergo.test_ergo import (
    _build,
    _checkpoint,
    _load_moe,
    _mxfp4_checkpoint,
    _tiny_config,
)
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed
from vllm_torchtpu.models.ergo import moe as moe_module
from vllm_torchtpu.models.ergo.ops import ep_all_to_all as a2a_ops

_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"


def _moe_checkpoint(config, dtype: torch.dtype, seed: int, quantization: str | None):
    if quantization == "mxfp4":
        ckpt, _ = _mxfp4_checkpoint(config, dtype, seed=seed)
    else:
        ckpt = _checkpoint(config, dtype, seed=seed)
    prefix = "layers.1.feed_forward."
    return {k.removeprefix(prefix): v for k, v in ckpt.items() if k.startswith(prefix)}


def _make_rank_moe(
    monkeypatch,
    config,
    tensors,
    *,
    tp: int,
    dp: int,
    tp_rank: int,
    dp_rank: int,
    quantization: str | None,
):
    from vllm.distributed import parallel_state

    tp_group = SimpleNamespace(world_size=tp, rank_in_group=tp_rank)
    dp_group = SimpleNamespace(world_size=dp, rank_in_group=dp_rank)
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_rank", lambda: tp_rank)
    monkeypatch.setattr(moe_module, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(moe_module, "get_tp_group", lambda: tp_group)

    moe = _build(
        moe_module.ErgoMoE,
        torch.bfloat16,
        config,
        torch.bfloat16,
        "layers.1.feed_forward",
        use_ep=tp * dp > 1,
        quantization=quantization,
    )
    holder = torch.nn.Module()
    holder.layer = torch.nn.Module()
    holder.layer.feed_forward = moe
    _load_moe(holder, tensors)
    return moe, tp_group, dp_group


def _semantic_ragged_all_to_all(
    operand,
    output,
    input_offsets,
    send_sizes,
    output_offsets,
    recv_sizes,
    *,
    axis_name,
    axis_index_groups=None,
):
    """Pure-JAX semantic reference for ``jax.lax.ragged_all_to_all`` on CPU."""
    del recv_sizes
    assert axis_index_groups is None
    axis_size = jax.lax.axis_size(axis_name)
    slices_per_dev = len(input_offsets) // axis_size
    assert len(input_offsets) == axis_size * slices_per_dev

    all_ops = jax.lax.all_gather(operand, axis_name=axis_name, axis=0, tiled=False)
    all_in_off = jax.lax.all_gather(
        input_offsets, axis_name=axis_name, axis=0, tiled=False
    )
    all_send = jax.lax.all_gather(send_sizes, axis_name=axis_name, axis=0, tiled=False)
    all_out_off = jax.lax.all_gather(
        output_offsets, axis_name=axis_name, axis=0, tiled=False
    )

    me = jax.lax.axis_index(axis_name)
    sz = jax.lax.dynamic_slice(
        all_send, (0, me * slices_per_dev), (axis_size, slices_per_dev)
    )
    in_s = jax.lax.dynamic_slice(
        all_in_off, (0, me * slices_per_dev), (axis_size, slices_per_dev)
    )
    out_s = jax.lax.dynamic_slice(
        all_out_off, (0, me * slices_per_dev), (axis_size, slices_per_dev)
    )
    row_offsets = jnp.arange(operand.shape[0], dtype=jnp.int32)

    def body(k, buf):
        src = k // slices_per_dev
        s = k % slices_per_dev
        active = row_offsets < sz[src, s]
        src_rows = jnp.clip(in_s[src, s] + row_offsets, 0, operand.shape[0] - 1)
        dst_rows = jnp.where(active, out_s[src, s] + row_offsets, output.shape[0])
        return buf.at[dst_rows].set(all_ops[src, src_rows], mode="drop")

    return jax.lax.fori_loop(0, axis_size * slices_per_dev, body, output)


def _semantic_gmm_wrapper(
    lhs,
    rhs,
    rhs_scale,
    rhs_bias,
    group_sizes,
    group_offset,
    zero_initialize=False,
    fuse_act=None,
    preferred_element_type=None,
    rhs_quant_dtype=None,
):
    """Pure-JAX grouped matmul matching ``gmm_wrapper`` semantics on CPU."""
    del rhs_bias, group_offset, zero_initialize, fuse_act, rhs_quant_dtype
    if rhs_scale is not None:
        e_local, k_dim, n_dim = rhs.shape
        blocks = rhs_scale.shape[1]
        block_size = k_dim // blocks
        rhs_f = rhs.astype(jnp.float32).reshape(e_local, blocks, block_size, n_dim)
        rhs_f = (rhs_f * rhs_scale.astype(jnp.float32)).reshape(e_local, k_dim, n_dim)
    else:
        rhs_f = rhs.astype(jnp.float32)

    m_rows = lhs.shape[0]
    n_dim = rhs_f.shape[-1]
    out_dtype = preferred_element_type or lhs.dtype
    row_idx = jnp.arange(m_rows, dtype=jnp.int32)
    valid_count = group_sizes.sum(dtype=jnp.int32)
    ends = jnp.cumsum(group_sizes, dtype=jnp.int32)
    e_local = group_sizes.shape[0]
    exp_id = jnp.minimum((row_idx[:, None] >= ends[None, :]).sum(axis=1), e_local - 1)
    selected = rhs_f[exp_id]  # [M, K, N]
    acc = jnp.einsum("mk,mkn->mn", lhs.astype(jnp.float32), selected)
    return jnp.where(row_idx[:, None] < valid_count, acc.astype(out_dtype), 0)


def test_env_flag_defaults_false_and_preserves_ag_rs(monkeypatch):
    """Default ``VLLM_TPU_ERGO_EP_ALL_TO_ALL`` is False and leaves ag_rs untouched."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_ALL_TO_ALL", raising=False)
    assert envs.environment_variables["VLLM_TPU_ERGO_EP_ALL_TO_ALL"]() is False

    config = _tiny_config(shared_intermediate_size=24, num_experts=8)
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=11, quantization=None)
    moe, _, dp_group = _make_rank_moe(
        monkeypatch,
        config,
        tensors,
        tp=2,
        dp=2,
        tp_rank=0,
        dp_rank=0,
        quantization=None,
    )
    assert moe.use_ep_all_to_all is False

    # Even on TPU weight post-processing, disabled flag must never build EP mesh.
    called = []
    with (
        patch.object(
            moe_module,
            "prebuild_ergo_ep_all_to_all",
            side_effect=lambda **_kw: called.append(True),
        ),
        patch.object(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", False),
    ):
        # Verify disabled flag leaves EP mesh unbuilt across post-loading.
        moe.experts.process_weights_after_loading()
    assert not called


def test_prebuild_ergo_ep_all_to_all_wires_mesh_and_rank(monkeypatch):
    """``prebuild_ergo_ep_all_to_all`` resolves ep_mesh and caches op by config."""
    fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})
    captured = {}

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        captured["name"] = name
        captured["fn"] = fn
        captured["mesh"] = mesh
        captured["in_specs"] = input_partition_specs
        captured["out_spec"] = output_partition_specs

        class _FakeOp:
            def register_fake(self, fake_fn):
                captured["fake_fn"] = fake_fn

        return _FakeOp()

    monkeypatch.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
    monkeypatch.setattr(a2a_ops, "ep_mesh_index", lambda: 2)
    monkeypatch.setattr(a2a_ops, "ep_rank_order", lambda: (0, 2, 1, 3))
    monkeypatch.setattr(a2a_ops, "ep_token_replica_groups", lambda: ((0, 2), (1, 3)))
    monkeypatch.setattr(a2a_ops, "jax_op", fake_jax_op)
    monkeypatch.setattr(a2a_ops, "_OPS", {})
    monkeypatch.setattr(a2a_ops, "_RANK_BUFFERS", {})

    built = a2a_ops.prebuild_ergo_ep_all_to_all(
        num_experts=16,
        topk=4,
        activation="relu2_no_mul",
        rhs_quant_dtype=None,
        topk_weights_float32=False,
        expert_output_norm_eps=1e-6,
        shared_output_norm_eps=1e-6,
        tp_size=2,
        has_scales=False,
        device=torch.device("cpu"),
    )
    assert built is not None
    op, rank_buf = built
    assert rank_buf.tolist() == [[2]]
    assert captured["mesh"] is fake_mesh
    assert len(captured["in_specs"]) == 11
    fake_out = captured["fake_fn"](torch.empty((3, 32), dtype=torch.bfloat16))
    assert fake_out.shape == (3, 32) and fake_out.dtype == torch.bfloat16

    # Verify permuted slot map routes EP rank 1 (at mesh index 2) to slots [8..11].
    slot_map = a2a_ops.build_expert_to_slot_map(4, 16, (0, 2, 1, 3))
    assert slot_map[4:8] == (8, 9, 10, 11)
    assert slot_map[8:12] == (4, 5, 6, 7)


@pytest.mark.parametrize(
    ("tp", "dp", "num_experts", "tokens", "quantization"),
    [
        (2, 1, 8, 6, None),
        (1, 2, 8, 5, "mxfp4"),
        (2, 2, 16, 7, None),
        (2, 2, 16, 4, "mxfp4"),
        (8, 4, 256, 8, None),
        (4, 8, 256, 3, "mxfp4"),
        (8, 32, 256, 5, None),
        (8, 32, 256, 3, "mxfp4"),
    ],
    ids=[
        "ep2_tp2x1_bf16",
        "ep2_tp1x2_mxfp4",
        "ep4_tp2x2_nondiv_bf16",
        "ep4_tp2x2_mxfp4",
        "ep32_tp8x4_bf16",
        "ep32_tp4x8_smalltok_mxfp4",
        "ep256_tp8x32_bf16",
        "ep256_tp8x32_smalltok_mxfp4",
    ],
)
@torch.inference_mode()
def test_ergo_moe_ep_all_to_all_parity_with_ag_rs(
    monkeypatch,
    tp: int,
    dp: int,
    num_experts: int,
    tokens: int,
    quantization: str | None,
):
    """End-to-end ``ErgoMoE`` A2A path matches ``ag_rs`` across EP=2, 4, 32, 256."""
    hidden = 32
    config = _tiny_config(
        hidden_size=hidden,
        moe_intermediate_size=32,
        shared_intermediate_size=24,
        num_experts=num_experts,
        num_experts_per_tok=8 if num_experts >= 8 else 2,
    )
    tensors = _moe_checkpoint(
        config, torch.bfloat16, seed=201 + tp * 10 + dp, quantization=quantization
    )
    rng = torch.Generator().manual_seed(301 + tokens)
    inputs = torch.randn(dp, tokens, hidden, generator=rng).bfloat16()
    if dp > 1:
        # Exercise idle padded DP rank as in serving.
        inputs[-1] = 0

    # Baseline: ag_rs single-rank reference across the full global batch.
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", False)
    single, _, _ = _make_rank_moe(
        monkeypatch,
        config,
        tensors,
        tp=1,
        dp=1,
        tp_rank=0,
        dp_rank=0,
        quantization=quantization,
    )
    expected = single(inputs.flatten(0, 1)).reshape(dp, tokens, hidden)

    # Build all ep = tp * dp ranks with VLLM_TPU_ERGO_EP_ALL_TO_ALL=True.
    ep = tp * dp
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", True)
    rank_modules: list[tuple[moe_module.ErgoMoE, object, object]] = []
    for dp_rank in range(dp):
        for tp_rank in range(tp):
            moe, tp_group, dp_group = _make_rank_moe(
                monkeypatch,
                config,
                tensors,
                tp=tp,
                dp=dp,
                tp_rank=tp_rank,
                dp_rank=dp_rank,
                quantization=quantization,
            )
            assert moe.use_ep_all_to_all is True
            rank_modules.append((moe, tp_group, dp_group))

    # Run a synchronized two-phase CPU A2A simulation over all ep ranks while
    # exercising ErgoMoE._ep_all_to_all_forward's TP slice, route, mask,
    # experts, expert_output_norm, TP all_gather, and shared_expert.
    e_local = num_experts // ep
    staged_shards: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    for r_idx, (moe, _, _) in enumerate(rank_modules):
        dp_rank = r_idx // tp
        x = inputs[dp_rank]
        if tp > 1:
            t_shard = (tokens + tp - 1) // tp
            pad_rows = t_shard * tp - tokens
            x_padded = (
                torch.nn.functional.pad(x, (0, 0, 0, pad_rows)) if pad_rows else x
            )
            x_shard = (
                x_padded.reshape(tp, t_shard, -1)
                .index_select(0, moe.tp_rank_buf)
                .squeeze(0)
            )
            w, ids = moe.route(x_shard)
            if pad_rows:
                valid_tok = (
                    (torch.arange(t_shard * tp, dtype=torch.int32) < tokens)
                    .reshape(tp, t_shard)
                    .index_select(0, moe.tp_rank_buf)
                    .squeeze(0)
                )
                w = torch.where(valid_tok[:, None], w, torch.zeros_like(w))
                ids = torch.where(valid_tok[:, None], ids, torch.full_like(ids, -1))
        else:
            x_shard = x
            w, ids = moe.route(x_shard)
        staged_shards.append((x_shard, w, ids))

    # Phase 1: Dispatch rows to owner EP rank.
    inboxes_x: list[list[torch.Tensor]] = [[] for _ in range(ep)]
    inboxes_ids: list[list[torch.Tensor]] = [[] for _ in range(ep)]
    send_meta: list[tuple[torch.Tensor, torch.Tensor, list[int], int, int]] = []
    for src, (x_shard, w, ids) in enumerate(staged_shards):
        t_shard = x_shard.shape[0]
        n_routes = t_shard * config.num_experts_per_tok
        flat_ids = ids.long().reshape(-1)
        valid = (flat_ids >= 0) & (flat_ids < num_experts)
        dst = torch.where(
            valid,
            torch.div(
                flat_ids.clamp(0, num_experts - 1), e_local, rounding_mode="floor"
            ),
            ep,
        )
        perm = torch.argsort(dst, stable=True)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(n_routes)
        counts = torch.bincount(dst[perm], minlength=ep + 1)[:ep]
        total_send = int(counts.sum().item())
        pair_tok = torch.arange(n_routes) // config.num_experts_per_tok
        offset = 0
        for d in range(ep):
            cnt = int(counts[d].item())
            if cnt > 0:
                sl = perm[offset : offset + cnt]
                inboxes_x[d].append(x_shard[pair_tok[sl]])
                inboxes_ids[d].append(flat_ids[sl].to(torch.int32))
            offset += cnt
        send_meta.append((inv_perm, valid, counts.tolist(), total_send, t_shard))

    # Phase 2: Local expert MLP + ErgoExpertOutputNorm on each EP rank -> combine back.
    outboxes: list[list[torch.Tensor]] = [[] for _ in range(ep)]
    for dst, (moe, _, _) in enumerate(rank_modules):
        if inboxes_x[dst]:
            rx = torch.cat(inboxes_x[dst], dim=0)
            rids = torch.cat(inboxes_ids[dst], dim=0)
            rows = moe.experts(rx, torch.ones((rx.shape[0], 1)), rids[:, None])
            normed = moe.expert_output_norm(rows, rids[:, None]).squeeze(1)
            outboxes[dst] = list(
                torch.split(normed, [t.shape[0] for t in inboxes_x[dst]])
            )

    # Phase 3: Reconstruct combine outputs, verify _ep_all_to_all_forward parity.
    inbox_cursors = [0] * ep
    routed_shards: list[torch.Tensor] = []
    for src, (moe, _, _) in enumerate(rank_modules):
        _, w, _ = staged_shards[src]
        inv_perm, valid, counts, total_send, t_shard = send_meta[src]
        n_routes = t_shard * config.num_experts_per_tok
        chunks = []
        for d, cnt in enumerate(counts):
            if cnt > 0:
                chunks.append(outboxes[d][inbox_cursors[d]])
                inbox_cursors[d] += 1
        combined_full = torch.zeros((n_routes, hidden), dtype=torch.bfloat16)
        if chunks:
            combined_full[:total_send] = torch.cat(chunks, dim=0)
        unperm = combined_full[inv_perm].reshape(
            t_shard, config.num_experts_per_tok, hidden
        )
        valid_2d = valid.reshape(t_shard, config.num_experts_per_tok)
        unperm = unperm.masked_fill(~valid_2d[..., None], 0)
        w_eff = w.to(torch.bfloat16).masked_fill(~valid_2d, 0)
        routed_shards.append(
            (unperm * w_eff.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        )

    # Finally run actual ErgoMoE.forward on representative ranks with _cpu_ep_all_to_all
    # and tp_group.all_gather returning the exchanged routed_shards and TP slices.
    shared_sums = {}
    for dp_rank in range(dp):
        acc = torch.zeros(tokens, hidden, dtype=torch.float32)
        for tp_rank in range(tp):
            moe, _, _ = rank_modules[dp_rank * tp + tp_rank]
            acc += moe._shared_expert_partial(inputs[dp_rank]).float()
        shared_sums[dp_rank] = acc.to(inputs.dtype)

    checked_ranks = sorted({0, ep // 2, ep - 1})
    for r_idx in checked_ranks:
        dp_rank, tp_rank = divmod(r_idx, tp)
        moe, tp_group, dp_group = rank_modules[r_idx]
        # ag_rs collectives must NOT be called on the A2A path.
        dp_group.all_gather = lambda *_a, **_k: pytest.fail(
            "A2A must not call dp all_gather"
        )
        dp_group.reduce_scatter = lambda *_a, **_k: pytest.fail(
            "A2A must not call dp reduce_scatter"
        )
        gathered_tp = torch.cat(routed_shards[dp_rank * tp : (dp_rank + 1) * tp], dim=0)
        tp_group.all_gather = lambda val, dim, g=gathered_tp, rs=routed_shards[r_idx]: (
            torch.testing.assert_close(val, rs, rtol=0, atol=0) or g
        )
        monkeypatch.setattr(
            moe, "_cpu_ep_all_to_all", lambda *_a, rs=routed_shards[r_idx]: rs
        )
        monkeypatch.setattr(
            moe_module,
            "tensor_model_parallel_all_reduce",
            lambda _v, s=shared_sums[dp_rank]: s,
        )
        monkeypatch.setattr(moe_module, "get_tp_group", lambda tg=tp_group: tg)
        actual = moe(inputs[dp_rank])
        torch.testing.assert_close(actual, expected[dp_rank], rtol=0, atol=2**-4)


def _run_jax_shard_map_case(
    tp: int,
    dp: int,
    num_experts: int,
    tokens: int,
    topk: int,
    mesh_order: tuple[int, ...] | None,
    use_mxfp4: bool,
):
    ep = tp * dp
    devices = jax.devices("cpu")
    if len(devices) < ep:
        flags = [
            f
            for f in os.environ.get("XLA_FLAGS", "").split()
            if not f.startswith(_DEVICE_COUNT_FLAG)
        ]
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
        py_paths = [repo_root, os.path.join(repo_root, "src")]
        if existing_pp := os.environ.get("PYTHONPATH"):
            py_paths.append(existing_pp)
        env = dict(
            os.environ,
            JAX_PLATFORMS="cpu",
            PYTHONPATH=os.pathsep.join(py_paths),
            XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}={ep}"]),
        )
        order_arg = "none" if mesh_order is None else ",".join(map(str, mesh_order))
        proc = subprocess.run(
            [
                sys.executable,
                __file__,
                str(tp),
                str(dp),
                str(num_experts),
                str(tokens),
                str(topk),
                order_arg,
                str(int(use_mxfp4)),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
        return

    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    hidden, inter, shared_inter = 32, 32, 24
    e_local = num_experts // ep
    t_shard = (tokens + tp - 1) // tp
    rng = torch.Generator().manual_seed(400 + ep + tp + int(use_mxfp4))

    x_dp = (torch.randn(dp, tokens, hidden, generator=rng) / 2).bfloat16()
    # Select distinct experts per token on each rank; mask padding tokens if any.
    scores = torch.rand(ep, t_shard, num_experts, generator=rng)
    topk_vals, topk_ids = torch.topk(scores, topk, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).bfloat16().float()
    for r_idx in range(ep):
        tp_rank = r_idx % tp
        for local_t in range(t_shard):
            global_t = tp_rank * t_shard + local_t
            if global_t >= tokens:
                topk_ids[r_idx, local_t] = -1
                topk_weights[r_idx, local_t] = 0.0
    if tp == 1 and t_shard > 1:
        topk_ids[-1, -1] = -1
        topk_weights[-1, -1] = 0.0

    # Sharded TP weights for shared_expert:
    # up [hidden, inter_tp], down [inter_tp, hidden].
    inter_tp = shared_inter // tp
    shared_up_full = (torch.randn(hidden, shared_inter, generator=rng) / 8).bfloat16()
    shared_down_full = (torch.randn(shared_inter, hidden, generator=rng) / 8).bfloat16()
    shared_norm_scale = (1.0 + 0.1 * torch.randn(hidden, generator=rng)).float()

    expert_scale = (1.0 + 0.1 * torch.randn(num_experts, hidden, generator=rng)).float()
    if use_mxfp4:
        config = _tiny_config(
            hidden_size=hidden,
            moe_intermediate_size=inter,
            shared_intermediate_size=shared_inter,
            num_experts=num_experts,
            num_experts_per_tok=topk,
        )
        ckpt = _moe_checkpoint(
            config, torch.bfloat16, seed=500 + ep, quantization="mxfp4"
        )
        up_deq = dequantize_mxfp4_packed(
            ckpt["up_proj"], ckpt["up_proj_scale"], axis=-1, out_dtype=torch.bfloat16
        ).transpose(1, 2)
        down_deq = dequantize_mxfp4_packed(
            ckpt["down_proj"],
            ckpt["down_proj_scale"],
            axis=-1,
            out_dtype=torch.bfloat16,
        ).transpose(1, 2)
        w1_ref_torch, w2_ref_torch = up_deq, down_deq
        w1_s_torch = moe_module._mxfp4_to_kernel_scale(ckpt["up_proj_scale"])
        w2_s_torch = moe_module._mxfp4_to_kernel_scale(ckpt["down_proj_scale"])
    else:
        w1_ref_torch = (
            torch.randn(num_experts, hidden, inter, generator=rng) / 8
        ).bfloat16()
        w2_ref_torch = (
            torch.randn(num_experts, inter, hidden, generator=rng) / 8
        ).bfloat16()
        w1_s_torch = w2_s_torch = None

    # Build per-EP-rank x_shard, x_full, shared weights, and reference output.
    x_shards_by_ep = []
    x_full_by_ep = []
    su_by_ep = []
    sd_by_ep = []
    expected_dp = []
    for dp_r in range(dp):
        xd = x_dp[dp_r]
        pad_rows = t_shard * tp - tokens
        x_pad = torch.nn.functional.pad(xd, (0, 0, 0, pad_rows)) if pad_rows else xd
        shards = x_pad.reshape(tp, t_shard, hidden)
        for tp_r in range(tp):
            x_shards_by_ep.append(shards[tp_r])
            x_full_by_ep.append(xd)
            su_by_ep.append(shared_up_full[:, tp_r * inter_tp : (tp_r + 1) * inter_tp])
            sd_by_ep.append(
                shared_down_full[tp_r * inter_tp : (tp_r + 1) * inter_tp, :]
            )

        # Reference routed + shared for this DP group.
        w_dp = topk_weights[dp_r * tp : (dp_r + 1) * tp].reshape(tp * t_shard, topk)[
            :tokens
        ]
        id_dp = topk_ids[dp_r * tp : (dp_r + 1) * tp].reshape(tp * t_shard, topk)[
            :tokens
        ]
        routed_ref = moe_module.reference_compact_norm_moe(
            xd, w_dp, id_dp, w1_ref_torch, w2_ref_torch, 0, expert_scale, 1e-6
        )
        shared_act = torch.square(torch.relu(torch.matmul(xd, shared_up_full)))
        shared_sum = torch.matmul(shared_act, shared_down_full)
        shared_rms = shared_sum.float() * torch.rsqrt(
            shared_sum.float().square().mean(dim=-1, keepdim=True) + 1e-6
        )
        shared_ref = (shared_rms * shared_norm_scale).to(torch.bfloat16)
        expected_dp.append((routed_ref + shared_ref).to(torch.bfloat16))

    expected = torch.stack(expected_dp, dim=0)

    order = tuple(range(ep)) if mesh_order is None else mesh_order
    # Arrange weights/inputs in mesh index order: mesh idx m owns EP rank order[m].
    perm_ep = list(order)
    perm_e = torch.tensor(
        [ep_r * e_local + le for ep_r in order for le in range(e_local)],
        dtype=torch.long,
    )
    expert_to_slot = a2a_ops.build_expert_to_slot_map(ep, num_experts, order)
    if tp > 1:
        ep_to_mesh = [0] * ep
        for m_idx, ep_r in enumerate(order):
            ep_to_mesh[ep_r] = m_idx
        tp_replica_groups: tuple[tuple[int, ...], ...] | None = tuple(
            tuple(ep_to_mesh[dp_r * tp + tp_r] for tp_r in range(tp))
            for dp_r in range(dp)
        )
    else:
        tp_replica_groups = None

    mesh = Mesh(np.array(devices[:ep]), (a2a_ops.EP_AXIS_NAME,))
    sharding = NamedSharding(mesh, P(a2a_ops.EP_AXIS_NAME))

    def to_sharded(t: torch.Tensor, j_dtype):
        arr = jnp.asarray(
            t.float().numpy() if t.dtype == torch.bfloat16 else t.numpy(), dtype=j_dtype
        )
        return jax.device_put(arr, sharding)

    x_full_j = to_sharded(
        torch.cat([x_full_by_ep[e] for e in perm_ep], dim=0), jnp.bfloat16
    )
    x_shard_j = to_sharded(
        torch.cat([x_shards_by_ep[e] for e in perm_ep], dim=0), jnp.bfloat16
    )
    su_j = to_sharded(torch.cat([su_by_ep[e] for e in perm_ep], dim=0), jnp.bfloat16)
    sd_j = to_sharded(torch.cat([sd_by_ep[e] for e in perm_ep], dim=0), jnp.bfloat16)
    sns_j = to_sharded(shared_norm_scale.repeat(ep), jnp.float32)

    if use_mxfp4:
        w1_j = jax.device_put(
            fused_moe_gmm.unpack_fp4_to_e2m1(
                jnp.asarray(ckpt["up_proj"][perm_e].numpy(), dtype=jnp.uint8)
            ),
            sharding,
        )
        w2_j = jax.device_put(
            fused_moe_gmm.unpack_fp4_to_e2m1(
                jnp.asarray(ckpt["down_proj"][perm_e].numpy(), dtype=jnp.uint8)
            ),
            sharding,
        )
    else:
        w1_j = to_sharded(w1_ref_torch[perm_e], jnp.bfloat16)
        w2_j = to_sharded(w2_ref_torch[perm_e], jnp.bfloat16)
    w1s_j = (
        to_sharded(w1_s_torch[perm_e], jnp.float32) if w1_s_torch is not None else None
    )
    w2s_j = (
        to_sharded(w2_s_torch[perm_e], jnp.float32) if w2_s_torch is not None else None
    )
    tw_j = to_sharded(topk_weights[perm_ep].reshape(ep * t_shard, topk), jnp.float32)
    ti_j = to_sharded(topk_ids[perm_ep].reshape(ep * t_shard, topk), jnp.int32)
    eos_j = to_sharded(expert_scale[perm_e], jnp.float32)
    rank_j = jax.device_put(jnp.arange(ep, dtype=jnp.int32).reshape(ep, 1), sharding)

    with (
        patch.object(jax.lax, "ragged_all_to_all", _semantic_ragged_all_to_all),
        patch.object(fused_moe_gmm, "gmm_wrapper", _semantic_gmm_wrapper),
    ):
        actual_j = jax.jit(
            lambda *a: a2a_ops.ergo_ep_all_to_all(
                *a,
                mesh=mesh,
                ep_size=ep,
                num_experts=num_experts,
                topk=topk,
                activation="relu2_no_mul",
                expert_to_slot=expert_to_slot,
                rhs_quant_dtype=jnp.float4_e2m1fn if use_mxfp4 else None,
                topk_weights_float32=False,
                expert_output_norm_eps=1e-6,
                shared_output_norm_eps=1e-6,
                tp_replica_groups=tp_replica_groups,
            )
        )(
            x_full_j,
            x_shard_j,
            w1_j,
            w2_j,
            w1s_j,
            w2s_j,
            tw_j,
            ti_j,
            eos_j,
            su_j,
            sd_j,
            sns_j,
            rank_j,
        )
        actual_np = np.asarray(jax.device_get(actual_j), dtype=np.float32)

    actual_by_mesh = (
        torch.from_numpy(actual_np).to(torch.bfloat16).reshape(ep, tokens, hidden)
    )
    for m_idx, ep_r in enumerate(order):
        dp_r = ep_r // tp
        torch.testing.assert_close(
            actual_by_mesh[m_idx], expected[dp_r], rtol=2e-2, atol=2**-4
        )


@pytest.mark.parametrize(
    ("tp", "dp", "num_experts", "tokens", "topk", "mesh_order", "use_mxfp4"),
    [
        (1, 2, 8, 3, 2, None, False),
        (2, 1, 8, 5, 2, (1, 0), True),
        (2, 2, 16, 3, 4, (2, 0, 3, 1), False),
        (
            1,
            32,
            32,
            2,
            4,
            tuple(reversed(range(32))),
            False,
        ),  # E_local=1 + reversed mesh
        (4, 8, 256, 5, 8, None, True),
    ],
    ids=[
        "jax_ep2_tp1x2_bf16",
        "jax_ep2_tp2x1_permuted_nondiv_mxfp4",
        "jax_ep4_tp2x2_permuted_nondiv_bf16",
        "jax_ep32_elocal1_reversed_bf16",
        "jax_ep32_tp4x8_e256_nondiv_mxfp4",
    ],
)
def test_jax_shard_map_ergo_ep_all_to_all_parity(
    tp: int,
    dp: int,
    num_experts: int,
    tokens: int,
    topk: int,
    mesh_order: tuple[int, ...] | None,
    use_mxfp4: bool,
):
    """Real JAX ``shard_map`` A2A + in-graph shared expert matches reference."""
    _run_jax_shard_map_case(tp, dp, num_experts, tokens, topk, mesh_order, use_mxfp4)


@pytest.mark.parametrize("valid_count", [0, 1, 130, 512])
@pytest.mark.parametrize("e_local", [1, 8])
def test_tiled_prefix_relu2_and_norm_match_full_and_ignore_poisoned_tail(
    valid_count: int, e_local: int
):
    """Tiled prefix helpers match full-buffer math on ``[0:valid_count)`` cleanly."""
    m_rows, cols = 512, 32  # > _PREFIX_TILE_M (128) and divisible by 128
    rng = np.random.default_rng(700 + valid_count + e_local)
    raw = jnp.asarray(
        rng.normal(0.0, 1.0, size=(m_rows, cols)).astype(np.float32)
    ).astype(jnp.bfloat16)
    # Poison unused tail rows [valid_count:] with NaNs like zero_initialize=False.
    tail_mask = jnp.arange(m_rows)[:, None] < valid_count
    poisoned = jnp.where(tail_mask, raw, jnp.nan)

    act_tiled = jax.jit(a2a_ops._apply_relu2_prefix)(poisoned, jnp.int32(valid_count))
    act_ref = jnp.square(jax.nn.relu(raw.astype(jnp.float32))).astype(jnp.bfloat16)
    if valid_count > 0:
        np.testing.assert_array_equal(
            np.asarray(act_tiled[:valid_count].astype(jnp.float32)),
            np.asarray(act_ref[:valid_count].astype(jnp.float32)),
        )

    counts = np.zeros((e_local,), dtype=np.int32)
    if valid_count > 0:
        base, rem = divmod(valid_count, e_local)
        counts[:] = base
        counts[:rem] += 1
    group_sizes = jnp.asarray(counts, dtype=jnp.int32)
    scale = jnp.asarray(
        (1.0 + 0.1 * rng.normal(size=(e_local, cols))).astype(np.float32)
    )

    norm_tiled = jax.jit(
        lambda r, gs, s: a2a_ops._apply_expert_output_norm(
            r, gs, s, eps=1e-6, out_dtype=jnp.bfloat16
        )
    )(poisoned, group_sizes, scale)
    ends = jnp.cumsum(group_sizes, dtype=jnp.int32) if e_local > 1 else None
    norm_ref = a2a_ops._norm_prefix_rows(
        raw,
        0,
        jnp.int32(valid_count),
        ends,
        scale,
        e_local,
        eps=1e-6,
        out_dtype=jnp.bfloat16,
    )
    if valid_count > 0:
        np.testing.assert_array_equal(
            np.asarray(norm_tiled[:valid_count].astype(jnp.float32)),
            np.asarray(norm_ref[:valid_count].astype(jnp.float32)),
        )
    # Check padded slots inside the last active tile are zeroed (not NaN).
    active_tiles_end = ((valid_count + 127) // 128) * 128
    if active_tiles_end > valid_count:
        tail = np.asarray(norm_tiled[valid_count:active_tiles_end].astype(jnp.float32))
        assert np.all(tail == 0.0)


def test_cpu_ep_all_to_all_gloo_multiprocessing(tmp_path):
    """Real multi-process ``dist.all_to_all_single`` parity over Gloo at EP=2."""
    store_file = str(tmp_path / "gloo_init")
    config = _tiny_config(
        shared_intermediate_size=24, num_experts=8, num_experts_per_tok=2
    )
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=77, quantization=None)
    x = torch.randn(
        2, 5, config.hidden_size, generator=torch.Generator().manual_seed(78)
    ).bfloat16()

    single_holder = torch.nn.Module()
    with patch.dict(os.environ, {"VLLM_TPU_ERGO_EP_ALL_TO_ALL": "0"}):
        from vllm.distributed import parallel_state

        tp_g = SimpleNamespace(world_size=1, rank_in_group=0)
        dp_g = SimpleNamespace(world_size=1, rank_in_group=0)
        with (
            patch.object(parallel_state, "_TP", tp_g),
            patch.object(moe_module, "get_tensor_model_parallel_world_size", lambda: 1),
            patch.object(moe_module, "get_tensor_model_parallel_rank", lambda: 0),
            patch.object(moe_module, "get_dp_group", lambda: dp_g),
        ):
            single = _build(
                moe_module.ErgoMoE,
                torch.bfloat16,
                config,
                torch.bfloat16,
                "layers.1.feed_forward",
                use_ep=False,
            )
            single_holder.layer = torch.nn.Module()
            single_holder.layer.feed_forward = single
            _load_moe(single_holder, tensors)
            expected = single(x.flatten(0, 1)).reshape(2, 5, config.hidden_size)

    out_q = torch.multiprocessing.get_context("spawn").Queue()
    ctx = torch.multiprocessing.spawn(
        _gloo_worker,
        args=(store_file, config, tensors, x, out_q),
        nprocs=2,
        join=False,
    )
    results = dict([out_q.get(), out_q.get()])
    assert ctx is not None
    while not ctx.join():
        pass
    for r in range(2):
        torch.testing.assert_close(
            torch.tensor(results[r], dtype=expected.dtype),
            expected[r],
            rtol=0,
            atol=2**-4,
        )


def _gloo_worker(rank: int, store_file: str, config, tensors, x, out_q):
    from vllm.distributed import parallel_state

    from vllm_torchtpu.distributed import ep_mesh

    os.environ["VLLM_TPU_ERGO_EP_ALL_TO_ALL"] = "1"
    dist.init_process_group(
        "gloo", init_method=f"file://{store_file}", rank=rank, world_size=2
    )
    try:
        ep_pg = SimpleNamespace(world_size=2, ranks=[0, 1], cpu_group=dist.group.WORLD)
        tp_pg = SimpleNamespace(world_size=1, rank_in_group=0)
        dp_pg = SimpleNamespace(
            world_size=2, rank_in_group=rank, cpu_group=dist.group.WORLD
        )
        with (
            patch.object(parallel_state, "_TP", tp_pg),
            patch.object(moe_module, "get_tensor_model_parallel_world_size", lambda: 1),
            patch.object(moe_module, "get_tensor_model_parallel_rank", lambda: 0),
            patch.object(moe_module, "get_dp_group", lambda: dp_pg),
            patch.object(ep_mesh, "get_ep_group", lambda: ep_pg),
        ):
            moe = _build(
                moe_module.ErgoMoE,
                torch.bfloat16,
                config,
                torch.bfloat16,
                "layers.1.feed_forward",
                use_ep=True,
            )
            holder = torch.nn.Module()
            holder.layer = torch.nn.Module()
            holder.layer.feed_forward = moe
            _load_moe(holder, tensors)
            out = moe(x[rank])
            out_q.put((rank, out.cpu().float().tolist()))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    tp_arg = int(sys.argv[1])
    dp_arg = int(sys.argv[2])
    n_exp_arg = int(sys.argv[3])
    tok_arg = int(sys.argv[4])
    k_arg = int(sys.argv[5])
    order_arg = (
        None if sys.argv[6] == "none" else tuple(map(int, sys.argv[6].split(",")))
    )
    mxfp4_arg = bool(int(sys.argv[7]))
    _run_jax_shard_map_case(
        tp_arg, dp_arg, n_exp_arg, tok_arg, k_arg, order_arg, mxfp4_arg
    )

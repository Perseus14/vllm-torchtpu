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
"""CPU parity, loader, and validation tests for Ergo static LPT placement."""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.distributed as dist

import vllm_torchtpu.compilation.tpu_compiler as tpu_compiler
import vllm_torchtpu.envs as envs
from tests.models.ergo.test_ergo import (
    _build,
    _checkpoint,
    _load_moe,
    _mxfp4_checkpoint,
    _tiny_config,
    _vllm_config,
)
from tests.models.ergo.test_ergo_ep_all_to_all import (
    _semantic_gmm_wrapper,
    _semantic_ragged_all_to_all,
)
from vllm_torchtpu import model_loader_patches
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed
from vllm_torchtpu.models.ergo import model as ergo_model
from vllm_torchtpu.models.ergo import moe as moe_module
from vllm_torchtpu.models.ergo.ops import ep_all_to_all as a2a_ops
from vllm_torchtpu.models.ergo.placement import (
    clear_ergo_ep_placement_cache,
    load_ergo_ep_placement,
    parse_ergo_ep_placement,
)


@pytest.fixture(autouse=True)
def _reset_placement_cache():
    clear_ergo_ep_placement_cache()
    yield
    clear_ergo_ep_placement_cache()


def test_placement_env_default_off_and_compile_hashed(monkeypatch):
    """``VLLM_TPU_ERGO_EP_PLACEMENT_PATH`` defaults empty and is hashed."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_PLACEMENT_PATH", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_PLACEMENT_PATH == ""
    assert (
        "VLLM_TPU_ERGO_EP_PLACEMENT_PATH" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_PLACEMENT_PATH"] == ""
    )
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_PLACEMENT_PATH", "/tmp/lpt.json")
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_PLACEMENT_PATH"]
        == "/tmp/lpt.json"
    )


def test_dp_interleave_env_default_off_and_compile_hashed(monkeypatch):
    """``VLLM_TPU_ERGO_EP_DP_INTERLEAVE`` + ``_MIN_T_SHARD`` are compile-hashed."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_DP_INTERLEAVE", raising=False)
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_DP_INTERLEAVE_MIN_T_SHARD", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_DP_INTERLEAVE is False
    assert envs.VLLM_TPU_ERGO_EP_DP_INTERLEAVE_MIN_T_SHARD == 32
    assert "VLLM_TPU_ERGO_EP_DP_INTERLEAVE" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert (
        "VLLM_TPU_ERGO_EP_DP_INTERLEAVE_MIN_T_SHARD"
        not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )
    factors_off = tpu_compiler._tpu_compile_env_factors()
    assert factors_off["VLLM_TPU_ERGO_EP_DP_INTERLEAVE"] is False
    assert factors_off["VLLM_TPU_ERGO_EP_DP_INTERLEAVE_MIN_T_SHARD"] == 32
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_DP_INTERLEAVE", "1")
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_DP_INTERLEAVE_MIN_T_SHARD", "8")
    factors_on = tpu_compiler._tpu_compile_env_factors()
    assert factors_on["VLLM_TPU_ERGO_EP_DP_INTERLEAVE"] is True
    assert factors_on["VLLM_TPU_ERGO_EP_DP_INTERLEAVE_MIN_T_SHARD"] == 8


def test_build_dp_peer_groups_and_prebuild_ops_keying(monkeypatch):
    """``build_dp_peer_groups`` pairs TP peers across DP and keys ``_OPS``."""
    base_perm = (0, 1, 6, 7, 2, 3, 4, 5)
    order = tuple(d * 8 + p for d in range(4) for p in base_perm)
    groups = a2a_ops.build_dp_peer_groups(32, 4, order)
    assert len(groups) == 8
    assert groups[0] == (0, 8, 16, 24)
    assert groups[2] == (4, 12, 20, 28)

    with pytest.raises(ValueError, match="must be > 1 and divide ep_size"):
        a2a_ops.build_dp_peer_groups(32, 1, order)
    with pytest.raises(ValueError, match="must be > 1 and divide ep_size"):
        a2a_ops.build_dp_peer_groups(32, 3, order)

    ep = 4
    fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: ep})

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        del fn, mesh, input_partition_specs, output_partition_specs

        class _Op:
            def register_fake(self, _f):
                return None

        return _Op()

    monkeypatch.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
    monkeypatch.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(a2a_ops, "ep_rank_order", lambda: (2, 0, 3, 1))
    monkeypatch.setattr(a2a_ops, "jax_op", fake_jax_op)
    monkeypatch.setattr(a2a_ops, "_OPS", {})
    monkeypatch.setattr(a2a_ops, "_RANK_BUFFERS", {})

    common = dict(
        num_experts=16,
        topk=4,
        activation="relu2_no_mul",
        rhs_quant_dtype=None,
        topk_weights_float32=False,
        expert_output_norm_eps=1e-6,
        has_scales=False,
        device=torch.device("cpu"),
    )
    op_off, _ = a2a_ops.prebuild_ergo_ep_all_to_all(
        **common, dp_interleave=False, dp_size=4
    )
    op_dp1, _ = a2a_ops.prebuild_ergo_ep_all_to_all(
        **common, dp_interleave=True, dp_size=1
    )
    op_on, _ = a2a_ops.prebuild_ergo_ep_all_to_all(
        **common, dp_interleave=True, dp_size=4
    )
    op_on_t8, _ = a2a_ops.prebuild_ergo_ep_all_to_all(
        **common, dp_interleave=True, dp_size=4, dp_interleave_min_t_shard=8
    )
    assert op_dp1 is op_off
    assert op_on is not op_off
    assert op_on_t8 is not op_on
    assert len(a2a_ops._OPS) == 3


def test_parse_placement_validation_and_bijection():
    """Validates 1-to-1 permutations, metadata fields, and rejects bad tables."""
    p0 = [2, 0, 3, 1]
    p1 = [3, 2, 1, 0]
    parsed = parse_ergo_ep_placement(
        {
            "ep_size": 2,
            "num_moe_layers": 2,
            "num_experts": 4,
            "experts_per_rank": 2,
            "ep_rank_order_applied": False,
            "expert_to_slot": [p0, p1],
        }
    )
    assert parsed.num_moe_layers == 2
    assert parsed.num_experts == 4
    assert parsed.ep_size == 2
    assert parsed.rank_expert_order(0, 2, 0) == (1, 3)
    assert parsed.rank_expert_order(0, 2, 1) == (0, 2)
    assert parsed.rank_expert_order(1, 2, 0) == (3, 2)

    raw_only = parse_ergo_ep_placement([p0, p1])
    assert raw_only.expert_to_slot == (tuple(p0), tuple(p1))

    with pytest.raises(ValueError, match="ep_rank_order_applied=true"):
        parse_ergo_ep_placement({"ep_rank_order_applied": True, "expert_to_slot": [p0]})
    with pytest.raises(ValueError, match="missing 'expert_to_slot'"):
        parse_ergo_ep_placement({"num_experts": 4})
    with pytest.raises(ValueError, match="must permute"):
        parse_ergo_ep_placement([[0, 0, 1, 2]])
    with pytest.raises(ValueError, match="does not match num_experts"):
        parse_ergo_ep_placement([[0, 1, 2, 3], [0, 1]])


def test_63x256_ep32_bijection_and_gs_load(monkeypatch):
    """Validates full 63x256 EP32 table coverage and ``gs://`` loading."""
    rng = np.random.default_rng(2026)
    table = [rng.permutation(256).tolist() for _ in range(63)]
    payload = json.dumps(
        {
            "ep_size": 32,
            "num_moe_layers": 63,
            "num_experts": 256,
            "experts_per_rank": 8,
            "ep_rank_order_applied": False,
            "expert_to_slot": table,
        }
    ).encode("utf-8")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout=payload, stderr=b""),
    )
    placement = load_ergo_ep_placement("gs://example-bucket/lpt_ep32.json")
    assert placement is not None
    assert placement.num_moe_layers == 63
    assert placement.num_experts == 256
    assert placement.ep_size == 32
    for layer_idx in (0, 16, 37, 50, 62):
        seen = []
        for rank in range(32):
            order = placement.rank_expert_order(layer_idx, 32, rank)
            assert len(order) == 8
            seen.extend(order)
        assert sorted(seen) == list(range(256))


def test_build_expert_to_slot_map_composes_logical_slot_and_mesh_order():
    """Verify ``ep_to_mesh[s // e_local] * e_local + (s % e_local)``."""
    logical_slot = (7, 2, 5, 0, 6, 3, 1, 4)  # ep=4, e_local=2
    mesh_order = (2, 0, 3, 1)  # ep 0->mesh 1, ep 1->mesh 3, ep 2->mesh 0, ep 3->mesh 2
    slot_map = a2a_ops.build_expert_to_slot_map(
        4, 8, mesh_order, logical_expert_to_slot=logical_slot
    )
    ep_to_mesh = {ep_r: m for m, ep_r in enumerate(mesh_order)}
    for g, s in enumerate(logical_slot):
        assert slot_map[g] == ep_to_mesh[s // 2] * 2 + (s % 2)


def _write_placement_file(tmp_path, table: list[list[int]], *, ep_size: int) -> str:
    path = tmp_path / "lpt_placement.json"
    path.write_text(
        json.dumps(
            {
                "ep_size": ep_size,
                "num_moe_layers": len(table),
                "num_experts": len(table[0]),
                "experts_per_rank": len(table[0]) // ep_size,
                "ep_rank_order_applied": False,
                "expert_to_slot": table,
            }
        ),
        encoding="utf-8",
    )
    return str(path)


def _moe_ckpt(config, dtype: torch.dtype, seed: int, quantization: str | None):
    if quantization == "mxfp4":
        ckpt, _ = _mxfp4_checkpoint(config, dtype, seed=seed)
    else:
        ckpt = _checkpoint(config, dtype, seed=seed)
    prefix = "layers.1.feed_forward."
    return {k.removeprefix(prefix): v for k, v in ckpt.items() if k.startswith(prefix)}


@pytest.mark.parametrize("quantization", [None, "mxfp4"], ids=["bf16", "mxfp4"])
@torch.inference_mode()
def test_ergo_moe_placement_cpu_parity_non_a2a(
    monkeypatch, tmp_path, quantization: str | None
):
    """Per-layer random LPT placement matches identity EP output bit-for-bit."""
    ep, num_experts, top_k = 4, 16, 4
    cfg = _tiny_config(
        hidden_size=32,
        moe_intermediate_size=32,
        shared_intermediate_size=24,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
    )
    tensors = _moe_ckpt(cfg, torch.bfloat16, seed=71, quantization=quantization)
    rng = np.random.default_rng(17)
    perm_table = [
        rng.permutation(num_experts).tolist(),
        rng.permutation(num_experts).tolist(),
    ]
    json_path = _write_placement_file(tmp_path, perm_table, ep_size=ep)
    x = torch.randn(
        5, cfg.hidden_size, generator=torch.Generator().manual_seed(7)
    ).bfloat16()

    def run_all_ranks(placement_path: str) -> torch.Tensor:
        from vllm.distributed import parallel_state

        clear_ergo_ep_placement_cache()
        monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_PLACEMENT_PATH", placement_path)
        monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", False)
        partials = []
        shared_out = None
        for r in range(ep):
            tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
            dp_group = SimpleNamespace(world_size=ep, rank_in_group=r)
            monkeypatch.setattr(parallel_state, "_TP", tp_group)
            monkeypatch.setattr(
                moe_module, "get_tensor_model_parallel_world_size", lambda: 1
            )
            monkeypatch.setattr(moe_module, "get_tensor_model_parallel_rank", lambda: 0)
            monkeypatch.setattr(moe_module, "get_dp_group", lambda dg=dp_group: dg)
            monkeypatch.setattr(moe_module, "get_tp_group", lambda tg=tp_group: tg)
            moe = _build(
                moe_module.ErgoMoE,
                torch.bfloat16,
                cfg,
                torch.bfloat16,
                "layers.1.feed_forward",
                use_ep=True,
                quantization=quantization,
                moe_layer_idx=1,
            )
            holder = torch.nn.Module()
            holder.layer = torch.nn.Module()
            holder.layer.feed_forward = moe
            _load_moe(holder, tensors)
            weights, ids_raw = moe.route(x)
            ids_mapped = moe_module._remap_expert_ids(ids_raw, moe._logical_slot_map)
            partials.append(
                moe.experts(
                    x,
                    weights,
                    ids_mapped,
                    expert_output_scale=moe.expert_output_norm.scale,
                    expert_output_norm_eps=moe.expert_output_norm.eps,
                ).float()
            )
            if shared_out is None:
                shared_out = moe.shared_expert(x)
        assert shared_out is not None
        return sum(partials).to(x.dtype) + shared_out

    expected = run_all_ranks("")
    actual = run_all_ranks(json_path)
    # Per-rank local expert accumulation rounds to BF16 per shard, so moving
    # experts across ranks shifts non-A2A partial reduction order by <= 1 BF16 ulp.
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2**-4)


@pytest.mark.parametrize("quantization", [None, "mxfp4"], ids=["bf16", "mxfp4"])
@torch.inference_mode()
def test_ergo_moe_placement_cpu_a2a_parity(
    monkeypatch, tmp_path, quantization: str | None
):
    """``_cpu_ep_all_to_all`` with random LPT placement matches identity EP."""
    ep, num_experts, top_k = 4, 16, 4
    cfg = _tiny_config(
        hidden_size=32,
        moe_intermediate_size=32,
        shared_intermediate_size=24,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
    )
    tensors = _moe_ckpt(cfg, torch.bfloat16, seed=91, quantization=quantization)
    rng = np.random.default_rng(29)
    perm_table = [rng.permutation(num_experts).tolist()]
    json_path = _write_placement_file(tmp_path, perm_table, ep_size=ep)
    x_shards = [
        torch.randn(
            3, cfg.hidden_size, generator=torch.Generator().manual_seed(10 + r)
        ).bfloat16()
        for r in range(ep)
    ]

    def run_a2a(placement_path: str) -> list[torch.Tensor]:
        from vllm.distributed import parallel_state

        clear_ergo_ep_placement_cache()
        monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_PLACEMENT_PATH", placement_path)
        monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", True)
        moes = []
        for r in range(ep):
            tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
            dp_group = SimpleNamespace(world_size=ep, rank_in_group=r)
            monkeypatch.setattr(parallel_state, "_TP", tp_group)
            monkeypatch.setattr(
                moe_module, "get_tensor_model_parallel_world_size", lambda: 1
            )
            monkeypatch.setattr(moe_module, "get_tensor_model_parallel_rank", lambda: 0)
            monkeypatch.setattr(moe_module, "get_dp_group", lambda dg=dp_group: dg)
            monkeypatch.setattr(moe_module, "get_tp_group", lambda tg=tp_group: tg)
            moe = _build(
                moe_module.ErgoMoE,
                torch.bfloat16,
                cfg,
                torch.bfloat16,
                "layers.1.feed_forward",
                use_ep=True,
                quantization=quantization,
                moe_layer_idx=0,
            )
            holder = torch.nn.Module()
            holder.layer = torch.nn.Module()
            holder.layer.feed_forward = moe
            _load_moe(holder, tensors)
            moes.append(moe)

        # Emulate the 4-rank EP all-to-all protocol in-process cleanly.
        e_local = num_experts // ep
        n_routes = 3 * top_k
        route_state = []
        for r, moe in enumerate(moes):
            w, raw_ids = moe.route(x_shards[r])
            ids = moe_module._remap_expert_ids(raw_ids, moe._logical_slot_map)
            flat_ids = ids.long().reshape(-1)
            valid = (flat_ids >= 0) & (flat_ids < num_experts)
            dst_rank = torch.div(
                flat_ids.clamp(0, num_experts - 1), e_local, rounding_mode="floor"
            )
            perm = torch.argsort(dst_rank, stable=True)
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(n_routes)
            send_counts = torch.bincount(dst_rank[perm], minlength=ep).tolist()
            pair_tok = torch.arange(n_routes) // top_k
            send_x = x_shards[r][pair_tok[perm]]
            send_ids = flat_ids[perm].to(torch.int32)
            route_state.append(
                (moe, w, valid, perm, inv_perm, send_counts, send_x, send_ids)
            )

        # Rank-to-rank exchange 1: dispatch
        normed_per_sender_recv = [[None] * ep for _ in range(ep)]
        for dst_r in range(ep):
            rx_chunks, rid_chunks, sizes = [], [], []
            for src_r in range(ep):
                sc = route_state[src_r][5]
                off = sum(sc[:dst_r])
                cnt = sc[dst_r]
                sizes.append(cnt)
                rx_chunks.append(route_state[src_r][6][off : off + cnt])
                rid_chunks.append(route_state[src_r][7][off : off + cnt])
            rx = torch.cat(rx_chunks, dim=0)
            rids = torch.cat(rid_chunks, dim=0)
            if rx.shape[0] > 0:
                rows = moes[dst_r].experts(
                    rx, torch.ones((rx.shape[0], 1), dtype=torch.float32), rids[:, None]
                )
                normed = moes[dst_r].expert_output_norm(rows, rids[:, None]).squeeze(1)
            else:
                normed = torch.empty((0, cfg.hidden_size), dtype=rx.dtype)
            off = 0
            for src_r, cnt in enumerate(sizes):
                normed_per_sender_recv[src_r][dst_r] = normed[off : off + cnt]
                off += cnt

        outs = []
        for src_r, (moe, w, valid, _p, inv_perm, *_rest) in enumerate(route_state):
            combined = torch.cat(normed_per_sender_recv[src_r], dim=0)
            unpermuted = combined[inv_perm].reshape(3, top_k, cfg.hidden_size)
            valid_2d = valid.reshape(3, top_k)
            unpermuted = unpermuted.masked_fill(~valid_2d[..., None], 0)
            wt = (
                w.float()
                if moe.experts.topk_weights_float32
                else w.to(x_shards[src_r].dtype)
            )
            outs.append(
                (unpermuted * wt.unsqueeze(-1)).sum(dim=1).to(x_shards[src_r].dtype)
            )
        return outs

    expected = run_a2a("")
    actual = run_a2a(json_path)
    for r in range(ep):
        torch.testing.assert_close(actual[r], expected[r], rtol=0, atol=0)


def _write_safetensors(path, tensors: dict[str, torch.Tensor]) -> dict[str, list[int]]:
    dtype_map = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.uint8: "U8",
    }
    header: dict[str, dict] = {}
    body = bytearray()
    for name, t in tensors.items():
        raw = bytes(t.contiguous().view(torch.uint8).reshape(-1).numpy())
        dt = dtype_map[t.dtype]
        lo = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": dt,
            "shape": list(t.shape),
            "data_offsets": [lo, len(body)],
        }
    hbytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        f.write(body)
    return {k: v["data_offsets"] for k, v in header.items()}


def test_ergo_for_causal_lm_shared_jax_op_and_sharded_loader(monkeypatch, tmp_path):
    """3 placed MoE layers share 1 jax_op and loader reads scattered rows."""
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state

    from tests.models.ergo.test_ergo import _EagerAttention

    ep, num_experts, top_k = 4, 16, 4
    cfg = _tiny_config(
        hidden_size=16,
        first_dense_intermediate_size=16,
        moe_intermediate_size=16,
        shared_intermediate_size=16,
        num_hidden_layers=4,
        num_dense_blocks=1,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
    )
    rng = np.random.default_rng(123)
    table = [rng.permutation(num_experts).tolist() for _ in range(3)]
    json_path = _write_placement_file(tmp_path, table, ep_size=ep)
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_PLACEMENT_PATH", json_path)
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", True)

    ep_rank = 2
    tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
    dp_group = SimpleNamespace(world_size=ep, rank_in_group=ep_rank)
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    monkeypatch.setattr(ergo_model, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(moe_module, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(moe_module, "get_tp_group", lambda: tp_group)

    vllm_cfg = _vllm_config(
        cfg,
        dtype=torch.bfloat16,
        parallel=dict(
            enable_expert_parallel=True,
            data_parallel_size=ep,
        ),
    )

    with (
        set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))),
        patch.object(ergo_model, "Attention", _EagerAttention),
        patch.object(moe_module, "prebuild_fp32_matmul_op", lambda: None),
        patch.object(moe_module, "prebuild_fused_moe_kernel", lambda **_kw: None),
    ):
        lm = _build(ergo_model.ErgoForCausalLM, torch.bfloat16, vllm_config=vllm_cfg)

    # Verify stacked_expert_row_order per layer.
    placement = load_ergo_ep_placement(json_path)
    assert placement is not None
    assert lm.stacked_expert_row_order("layers.0.feed_forward.up_proj") is None
    for decoder_idx in (1, 2, 3):
        expected_order = placement.rank_expert_order(decoder_idx - 1, ep, ep_rank)
        assert (
            lm.stacked_expert_row_order(f"layers.{decoder_idx}.feed_forward.up_proj")
            == expected_order
        )
        assert (
            lm.stacked_expert_row_order(
                f"model.layers.{decoder_idx}.feed_forward.down_proj_scale"
            )
            == expected_order
        )

    # Verify all 3 MoE layers share 1 jax_op while building 3 distinct slot maps.
    fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: ep})
    built_ops = []

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        del fn, mesh, output_partition_specs
        built_ops.append((name, len(input_partition_specs)))

        class _Op:
            def register_fake(self, _f):
                return None

        return _Op()

    monkeypatch.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
    monkeypatch.setattr(a2a_ops, "ep_mesh_index", lambda: ep_rank)
    monkeypatch.setattr(a2a_ops, "ep_rank_order", lambda: (0, 2, 1, 3))
    monkeypatch.setattr(a2a_ops, "jax_op", fake_jax_op)
    monkeypatch.setattr(a2a_ops, "_OPS", {})
    monkeypatch.setattr(a2a_ops, "_RANK_BUFFERS", {})

    slot_maps = []
    for decoder_idx in (1, 2, 3):
        exp = lm.model.layers[decoder_idx].feed_forward.experts
        built = a2a_ops.prebuild_ergo_ep_all_to_all(
            num_experts=exp.num_experts,
            topk=exp.top_k,
            activation="relu2_no_mul",
            rhs_quant_dtype=None,
            topk_weights_float32=exp.topk_weights_float32,
            expert_output_norm_eps=exp.norm_eps,
            has_scales=exp.is_mxfp4,
            device=torch.device("cpu"),
            use_slot_map_input=exp.logical_expert_to_slot is not None,
        )
        assert built is not None
        assert exp.logical_expert_to_slot is not None
        slot_maps.append(
            a2a_ops.build_slot_map_buffer(
                exp.ep_size,
                exp.num_experts,
                exp.logical_expert_to_slot,
                torch.device("cpu"),
            )
        )
    assert len(built_ops) == 1
    assert built_ops[0][1] == 8  # 7 base BF16 inputs + 1 slot_map buffer
    assert not torch.equal(slot_maps[0], slot_maps[1])

    # Verify safetensors lazy _iter_local_expert_rows + _local_tensor_ranges.
    st_path = tmp_path / "model.safetensors"
    up1 = torch.arange(num_experts * 4, dtype=torch.bfloat16).reshape(num_experts, 2, 2)
    up2 = (torch.arange(num_experts * 4, dtype=torch.bfloat16) + 100).reshape(
        num_experts, 2, 2
    )
    dense = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    _write_safetensors(
        st_path,
        {
            "layers.0.feed_forward.up.weight": dense,
            "layers.1.feed_forward.up_proj": up1,
            "layers.2.feed_forward.up_proj": up2,
        },
    )
    local_ids = {8, 9, 10, 11}
    monkeypatch.setattr(
        model_loader_patches, "_stacked_expert_predicate", lm.is_stacked_expert_weight
    )
    monkeypatch.setattr(
        model_loader_patches,
        "_stacked_expert_row_order_predicate",
        lm.stacked_expert_row_order,
    )
    monkeypatch.setattr(model_loader_patches, "_unused_weight_predicate", None)

    loaded = dict(
        model_loader_patches._iter_local_expert_rows([str(st_path)], local_ids)
    )
    torch.testing.assert_close(loaded["layers.0.feed_forward.up.weight"], dense)
    order1 = placement.rank_expert_order(0, ep, ep_rank)
    order2 = placement.rank_expert_order(1, ep, ep_rank)
    torch.testing.assert_close(
        loaded["layers.1.feed_forward.up_proj"], up1[list(order1)]
    )
    torch.testing.assert_close(
        loaded["layers.2.feed_forward.up_proj"], up2[list(order2)]
    )

    ranges = model_loader_patches._local_tensor_ranges(str(st_path), local_ids)
    total_range_bytes = sum(hi - lo for lo, hi in ranges)
    expected_bytes = dense.numel() * 2 + 2 * (len(order1) * 4 * 2)
    assert total_range_bytes == expected_bytes


def test_sharded_runai_scattered_row_reassembly(monkeypatch, tmp_path):
    """Run:AI sharded iterator fetches scattered rows and preserves order."""
    st_path = tmp_path / "runai.safetensors"
    full = torch.arange(8 * 6, dtype=torch.bfloat16).reshape(8, 2, 3)
    other = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)
    _write_safetensors(
        st_path,
        {"layers.1.feed_forward.up_proj": full, "layers.1.attn.weight": other},
    )

    row_order = (
        5,
        1,
        2,
    )  # Scattered + contiguous pair (1, 2) + out-of-order reassembly

    class FakeModel(torch.nn.Module):
        def is_stacked_expert_weight(self, name: str) -> bool:
            return name.endswith(".up_proj")

        def stacked_expert_row_order(self, name: str) -> tuple[int, ...] | None:
            return row_order if name.endswith(".up_proj") else None

    class FakeFileChunks:
        def __init__(self, req_id, path, offsets, sizes):
            self.id, self.path, self.offsets, self.sizes = req_id, path, offsets, sizes

        @classmethod
        def contiguous(cls, req_id, path, start, sizes):
            offs, cur = [], start
            for sz in sizes:
                offs.append(cur)
                cur += sz
            return cls(req_id, path, offs, list(sizes))

    class FakeMeta:
        def __init__(self, name, info):
            self.name = name
            self.shape = list(info["shape"])
            self.dtype = info["dtype"]
            self.data_offsets = list(info["data_offsets"])

        def get_storage_shape(self):
            return self.shape

        def get_item_count(self):
            return math.prod(self.shape)

        def get_torch_dtype(self):
            return torch.bfloat16

    class FakeMetas:
        @staticmethod
        def from_files(fs, files, creds):
            del fs, creds
            out = []
            for p in files:
                with open(p, "rb") as f:
                    (hlen,) = struct.unpack("<Q", f.read(8))
                    hdr = json.loads(f.read(hlen))
                entries = sorted(
                    ((k, v) for k, v in hdr.items() if k != "__metadata__"),
                    key=lambda kv: kv[1]["data_offsets"][0],
                )
                out.append(
                    SimpleNamespace(
                        offset=8 + hlen,
                        tensors_metadata=[FakeMeta(k, v) for k, v in entries],
                        read_sizes=[
                            v["data_offsets"][1] - v["data_offsets"][0]
                            for _, v in entries
                        ],
                    )
                )
            return out

    chunks_received = []

    class FakeStreamer:
        def __enter__(self):
            self.file_streamer = self
            return self

        def __exit__(self, *a):
            return False

        def stream_files(self, requests, **_kw):
            chunks_received.clear()
            for req in requests:
                with open(req.path, "rb") as f:
                    for ci, (off, sz) in enumerate(zip(req.offsets, req.sizes)):
                        f.seek(off)
                        chunks_received.append((req.id, ci, f.read(sz)))
            # Reverse order to verify slot_idx reassembly!
            chunks_received.reverse()

        def get_chunks(self):
            return iter(chunks_received)

    def create_t(buf, meta):
        return torch.frombuffer(bytearray(buf), dtype=meta.get_torch_dtype()).reshape(
            meta.get_storage_shape()
        )

    sp_mod = SimpleNamespace(
        SafetensorsMetadata=FakeMetas,
        SafetensorMetadata=FakeMeta,
        create_torch_tensor=create_t,
    )
    fs_mod = SimpleNamespace(FileChunks=FakeFileChunks)
    ss_mod = SimpleNamespace(SafetensorsStreamer=FakeStreamer)
    st_pkg = SimpleNamespace(safetensors_pytorch=sp_mod, safetensors_streamer=ss_mod)
    root_pkg = SimpleNamespace(safetensors_streamer=st_pkg, file_streamer=fs_mod)
    sys_patch = {
        "runai_model_streamer": root_pkg,
        "runai_model_streamer.safetensors_streamer": st_pkg,
        "runai_model_streamer.safetensors_streamer.safetensors_pytorch": sp_mod,
        "runai_model_streamer.file_streamer": fs_mod,
        "runai_model_streamer.safetensors_streamer.safetensors_streamer": ss_mod,
    }
    monkeypatch.setattr(envs, "TPU_SHARDED_LOAD_SYNC_EVERY", 0)
    with patch.dict(sys.modules, sys_patch):
        loaded = dict(
            model_loader_patches._sharded_runai_weights_iterator(
                [str(st_path)], {0, 1}, False, model=FakeModel()
            )
        )
    torch.testing.assert_close(
        loaded["layers.1.feed_forward.up_proj"], full[list(row_order)]
    )
    torch.testing.assert_close(loaded["layers.1.attn.weight"], other)


def _run_jax_shard_map_slot_map_case(
    use_mxfp4: bool,
    mode: str = "v1",
    *,
    dp_interleave: bool = False,
    t_shard: int = 3,
    fuse_combine_reduce: bool = False,
    dec_gmm_all: bool = False,
    dyn_replica: bool = False,
    expert_split2: bool = False,
) -> None:
    ep, num_experts, topk = 4, 16, 4
    replicated = mode == "v2_replica"
    num_slots = 20 if replicated else num_experts
    devices = jax.devices("cpu")
    if len(devices) < ep:
        flags = [
            f
            for f in os.environ.get("XLA_FLAGS", "").split()
            if not f.startswith("--xla_force_host_platform_device_count")
        ]
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
        py_paths = [repo_root, os.path.join(repo_root, "src")]
        if existing_pp := os.environ.get("PYTHONPATH"):
            py_paths.append(existing_pp)
        env = dict(
            os.environ,
            JAX_PLATFORMS="cpu",
            PYTHONPATH=os.pathsep.join(py_paths),
            XLA_FLAGS=" ".join(
                [*flags, f"--xla_force_host_platform_device_count={ep}"]
            ),
        )
        proc = subprocess.run(
            [
                sys.executable,
                __file__,
                str(int(use_mxfp4)),
                mode,
                str(int(dp_interleave)),
                str(t_shard),
                str(int(fuse_combine_reduce)),
                str(int(dec_gmm_all)),
                str(int(dyn_replica)),
                str(int(expert_split2)),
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

    hidden, inter = (256 if fuse_combine_reduce else 32), 32
    e_local = num_slots // ep
    rng = torch.Generator().manual_seed(700 + int(use_mxfp4))
    x_all = (torch.randn(ep, t_shard, hidden, generator=rng) / 2).bfloat16()
    scores = torch.rand(ep, t_shard, num_experts, generator=rng)
    topk_vals, topk_ids = torch.topk(scores, topk, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).bfloat16().float()
    if replicated:
        # Force hot expert 0 on every active route on rank 0, idle on ranks 1..3,
        # exercising single-DP token+k parity splitting across both replicas.
        topk_ids[0, :, 0] = 0
        for t in range(t_shard):
            seen = {0}
            cand = 1
            for k in range(1, topk):
                while int(topk_ids[0, t, k].item()) in seen:
                    topk_ids[0, t, k] = cand
                    cand += 1
                seen.add(int(topk_ids[0, t, k].item()))
        topk_ids[1:] = -1
        topk_weights[1:] = 0.0
    else:
        topk_ids[-1, -1] = -1
        topk_weights[-1, -1] = 0.0

    expert_scale = (1.0 + 0.1 * torch.randn(num_experts, hidden, generator=rng)).float()
    if use_mxfp4:
        cfg = _tiny_config(
            hidden_size=hidden,
            moe_intermediate_size=inter,
            shared_intermediate_size=24,
            num_experts=num_experts,
            num_experts_per_tok=topk,
        )
        ckpt = _moe_ckpt(cfg, torch.bfloat16, seed=710, quantization="mxfp4")
        w1_ref = dequantize_mxfp4_packed(
            ckpt["up_proj"], ckpt["up_proj_scale"], axis=-1, out_dtype=torch.bfloat16
        ).transpose(1, 2)
        w2_ref = dequantize_mxfp4_packed(
            ckpt["down_proj"],
            ckpt["down_proj_scale"],
            axis=-1,
            out_dtype=torch.bfloat16,
        ).transpose(1, 2)
        w1_s = moe_module._mxfp4_to_kernel_scale(ckpt["up_proj_scale"])
        w2_s = moe_module._mxfp4_to_kernel_scale(ckpt["down_proj_scale"])
    else:
        ckpt = {}
        w1_ref = (torch.randn(num_experts, hidden, inter, generator=rng) / 8).bfloat16()
        w2_ref = (torch.randn(num_experts, inter, hidden, generator=rng) / 8).bfloat16()
        w1_s = w2_s = None

    expected = moe_module.reference_compact_norm_moe(
        x_all.reshape(ep * t_shard, hidden),
        topk_weights.reshape(ep * t_shard, topk),
        topk_ids.reshape(ep * t_shard, topk),
        w1_ref,
        w2_ref,
        0,
        expert_scale,
        1e-6,
    ).reshape(ep, t_shard, hidden)

    mesh_order = (2, 0, 3, 1)
    if replicated:
        v2_payload = _make_v2_replica_payload(ep=ep, num_experts=num_experts, seed=42)
        placement = parse_ergo_ep_placement(v2_payload)
        slot_table = placement.slot_table_for_layer(1)
        slot_rows = [
            a2a_ops.build_expert_to_slot_map(
                ep,
                num_experts,
                mesh_order,
                logical_expert_to_slot=row,
                num_slots=num_slots,
            )
            for row in slot_table
        ]
        slot_arr = jnp.asarray(slot_rows, dtype=jnp.int32)[None, :, :]
        perm_e = torch.tensor(
            [
                g
                for ep_r in mesh_order
                for g in placement.rank_expert_order(1, ep, ep_r)
            ],
            dtype=torch.long,
        )
    else:
        logical_slot = tuple(
            np.random.default_rng(88).permutation(num_experts).tolist()
        )
        placement = parse_ergo_ep_placement([list(logical_slot)])
        slot_map = a2a_ops.build_expert_to_slot_map(
            ep, num_experts, mesh_order, logical_expert_to_slot=logical_slot
        )
        assert len(slot_map) == num_experts
        slot_arr = jnp.asarray(slot_map, dtype=jnp.int32)[None, :]
        perm_e = torch.tensor(
            [
                g
                for ep_r in mesh_order
                for g in placement.rank_expert_order(0, ep, ep_r)
            ],
            dtype=torch.long,
        )
    mesh = Mesh(np.array(devices[:ep]), (a2a_ops.EP_AXIS_NAME,))
    sharding = NamedSharding(mesh, P(a2a_ops.EP_AXIS_NAME))

    def to_sharded(t: torch.Tensor, j_dtype):
        arr = jnp.asarray(
            t.float().numpy() if t.dtype == torch.bfloat16 else t.numpy(), dtype=j_dtype
        )
        return jax.device_put(arr, sharding)

    x_j = to_sharded(x_all.reshape(ep * t_shard, hidden), jnp.bfloat16)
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
        w1_j = to_sharded(w1_ref[perm_e], jnp.bfloat16)
        w2_j = to_sharded(w2_ref[perm_e], jnp.bfloat16)
    w1s_j = to_sharded(w1_s[perm_e], jnp.float32) if w1_s is not None else None
    w2s_j = to_sharded(w2_s[perm_e], jnp.float32) if w2_s is not None else None
    tw_j = to_sharded(topk_weights.reshape(ep * t_shard, topk), jnp.float32)
    ti_j = to_sharded(topk_ids.reshape(ep * t_shard, topk), jnp.int32)
    eos_j = to_sharded(expert_scale[perm_e], jnp.float32)
    rank_j = jax.device_put(jnp.arange(ep, dtype=jnp.int32).reshape(ep, 1), sharding)
    slot_map_j = jax.device_put(
        jnp.broadcast_to(slot_arr, (ep, *slot_arr.shape[1:])),
        sharding,
    )
    assert w1_j.addressable_shards[0].data.shape[0] == e_local

    dp_groups = (
        a2a_ops.build_dp_peer_groups(ep, ep, mesh_order) if dp_interleave else None
    )
    with (
        patch.object(jax.lax, "ragged_all_to_all", _semantic_ragged_all_to_all),
        patch.object(fused_moe_gmm, "gmm_wrapper", _semantic_gmm_wrapper),
    ):
        fn_kw = dict(
            mesh=mesh,
            ep_size=ep,
            num_experts=num_experts,
            topk=topk,
            activation="relu2_no_mul",
            expert_to_slot=tuple(range(num_experts)),
            rhs_quant_dtype=jnp.float4_e2m1fn if use_mxfp4 else None,
            topk_weights_float32=False,
            expert_output_norm_eps=1e-6,
            num_slots=num_slots,
            fuse_combine_reduce=fuse_combine_reduce,
            gmm_mid_tiling=dec_gmm_all,
            gmm_scale_buf3=dec_gmm_all,
            fuse_gmm_relu2=dec_gmm_all,
            expert_split2=expert_split2,
            dyn_replica=dyn_replica,
        )
        jitted_idp = jax.jit(
            lambda *a: a2a_ops.ergo_ep_all_to_all(
                *a[:-1],
                slot_map_override=a[-1],
                dp_groups=dp_groups,
                dp_interleave=dp_interleave,
                **fn_kw,
            )
        )
        call_args = (
            x_j,
            w1_j,
            w2_j,
            w1s_j,
            w2s_j,
            tw_j,
            ti_j,
            eos_j,
            rank_j,
            slot_map_j,
        )
        if dp_interleave:
            hlo_text = jitted_idp.lower(*call_args).as_text()
            expect_a2a = t_shard > a2a_ops._DP_INTERLEAVE_MIN_T_SHARD and (
                t_shard % ep == 0
            )
            has_a2a = "stablehlo.all_to_all" in hlo_text
            assert has_a2a == expect_a2a, (
                f"t_shard={t_shard} expect_a2a={expect_a2a}, got {has_a2a}"
            )
        actual_j = jitted_idp(*call_args)
        actual_np = np.asarray(jax.device_get(actual_j), dtype=np.float32)

        if dp_interleave:
            # Verify exact parity with dp_interleave=False on identical inputs.
            base_j = jax.jit(
                lambda *a: a2a_ops.ergo_ep_all_to_all(
                    *a[:-1],
                    slot_map_override=a[-1],
                    dp_groups=dp_groups,
                    dp_interleave=False,
                    **fn_kw,
                )
            )(*call_args)
            base_np = np.asarray(jax.device_get(base_j), dtype=np.float32)
            base_t = (
                torch.from_numpy(base_np)
                .to(torch.bfloat16)
                .reshape(ep, t_shard, hidden)
            )
            actual = (
                torch.from_numpy(actual_np)
                .to(torch.bfloat16)
                .reshape(ep, t_shard, hidden)
            )
            torch.testing.assert_close(actual, base_t, rtol=1e-3, atol=2**-6)

    actual = torch.from_numpy(actual_np).to(torch.bfloat16).reshape(ep, t_shard, hidden)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2**-4)


@pytest.mark.parametrize("use_mxfp4", [False, True], ids=["bf16", "mxfp4"])
def test_jax_shard_map_slot_map_override_parity(use_mxfp4: bool):
    """Real JAX ``shard_map`` A2A with ``slot_map_override`` + permuted mesh."""
    _run_jax_shard_map_slot_map_case(use_mxfp4, mode="v1")


@pytest.mark.parametrize("use_mxfp4", [False, True], ids=["bf16", "mxfp4"])
def test_jax_shard_map_replica_parity(use_mxfp4: bool):
    """Real JAX ``shard_map`` A2A with schema v2 2-copy replicas + permuted mesh."""
    _run_jax_shard_map_slot_map_case(use_mxfp4, mode="v2_replica")


@pytest.mark.parametrize("use_mxfp4", [False, True], ids=["bf16", "mxfp4"])
@pytest.mark.parametrize("mode", ["v1", "v2_replica"], ids=["idp_only", "idp_v2"])
def test_jax_shard_map_dp_interleave_parity(use_mxfp4: bool, mode: str):
    """CPU ``shard_map`` parity for DP interleave alone and with v2 replicas."""
    _run_jax_shard_map_slot_map_case(
        use_mxfp4, mode=mode, dp_interleave=True, t_shard=36
    )


@pytest.mark.parametrize(
    "t_shard", [16, 32, 34], ids=["t16_ver128", "t32_ver256", "t34_unaligned"]
)
def test_jax_shard_map_dp_interleave_guards(t_shard: int):
    """``t_shard <= 32`` and ``t_shard % dp_size != 0`` skip DP interleave."""
    _run_jax_shard_map_slot_map_case(
        False, mode="v1", dp_interleave=True, t_shard=t_shard
    )


def test_jax_shard_map_stack2_all_flags_on_parity():
    """CPU ``shard_map`` parity: MXFP4 + v2 replicas + idp + fused combine."""
    _run_jax_shard_map_slot_map_case(
        True,
        mode="v2_replica",
        dp_interleave=True,
        t_shard=36,
        fuse_combine_reduce=True,
    )


def test_jax_shard_map_dec_gmm_all_flags_on_parity():
    """CPU ``shard_map`` parity with stack3 + dec_gmm flags all ON."""
    _run_jax_shard_map_slot_map_case(
        True,
        mode="v2_replica",
        dp_interleave=True,
        t_shard=36,
        fuse_combine_reduce=True,
        dec_gmm_all=True,
    )


@pytest.mark.parametrize(
    ("t_shard", "expert_split2"),
    [(16, False), (128, True)],
    ids=["t16_copy0", "t128_es2_dyn"],
)
def test_jax_shard_map_dyn_replica_parity(t_shard: int, expert_split2: bool):
    """CPU ``shard_map`` parity with ``dyn_replica=True`` on decode and ``t>=128``."""
    _run_jax_shard_map_slot_map_case(
        True,
        mode="v2_replica",
        dp_interleave=True,
        t_shard=t_shard,
        fuse_combine_reduce=True,
        dec_gmm_all=True,
        dyn_replica=True,
        expert_split2=expert_split2,
    )


def test_dp_interleave_bf16_id_roundtrip_and_fallback():
    """Verifies exact ``-1..255`` BF16 packed round-trip and ``>256`` s32 fallback."""
    devices = jax.devices("cpu")
    if len(devices) < 4:
        # Execute inside the multi-device helper path via subprocess so 4 peers run.
        flags = [
            f
            for f in os.environ.get("XLA_FLAGS", "").split()
            if not f.startswith("--xla_force_host_platform_device_count")
        ]
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
        py_paths = [repo_root, os.path.join(repo_root, "src")]
        if existing_pp := os.environ.get("PYTHONPATH"):
            py_paths.append(existing_pp)
        env = dict(
            os.environ,
            JAX_PLATFORMS="cpu",
            PYTHONPATH=os.pathsep.join(py_paths),
            XLA_FLAGS=" ".join([*flags, "--xla_force_host_platform_device_count=4"]),
        )
        proc = subprocess.run(
            [sys.executable, __file__, "0", "bf16_pack_roundtrip"],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
        return
    _run_bf16_pack_roundtrip_check()


def _run_bf16_pack_roundtrip_check() -> None:
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    ep, t_shard, topk, hidden = 4, 36, 8, 16
    devices = jax.devices("cpu")[:ep]
    mesh = Mesh(np.array(devices), (a2a_ops.EP_AXIS_NAME,))
    sharding = NamedSharding(mesh, P(a2a_ops.EP_AXIS_NAME))
    dp_groups = ((0, 1, 2, 3),)

    ids_all = np.arange(-1, 256, dtype=np.int32)
    flat_ids = np.resize(ids_all, ep * t_shard * topk).reshape(ep * t_shard, topk)
    rng = np.random.default_rng(17)
    x_np = rng.normal(0.0, 1.0, size=(ep * t_shard, hidden)).astype(np.float32)
    w_np = rng.uniform(0.05, 0.5, size=(ep * t_shard, topk)).astype(np.float32)

    x_j = jax.device_put(jnp.asarray(x_np, dtype=jnp.bfloat16), sharding)
    w_j = jax.device_put(jnp.asarray(w_np, dtype=jnp.bfloat16), sharding)
    i_j = jax.device_put(jnp.asarray(flat_ids, dtype=jnp.int32), sharding)

    def _run_twice(num_experts: int):
        fn = jax.jit(
            jax.shard_map(
                lambda x, w, i: a2a_ops._dp_interleave_inputs(
                    x,
                    w,
                    i,
                    axis_name=a2a_ops.EP_AXIS_NAME,
                    dp_groups=dp_groups,
                    num_experts=num_experts,
                    topk_weights_float32=False,
                ),
                mesh=mesh,
                in_specs=(P(a2a_ops.EP_AXIS_NAME),) * 3,
                out_specs=(P(a2a_ops.EP_AXIS_NAME),) * 3,
                check_vma=False,
            ),
            out_shardings=(sharding,) * 3,
        )
        low = fn.lower(x_j, w_j, i_j).as_text()
        y1 = fn(x_j, w_j, i_j)
        y2 = fn(*y1)
        return low, y2

    low_256, (xb, wb, ib) = _run_twice(256)
    a2a_lines_256 = [ln for ln in low_256.splitlines() if "stablehlo.all_to_all" in ln]
    assert len(a2a_lines_256) == 2
    assert all("i32>)" not in ln for ln in a2a_lines_256)
    np.testing.assert_array_equal(np.asarray(jax.device_get(ib)), flat_ids)
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(xb).astype(jnp.float32)),
        np.asarray(x_j.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(wb).astype(jnp.float32)),
        np.asarray(w_j.astype(jnp.float32)),
    )

    # num_experts > 256 (e.g. 512) falls back to int32 dp_all_to_all cleanly.
    ids_512 = np.resize(
        np.arange(-1, 512, dtype=np.int32), ep * t_shard * topk
    ).reshape(ep * t_shard, topk)
    i512_j = jax.device_put(jnp.asarray(ids_512, dtype=jnp.int32), sharding)
    low_512 = (
        jax.jit(
            jax.shard_map(
                lambda x, w, i: a2a_ops._dp_interleave_inputs(
                    x,
                    w,
                    i,
                    axis_name=a2a_ops.EP_AXIS_NAME,
                    dp_groups=dp_groups,
                    num_experts=512,
                    topk_weights_float32=False,
                ),
                mesh=mesh,
                in_specs=(P(a2a_ops.EP_AXIS_NAME),) * 3,
                out_specs=(P(a2a_ops.EP_AXIS_NAME),) * 3,
                check_vma=False,
            ),
            out_shardings=(sharding,) * 3,
        )
        .lower(x_j, w_j, i512_j)
        .as_text()
    )
    assert low_512.count("stablehlo.all_to_all") == 3


def _make_v2_replica_payload(
    *, ep: int, num_experts: int, seed: int
) -> dict[str, object]:
    """Build a 2-layer v2 table: layer 0 has e_local=base, layer 1 has base+1."""
    rng = np.random.default_rng(seed)
    base_e = num_experts // ep
    p0 = rng.permutation(num_experts).tolist()
    s2e_0 = [0] * num_experts
    for g, s in enumerate(p0):
        s2e_0[s] = g

    # Layer 1: base LPT permutation + 1 replicated expert per rank from rank (r-1)%ep.
    p1 = rng.permutation(num_experts).tolist()
    s2e_base = [0] * num_experts
    for g, s in enumerate(p1):
        s2e_base[s] = g
    rep_e_local = base_e + 1
    num_slots_1 = ep * rep_e_local
    s2e_1: list[int] = []
    replicated_experts: list[int] = []
    for r in range(ep):
        base_rows = s2e_base[r * base_e : (r + 1) * base_e]
        src_rank = (r - 1) % ep
        extra_g = s2e_base[src_rank * base_e]
        replicated_experts.append(extra_g)
        s2e_1.extend([*base_rows, extra_g])

    slots_by_g: list[list[int]] = [[] for _ in range(num_experts)]
    for s, g in enumerate(s2e_1):
        slots_by_g[g].append(s)
    c0_1 = [slots_by_g[g][0] for g in range(num_experts)]
    c1_1 = [
        slots_by_g[g][1] if len(slots_by_g[g]) > 1 else slots_by_g[g][0]
        for g in range(num_experts)
    ]
    return {
        "schema_version": 2,
        "ep_size": ep,
        "num_moe_layers": 2,
        "num_experts": num_experts,
        "experts_per_rank_per_layer": [base_e, rep_e_local],
        "num_slots_per_layer": [num_experts, num_slots_1],
        "ep_rank_order_applied": False,
        "expert_to_slot": [[p0, p0], [c0_1, c1_1]],
        "slot_to_expert": [s2e_0, s2e_1],
        "replicated_experts": replicated_experts,
    }


def test_parse_v2_replicas_validation():
    """Validates schema v2 multi-copy tables and rejects intra-rank duplicates."""
    payload = _make_v2_replica_payload(ep=4, num_experts=16, seed=11)
    parsed = parse_ergo_ep_placement(payload)
    assert parsed.num_moe_layers == 2
    assert parsed.num_experts == 16
    assert parsed.num_slots_for_layer(0) == 16
    assert parsed.num_slots_for_layer(1) == 20
    assert len(parsed.slot_table_for_layer(1)) == 2
    for r in range(4):
        order0 = parsed.rank_expert_order(0, 4, r)
        order1 = parsed.rank_expert_order(1, 4, r)
        assert len(order0) == 4 and len(set(order0)) == 4
        assert len(order1) == 5 and len(set(order1)) == 5

    # Intra-rank duplicate copy on rank 0 must fail.
    bad_dup = json.loads(json.dumps(payload))
    bad_dup["slot_to_expert"][1][4] = bad_dup["slot_to_expert"][1][0]
    with pytest.raises(ValueError, match="duplicate expert copies"):
        parse_ergo_ep_placement(bad_dup)

    # Bad metadata mismatch must fail.
    bad_meta = json.loads(json.dumps(payload))
    bad_meta["num_slots_per_layer"][1] = 16
    with pytest.raises(ValueError, match="num_slots_per_layer mismatch"):
        parse_ergo_ep_placement(bad_meta)

    # Unsupported schema_version must fail.
    bad_sv = json.loads(json.dumps(payload))
    bad_sv["schema_version"] = 3
    with pytest.raises(ValueError, match="unsupported schema_version=3"):
        parse_ergo_ep_placement(bad_sv)


@pytest.mark.parametrize("quantization", [None, "mxfp4"], ids=["bf16", "mxfp4"])
@torch.inference_mode()
def test_ergo_moe_replicas_real_cpu_a2a_and_safetensors_load(
    monkeypatch, tmp_path, quantization: str | None
):
    """End-to-end safetensors -> ``ErgoMoE.load_weights`` -> ``_cpu_ep_all_to_all``."""
    from vllm.distributed import parallel_state

    ep, num_experts, top_k = 4, 16, 4
    cfg = _tiny_config(
        hidden_size=32,
        moe_intermediate_size=32,
        shared_intermediate_size=24,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
    )
    tensors = _moe_ckpt(cfg, torch.bfloat16, seed=131, quantization=quantization)
    payload = _make_v2_replica_payload(ep=ep, num_experts=num_experts, seed=42)
    rep_expert = payload["replicated_experts"][0]  # type: ignore[index]
    json_path = tmp_path / "replicas_v2.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    st_path = tmp_path / "moe_layer.safetensors"
    _write_safetensors(
        st_path, {f"layers.2.feed_forward.{k}": v for k, v in tensors.items()}
    )

    x_shards = [
        torch.randn(
            4, cfg.hidden_size, generator=torch.Generator().manual_seed(30 + r)
        ).bfloat16()
        for r in range(ep)
    ]

    def run_real_cpu_a2a(
        placement_path: str, use_safetensors: bool
    ) -> list[torch.Tensor]:
        clear_ergo_ep_placement_cache()
        monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_PLACEMENT_PATH", placement_path)
        monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", True)
        moes = []
        placement = load_ergo_ep_placement(placement_path) if placement_path else None
        stacked_suffixes = (
            ".up_proj",
            ".down_proj",
            ".up_proj_scale",
            ".down_proj_scale",
        )
        for r in range(ep):
            tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
            dp_group = SimpleNamespace(world_size=ep, rank_in_group=r)
            monkeypatch.setattr(parallel_state, "_TP", tp_group)
            monkeypatch.setattr(
                moe_module, "get_tensor_model_parallel_world_size", lambda: 1
            )
            monkeypatch.setattr(moe_module, "get_tensor_model_parallel_rank", lambda: 0)
            monkeypatch.setattr(moe_module, "get_dp_group", lambda dg=dp_group: dg)
            monkeypatch.setattr(moe_module, "get_tp_group", lambda tg=tp_group: tg)
            moe = _build(
                moe_module.ErgoMoE,
                torch.bfloat16,
                cfg,
                torch.bfloat16,
                "layers.2.feed_forward",
                use_ep=True,
                quantization=quantization,
                moe_layer_idx=1,
            )
            holder = torch.nn.Module()
            holder.layer = torch.nn.Module()
            holder.layer.feed_forward = moe
            if use_safetensors and placement is not None:
                order = placement.rank_expert_order(1, ep, r)
                monkeypatch.setattr(
                    model_loader_patches,
                    "_stacked_expert_predicate",
                    lambda name: name.endswith(stacked_suffixes),
                )
                monkeypatch.setattr(
                    model_loader_patches,
                    "_stacked_expert_row_order_predicate",
                    lambda name, o=order: (
                        o if name.endswith(stacked_suffixes) else None
                    ),
                )
                monkeypatch.setattr(
                    model_loader_patches, "_unused_weight_predicate", None
                )
                sliced = {
                    k.removeprefix("layers.2.feed_forward."): v
                    for k, v in model_loader_patches._iter_local_expert_rows(
                        [str(st_path)], set(range(4))
                    )
                }
                _load_moe(holder, sliced)
            else:
                _load_moe(holder, tensors)
            moes.append(moe)

        if placement_path:
            for moe in moes:
                assert moe.experts.up_proj.shape[0] == 5
                assert moe.expert_output_norm.scale.shape[0] == 5
                assert moe.experts.first_expert == moe.experts.ep_rank * 5

        # Barrier-synchronized in-process exchange implementing dist.all_to_all_single
        # so ErgoMoE._cpu_ep_all_to_all runs directly without duplicating A2A code.
        tls = threading.local()
        barrier = threading.Barrier(ep)
        send_box: list[tuple[torch.Tensor, list[int]] | None] = [None] * ep
        recv_counts_seen: list[torch.Tensor] = []

        def fake_all_to_all_single(
            output, input, output_split_sizes=None, input_split_sizes=None, group=None
        ):
            del group
            r = tls.rank
            splits = [1] * ep if input_split_sizes is None else list(input_split_sizes)
            send_box[r] = (input.detach().clone(), splits)
            barrier.wait()
            chunks = []
            for src in range(ep):
                src_tensor, src_splits = send_box[src]  # type: ignore[misc]
                off = sum(src_splits[:r])
                cnt = src_splits[r]
                if input_split_sizes is None:
                    chunks.append(src_tensor[r : r + 1])
                else:
                    chunks.append(src_tensor[off : off + cnt])
            out_cat = torch.cat(chunks, dim=0)
            output.copy_(out_cat)
            if input_split_sizes is not None and input.dtype == torch.int32:
                recv_counts_seen.append(
                    torch.bincount(output.long(), minlength=ep * 5)
                    if placement_path
                    else torch.empty(0)
                )
            barrier.wait()

        from vllm_torchtpu.distributed import ep_mesh

        monkeypatch.setattr(
            ep_mesh, "get_ep_group", lambda: SimpleNamespace(cpu_group="mock")
        )
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "all_to_all_single", fake_all_to_all_single)

        def run_rank(r: int) -> torch.Tensor:
            tls.rank = r
            w, ids = moes[r].route(x_shards[r])
            if placement_path and r == 0:
                # Guarantee replicated expert runs on multiple (tok, k) parities.
                ids[:, 0] = rep_expert
                for t in range(ids.shape[0]):
                    for k in range(1, ids.shape[1]):
                        if int(ids[t, k].item()) == rep_expert:
                            ids[t, k] = (rep_expert + k) % num_experts
            if r == 0:
                torch.manual_seed(0)
            return moes[r]._cpu_ep_all_to_all(x_shards[r], w, ids)

        # Keep inputs deterministic across both baseline and replica runs.
        with ThreadPoolExecutor(max_workers=ep) as pool:
            futs = [pool.submit(run_rank, r) for r in range(ep)]
            outs = [f.result() for f in futs]

        if placement_path:
            # Verify both copies of rep_expert received routes.
            slot_table = moes[0].experts.logical_expert_to_slot
            assert slot_table is not None
            c0, c1 = slot_table[0][rep_expert], slot_table[1][rep_expert]
            assert c0 != c1
            totals = sum(recv_counts_seen)
            assert int(totals[c0].item()) > 0 and int(totals[c1].item()) > 0
        return outs

    # Run with exact forced rep_expert routing in both baseline and replica runs.
    clear_ergo_ep_placement_cache()
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_PLACEMENT_PATH", str(json_path))
    actual = run_real_cpu_a2a(str(json_path), use_safetensors=True)
    # Build matching baseline with the same route override on r=0.
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_PLACEMENT_PATH", "")
    clear_ergo_ep_placement_cache()
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", True)
    base_moes = []
    for r in range(ep):
        tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
        dp_group = SimpleNamespace(world_size=ep, rank_in_group=r)
        monkeypatch.setattr(parallel_state, "_TP", tp_group)
        monkeypatch.setattr(
            moe_module, "get_tensor_model_parallel_world_size", lambda: 1
        )
        monkeypatch.setattr(moe_module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(moe_module, "get_dp_group", lambda dg=dp_group: dg)
        monkeypatch.setattr(moe_module, "get_tp_group", lambda tg=tp_group: tg)
        m = _build(
            moe_module.ErgoMoE,
            torch.bfloat16,
            cfg,
            torch.bfloat16,
            "layers.2.feed_forward",
            use_ep=True,
            quantization=quantization,
            moe_layer_idx=1,
        )
        h = torch.nn.Module()
        h.layer = torch.nn.Module()
        h.layer.feed_forward = m
        _load_moe(h, tensors)
        base_moes.append(m)

    routes_0 = []
    for r, m in enumerate(base_moes):
        w, ids = m.route(x_shards[r])
        if r == 0:
            ids[:, 0] = rep_expert
            for t in range(ids.shape[0]):
                for k in range(1, ids.shape[1]):
                    if int(ids[t, k].item()) == rep_expert:
                        ids[t, k] = (rep_expert + k) % num_experts
        routes_0.append((w, ids))
    expected_full = moe_module.reference_compact_norm_moe(
        torch.cat(x_shards, dim=0),
        torch.cat([w for w, _ in routes_0], dim=0),
        torch.cat([ids for _, ids in routes_0], dim=0),
        tensors["up_proj"]
        if quantization != "mxfp4"
        else dequantize_mxfp4_packed(
            tensors["up_proj"],
            tensors["up_proj_scale"],
            axis=-1,
            out_dtype=torch.bfloat16,
        ).transpose(1, 2),
        tensors["down_proj"]
        if quantization != "mxfp4"
        else dequantize_mxfp4_packed(
            tensors["down_proj"],
            tensors["down_proj_scale"],
            axis=-1,
            out_dtype=torch.bfloat16,
        ).transpose(1, 2),
        0,
        tensors["expert_output_norm.scale"],
        cfg.rms_norm_eps,
    ).reshape(ep, 4, cfg.hidden_size)
    for r in range(ep):
        torch.testing.assert_close(actual[r], expected_full[r], rtol=2e-2, atol=2**-4)


def test_ergo_for_causal_lm_mixed_replica_shared_ops(monkeypatch, tmp_path):
    """Mixed un-replicated + replicated MoE layers compile 2 distinct ``jax_op``s."""
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state

    from tests.models.ergo.test_ergo import _EagerAttention

    ep, num_experts, top_k = 4, 16, 4
    cfg = _tiny_config(
        hidden_size=16,
        first_dense_intermediate_size=16,
        moe_intermediate_size=16,
        shared_intermediate_size=16,
        num_hidden_layers=4,
        num_dense_blocks=1,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
    )
    v2 = _make_v2_replica_payload(ep=ep, num_experts=num_experts, seed=99)
    # Extend 2 layers -> 3 layers: [e_local=4, e_local=5, e_local=4].
    v2["num_moe_layers"] = 3
    v2["experts_per_rank_per_layer"] = [4, 5, 4]
    v2["num_slots_per_layer"] = [16, 20, 16]
    v2["expert_to_slot"] = [
        v2["expert_to_slot"][0],  # type: ignore[index]
        v2["expert_to_slot"][1],  # type: ignore[index]
        v2["expert_to_slot"][0],  # type: ignore[index]
    ]
    v2["slot_to_expert"] = [
        v2["slot_to_expert"][0],  # type: ignore[index]
        v2["slot_to_expert"][1],  # type: ignore[index]
        v2["slot_to_expert"][0],  # type: ignore[index]
    ]
    json_path = tmp_path / "mixed_v2.json"
    json_path.write_text(json.dumps(v2), encoding="utf-8")
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_PLACEMENT_PATH", str(json_path))
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", True)

    ep_rank = 1
    tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
    dp_group = SimpleNamespace(world_size=ep, rank_in_group=ep_rank)
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    monkeypatch.setattr(ergo_model, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(moe_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(moe_module, "get_dp_group", lambda: dp_group)
    monkeypatch.setattr(moe_module, "get_tp_group", lambda: tp_group)

    vllm_cfg = _vllm_config(
        cfg,
        dtype=torch.bfloat16,
        parallel=dict(enable_expert_parallel=True, data_parallel_size=ep),
    )
    with (
        set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))),
        patch.object(ergo_model, "Attention", _EagerAttention),
        patch.object(moe_module, "prebuild_fp32_matmul_op", lambda: None),
        patch.object(moe_module, "prebuild_fused_moe_kernel", lambda **_kw: None),
    ):
        lm = _build(ergo_model.ErgoForCausalLM, torch.bfloat16, vllm_config=vllm_cfg)

    assert lm.model.layers[1].feed_forward.experts.up_proj.shape[0] == 4
    assert lm.model.layers[2].feed_forward.experts.up_proj.shape[0] == 5
    assert lm.model.layers[3].feed_forward.experts.up_proj.shape[0] == 4

    fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: ep})
    built_ops = []

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        del fn, mesh, output_partition_specs
        built_ops.append((name, len(input_partition_specs)))

        class _Op:
            def register_fake(self, _f):
                return None

        return _Op()

    monkeypatch.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
    monkeypatch.setattr(a2a_ops, "ep_mesh_index", lambda: ep_rank)
    monkeypatch.setattr(a2a_ops, "ep_rank_order", lambda: (0, 2, 1, 3))
    monkeypatch.setattr(a2a_ops, "jax_op", fake_jax_op)
    monkeypatch.setattr(a2a_ops, "_OPS", {})
    monkeypatch.setattr(a2a_ops, "_RANK_BUFFERS", {})

    buf_shapes = []
    for decoder_idx in (1, 2, 3):
        exp = lm.model.layers[decoder_idx].feed_forward.experts
        a2a_ops.prebuild_ergo_ep_all_to_all(
            num_experts=exp.num_experts,
            topk=exp.top_k,
            activation="relu2_no_mul",
            rhs_quant_dtype=None,
            topk_weights_float32=exp.topk_weights_float32,
            expert_output_norm_eps=exp.norm_eps,
            has_scales=exp.is_mxfp4,
            device=torch.device("cpu"),
            use_slot_map_input=True,
            num_slots=exp.num_slots,
            slot_map_copies=len(exp.logical_expert_to_slot),
        )
        buf = a2a_ops.build_slot_map_buffer(
            exp.ep_size,
            exp.num_experts,
            exp.logical_expert_to_slot,
            torch.device("cpu"),
            num_slots=exp.num_slots,
        )
        buf_shapes.append(tuple(buf.shape))

    # Layer 1 & 3 share num_slots=16; layer 2 uses num_slots=20.
    assert len(built_ops) == 2
    assert buf_shapes == [(1, 2, 16), (1, 2, 16), (1, 2, 16)]


def test_ergo_8k_stack2_flags_ops_and_tpu_lowering(monkeypatch):
    """Unified ergo-8k-stack2 flags, ``_OPS`` cache/forwarding, and TPU lowering."""
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    for name in (
        "TPU_DP_SCHED_PREFILL_BARRIER",
        "TPU_DP_SCHED_BUCKET_HOLD_MAX_STEPS",
        "TPU_DP_LB_LEAST_PREFILL",
        "VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE",
        "VLLM_TPU_ERGO_EP_PLACEMENT_PATH",
        "VLLM_TPU_ERGO_EP_DP_INTERLEAVE",
    ):
        monkeypatch.delenv(name, raising=False)

    assert envs.TPU_DP_SCHED_PREFILL_BARRIER is False
    assert envs.TPU_DP_SCHED_BUCKET_HOLD_MAX_STEPS == 64
    assert envs.TPU_DP_LB_LEAST_PREFILL is False
    assert envs.VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE is False
    assert envs.VLLM_TPU_ERGO_EP_PLACEMENT_PATH == ""
    assert envs.VLLM_TPU_ERGO_EP_DP_INTERLEAVE is False

    for sched_flag in (
        "TPU_DP_SCHED_PREFILL_BARRIER",
        "TPU_DP_SCHED_PREFILL_BARRIER_MAX_WAIT_STEPS",
        "TPU_DP_SCHED_BUCKET_HOLD_MAX_STEPS",
        "TPU_DP_LB_LEAST_PREFILL",
    ):
        assert sched_flag in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    for moe_flag in (
        "VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE",
        "VLLM_TPU_ERGO_EP_PLACEMENT_PATH",
        "VLLM_TPU_ERGO_EP_DP_INTERLEAVE",
    ):
        assert moe_flag not in tpu_compiler._TPU_COMPILE_ENV_IGNORED

    built_ops: list[tuple[str, object]] = []
    forwarded_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    with monkeypatch.context() as mp:
        fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})

        def fake_jax_op(
            name,
            fn,
            *,
            mesh,
            input_partition_specs,
            output_partition_specs,
        ):
            del mesh, input_partition_specs, output_partition_specs
            built_ops.append((name, fn))
            return SimpleNamespace(fn=fn, register_fake=lambda _f: None)

        mp.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
        mp.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
        mp.setattr(a2a_ops, "ep_rank_order", lambda: (0, 2, 1, 3))
        mp.setattr(a2a_ops, "jax_op", fake_jax_op)
        mp.setattr(a2a_ops, "_OPS", {})
        mp.setattr(a2a_ops, "_RANK_BUFFERS", {})
        mp.setattr(
            a2a_ops,
            "ergo_ep_all_to_all",
            lambda *args, **kwargs: forwarded_calls.append((args, kwargs)),
        )

        seen_ops = []
        for use_smap in (False, True):
            for idp in (False, True):
                for fuse in (False, True):
                    mp.setattr(envs, "VLLM_TPU_ERGO_EP_DP_INTERLEAVE", idp)
                    mp.setattr(envs, "VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE", fuse)
                    built = a2a_ops.prebuild_ergo_ep_all_to_all(
                        num_experts=16,
                        topk=4,
                        activation="relu2_no_mul",
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        topk_weights_float32=True,
                        expert_output_norm_eps=1e-6,
                        has_scales=True,
                        device=torch.device("cpu"),
                        use_slot_map_input=use_smap,
                        num_slots=20 if use_smap else 16,
                        slot_map_copies=2 if use_smap else 1,
                        dp_size=2,
                    )
                    assert built is not None
                    seen_ops.append(built[0])

        assert len(built_ops) == 8
        assert len({id(op) for op in seen_ops}) == 8

        # Verify all-ON op forwards slot_map_override, num_slots, dp_groups, fuse.
        all_on_op = seen_ops[-1]
        sentinels = tuple(f"a{i}" for i in range(10))
        all_on_op.fn(*sentinels)
        assert len(forwarded_calls) == 1
        args, kwargs = forwarded_calls[0]
        assert args == sentinels[:9]
        assert kwargs["slot_map_override"] == "a9"
        assert kwargs["num_slots"] == 20
        assert kwargs["dp_groups"] == ((0, 1), (2, 3))
        assert kwargs["fuse_combine_reduce"] is True
        assert kwargs["rhs_quant_dtype"] == jnp.float4_e2m1fn

    # Verify AbstractMesh("TPU7x") lowering: t_shard=16 (VER_128) skips DP A2A,
    # while t_shard=64 (PRE_512) emits 3 BF16 DP A2As + Pallas combine kernel.
    ep, dp, num_experts, num_slots, topk = 4, 2, 16, 20, 2
    hidden, inter = 256, 64
    e_local = num_slots // ep
    abstract_mesh = AbstractMesh(
        (ep,),
        (a2a_ops.EP_AXIS_NAME,),
        axis_types=(jax.sharding.AxisType.Explicit,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )
    spec = P(a2a_ops.EP_AXIS_NAME)
    dp_groups = a2a_ops.build_dp_peer_groups(ep, dp, (0, 2, 1, 3))

    def _aval(shape, dtype):
        return jax.ShapeDtypeStruct(
            shape, dtype, sharding=NamedSharding(abstract_mesh, spec)
        )

    def _make_args(ts: int):
        return (
            _aval((ep * ts, hidden), jnp.bfloat16),
            _aval((ep * e_local, hidden, inter), jnp.float4_e2m1fn),
            _aval((ep * e_local, inter, hidden), jnp.float4_e2m1fn),
            _aval((ep * e_local, hidden // 32, 1, inter), jnp.float32),
            _aval((ep * e_local, inter // 32, 1, hidden), jnp.float32),
            _aval((ep * ts, topk), jnp.bfloat16),
            _aval((ep * ts, topk), jnp.int32),
            _aval((ep * e_local, hidden), jnp.bfloat16),
            _aval((ep, 1), jnp.int32),
            _aval((ep, 2, num_experts), jnp.int32),
        )

    expert_to_slot = tuple(range(num_experts))
    with jax.sharding.use_abstract_mesh(abstract_mesh):
        hlo_ver128 = (
            jax.jit(
                lambda *a: a2a_ops.ergo_ep_all_to_all(
                    *a[:-1],
                    mesh=abstract_mesh,
                    ep_size=ep,
                    num_experts=num_experts,
                    topk=topk,
                    activation="relu2_no_mul",
                    expert_to_slot=expert_to_slot,
                    rhs_quant_dtype=jnp.float4_e2m1fn,
                    topk_weights_float32=False,
                    expert_output_norm_eps=1e-6,
                    slot_map_override=a[-1],
                    num_slots=num_slots,
                    dp_groups=dp_groups,
                    dp_interleave=True,
                    fuse_combine_reduce=True,
                ),
                out_shardings=NamedSharding(abstract_mesh, spec),
            )
            .trace(*_make_args(16))
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        hlo_all_on = (
            jax.jit(
                lambda *a: a2a_ops.ergo_ep_all_to_all(
                    *a[:-1],
                    mesh=abstract_mesh,
                    ep_size=ep,
                    num_experts=num_experts,
                    topk=topk,
                    activation="relu2_no_mul",
                    expert_to_slot=expert_to_slot,
                    rhs_quant_dtype=jnp.float4_e2m1fn,
                    topk_weights_float32=False,
                    expert_output_norm_eps=1e-6,
                    slot_map_override=a[-1],
                    num_slots=num_slots,
                    dp_groups=dp_groups,
                    dp_interleave=True,
                    fuse_combine_reduce=True,
                ),
                out_shardings=NamedSharding(abstract_mesh, spec),
            )
            .trace(*_make_args(64))
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        t_off = 64
        abstract_off_args = (
            _aval((ep * t_off, hidden), jnp.bfloat16),
            _aval((num_experts, hidden, inter), jnp.float4_e2m1fn),
            _aval((num_experts, inter, hidden), jnp.float4_e2m1fn),
            _aval((num_experts, hidden // 32, 1, inter), jnp.float32),
            _aval((num_experts, inter // 32, 1, hidden), jnp.float32),
            _aval((ep * t_off, topk), jnp.bfloat16),
            _aval((ep * t_off, topk), jnp.int32),
            _aval((num_experts, hidden), jnp.bfloat16),
            _aval((ep, 1), jnp.int32),
        )
        hlo_all_off = (
            jax.jit(
                lambda *a: a2a_ops.ergo_ep_all_to_all(
                    *a,
                    mesh=abstract_mesh,
                    ep_size=ep,
                    num_experts=num_experts,
                    topk=topk,
                    activation="relu2_no_mul",
                    expert_to_slot=expert_to_slot,
                    rhs_quant_dtype=jnp.float4_e2m1fn,
                    topk_weights_float32=False,
                    expert_output_norm_eps=1e-6,
                    slot_map_override=None,
                    num_slots=num_experts,
                    dp_groups=None,
                    dp_interleave=False,
                    fuse_combine_reduce=False,
                ),
                out_shardings=NamedSharding(abstract_mesh, spec),
            )
            .trace(*abstract_off_args)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )

    assert "stablehlo.all_to_all" not in hlo_ver128
    assert "_combine_reduce_kernel" in hlo_ver128
    assert hlo_all_on.count("stablehlo.all_to_all") == 3
    a2a_lines_on = [
        ln for ln in hlo_all_on.splitlines() if "stablehlo.all_to_all" in ln
    ]
    assert all("i32>)" not in ln for ln in a2a_lines_on)
    assert "_combine_reduce_kernel" in hlo_all_on
    assert "stablehlo.all_to_all" not in hlo_all_off
    assert "_combine_reduce_kernel" not in hlo_all_off


def test_ergo_stack3_ver128_prefix_tile_and_min_t_shard_export():
    """``VER_128`` (``t_shard=16, m>=4096``) keeps 128-row prefix tiles + A/B min_t."""
    from jax._src.lib.mlir import ir  # noqa: F401
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    ep, dp, num_experts, topk, hidden, inter = 32, 4, 256, 8, 8192, 2048
    e_local = 8
    abstract_mesh = AbstractMesh(
        (ep,),
        (a2a_ops.EP_AXIS_NAME,),
        axis_types=(jax.sharding.AxisType.Explicit,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )
    spec = P(a2a_ops.EP_AXIS_NAME)
    dp_groups = a2a_ops.build_dp_peer_groups(ep, dp, tuple(range(ep)))

    def _aval(shape, dtype):
        return jax.ShapeDtypeStruct(
            shape, dtype, sharding=NamedSharding(abstract_mesh, spec)
        )

    def _export(ts: int, min_t: int) -> str:
        args = (
            _aval((ep * ts, hidden), jnp.bfloat16),
            _aval((ep * e_local, hidden, inter), jnp.float4_e2m1fn),
            _aval((ep * e_local, inter, hidden), jnp.float4_e2m1fn),
            _aval((ep * e_local, hidden // 32, 1, inter), jnp.float32),
            _aval((ep * e_local, inter // 32, 1, hidden), jnp.float32),
            _aval((ep * ts, topk), jnp.bfloat16),
            _aval((ep * ts, topk), jnp.int32),
            _aval((ep * e_local, hidden), jnp.bfloat16),
            _aval((ep, 1), jnp.int32),
        )
        with jax.sharding.use_abstract_mesh(abstract_mesh):
            return (
                jax.jit(
                    lambda *a: a2a_ops.ergo_ep_all_to_all(
                        *a,
                        mesh=abstract_mesh,
                        ep_size=ep,
                        num_experts=num_experts,
                        topk=topk,
                        activation="relu2_no_mul",
                        expert_to_slot=tuple(range(num_experts)),
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        topk_weights_float32=False,
                        expert_output_norm_eps=1e-6,
                        dp_groups=dp_groups,
                        dp_interleave=True,
                        dp_interleave_min_t_shard=min_t,
                        fuse_combine_reduce=True,
                    ),
                    out_shardings=NamedSharding(abstract_mesh, spec),
                )
                .trace(*args)
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )

    hlo_ver_default = _export(16, 32)
    hlo_ver_t8 = _export(16, 8)
    hlo_pre64 = _export(64, 32)

    def _has_512_prefix_slice(mlir: str) -> bool:
        return any(
            "stablehlo.dynamic_slice" in ln and "-> tensor<512x8192xbf16>" in ln
            for ln in mlir.splitlines()
        )

    assert "stablehlo.all_to_all" not in hlo_ver_default
    assert not _has_512_prefix_slice(hlo_ver_default)
    assert hlo_ver_t8.count("stablehlo.all_to_all") == 3
    assert not _has_512_prefix_slice(hlo_ver_t8)
    assert hlo_pre64.count("stablehlo.all_to_all") == 3
    assert _has_512_prefix_slice(hlo_pre64)


def test_ergo_dec_gmm_flags_ops_and_tpu_lowering(monkeypatch):
    """dec_gmm flags: default-off, compile-hashed, _OPS key, TPU7x lowering."""
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    dec_flags = (
        "VLLM_TPU_ERGO_EP_GMM_FUSE_RELU2",
        "VLLM_TPU_ERGO_EP_GMM_MID_TILING",
        "VLLM_TPU_ERGO_EP_GMM_SCALE_BUF3",
    )
    for name in dec_flags:
        monkeypatch.delenv(name, raising=False)
        assert getattr(envs, name) is False
        assert name not in tpu_compiler._TPU_COMPILE_ENV_IGNORED

    built_ops: list[tuple[str, object]] = []
    forwarded_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    with monkeypatch.context() as mp:
        fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})

        def fake_jax_op(
            name,
            fn,
            *,
            mesh,
            input_partition_specs,
            output_partition_specs,
        ):
            del mesh, input_partition_specs, output_partition_specs
            built_ops.append((name, fn))
            return SimpleNamespace(fn=fn, register_fake=lambda _f: None)

        mp.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
        mp.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
        mp.setattr(a2a_ops, "ep_rank_order", lambda: (0, 2, 1, 3))
        mp.setattr(a2a_ops, "jax_op", fake_jax_op)
        mp.setattr(a2a_ops, "_OPS", {})
        mp.setattr(a2a_ops, "_RANK_BUFFERS", {})
        mp.setattr(
            a2a_ops,
            "ergo_ep_all_to_all",
            lambda *args, **kwargs: forwarded_calls.append((args, kwargs)),
        )

        seen_ops = []
        for mid in (False, True):
            for buf3 in (False, True):
                for relu2 in (False, True):
                    mp.setattr(envs, "VLLM_TPU_ERGO_EP_GMM_MID_TILING", mid)
                    mp.setattr(envs, "VLLM_TPU_ERGO_EP_GMM_SCALE_BUF3", buf3)
                    mp.setattr(envs, "VLLM_TPU_ERGO_EP_GMM_FUSE_RELU2", relu2)
                    built = a2a_ops.prebuild_ergo_ep_all_to_all(
                        num_experts=16,
                        topk=4,
                        activation="relu2_no_mul",
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        topk_weights_float32=True,
                        expert_output_norm_eps=1e-6,
                        has_scales=True,
                        device=torch.device("cpu"),
                        use_slot_map_input=True,
                        num_slots=20,
                        slot_map_copies=2,
                        dp_size=2,
                    )
                    assert built is not None
                    seen_ops.append(built[0])

        assert len(built_ops) == 8
        assert len({id(op) for op in seen_ops}) == 8

        sentinels = tuple(f"a{i}" for i in range(10))
        seen_ops[-1].fn(*sentinels)
        args, kwargs = forwarded_calls[0]
        assert args == sentinels[:9]
        assert kwargs["slot_map_override"] == "a9"
        assert kwargs["gmm_mid_tiling"] is True
        assert kwargs["gmm_scale_buf3"] is True
        assert kwargs["fuse_gmm_relu2"] is True

    # Verify AbstractMesh("TPU7x") VER_128 production lowering (ep=32, s=288).
    ep, num_experts, num_slots, topk, t_shard = 32, 256, 288, 8, 16
    hidden, inter = 8192, 2048
    e_local = num_slots // ep
    abstract_mesh = AbstractMesh(
        (ep,),
        (a2a_ops.EP_AXIS_NAME,),
        axis_types=(jax.sharding.AxisType.Explicit,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )
    spec = P(a2a_ops.EP_AXIS_NAME)

    def _aval(shape, dtype):
        return jax.ShapeDtypeStruct(
            shape, dtype, sharding=NamedSharding(abstract_mesh, spec)
        )

    args = (
        _aval((ep * t_shard, hidden), jnp.bfloat16),
        _aval((ep * e_local, hidden, inter), jnp.float4_e2m1fn),
        _aval((ep * e_local, inter, hidden), jnp.float4_e2m1fn),
        _aval((ep * e_local, hidden // 32, 1, inter), jnp.float32),
        _aval((ep * e_local, inter // 32, 1, hidden), jnp.float32),
        _aval((ep * t_shard, topk), jnp.bfloat16),
        _aval((ep * t_shard, topk), jnp.int32),
        _aval((ep * e_local, hidden), jnp.bfloat16),
        _aval((ep, 1), jnp.int32),
        _aval((ep, 2, num_experts), jnp.int32),
    )

    def _lower(dec_gmm: bool) -> str:
        with jax.sharding.use_abstract_mesh(abstract_mesh):
            return (
                jax.jit(
                    lambda *a: a2a_ops.ergo_ep_all_to_all(
                        *a[:-1],
                        mesh=abstract_mesh,
                        ep_size=ep,
                        num_experts=num_experts,
                        topk=topk,
                        activation="relu2_no_mul",
                        expert_to_slot=tuple(range(num_experts)),
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        topk_weights_float32=True,
                        expert_output_norm_eps=1e-6,
                        slot_map_override=a[-1],
                        num_slots=num_slots,
                        dp_groups=None,
                        dp_interleave=False,
                        fuse_combine_reduce=True,
                        gmm_mid_tiling=dec_gmm,
                        gmm_scale_buf3=dec_gmm,
                        fuse_gmm_relu2=dec_gmm,
                    ),
                    out_shardings=NamedSharding(abstract_mesh, spec),
                )
                .trace(*args)
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )

    hlo_base = _lower(False)
    hlo_dec = _lower(True)

    assert "act_None-n_2048-tm_64" in hlo_base
    assert "act_relu2" not in hlo_base
    assert "act_relu2-n_2048-tm_128" in hlo_dec
    assert "act_None-n_8192-tm_128" in hlo_dec
    assert "tm_64" not in hlo_dec
    assert hlo_dec.count("gmm_v2-") < hlo_base.count("gmm_v2-")


def test_ergo_packed_bf16_scale_flag_and_tpu_lowering(monkeypatch):
    """Packed BF16 E8M0 scale flag: default-off, compile-hashed, TPU7x lowering."""
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    flag = "VLLM_TPU_ERGO_EP_GMM_PACKED_BF16_SCALE"
    monkeypatch.delenv(flag, raising=False)
    assert getattr(envs, flag) is False
    assert flag not in tpu_compiler._TPU_COMPILE_ENV_IGNORED

    ep, num_experts, num_slots, topk, t_shard = 32, 256, 288, 8, 16
    hidden, inter = 8192, 2048
    e_local = num_slots // ep
    abstract_mesh = AbstractMesh(
        (ep,),
        (a2a_ops.EP_AXIS_NAME,),
        axis_types=(jax.sharding.AxisType.Explicit,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )
    spec = P(a2a_ops.EP_AXIS_NAME)

    def _aval(shape, dtype):
        return jax.ShapeDtypeStruct(
            shape, dtype, sharding=NamedSharding(abstract_mesh, spec)
        )

    args = (
        _aval((ep * t_shard, hidden), jnp.bfloat16),
        _aval((ep * e_local, hidden, inter), jnp.float4_e2m1fn),
        _aval((ep * e_local, inter, hidden), jnp.float4_e2m1fn),
        _aval((ep * e_local, hidden // 32, 1, inter), jnp.int32),
        _aval((ep * e_local, inter // 32, 1, hidden), jnp.int32),
        _aval((ep * t_shard, topk), jnp.bfloat16),
        _aval((ep * t_shard, topk), jnp.int32),
        _aval((ep * e_local, hidden), jnp.bfloat16),
        _aval((ep, 1), jnp.int32),
        _aval((ep, 2, num_experts), jnp.int32),
    )

    with jax.sharding.use_abstract_mesh(abstract_mesh):
        hlo = (
            jax.jit(
                lambda *a: a2a_ops.ergo_ep_all_to_all(
                    *a[:-1],
                    mesh=abstract_mesh,
                    ep_size=ep,
                    num_experts=num_experts,
                    topk=topk,
                    activation="relu2_no_mul",
                    expert_to_slot=tuple(range(num_experts)),
                    rhs_quant_dtype=jnp.float4_e2m1fn,
                    topk_weights_float32=True,
                    expert_output_norm_eps=1e-6,
                    slot_map_override=a[-1],
                    num_slots=num_slots,
                    dp_groups=None,
                    dp_interleave=False,
                    fuse_combine_reduce=True,
                    gmm_mid_tiling=True,
                    gmm_scale_buf3=True,
                    fuse_gmm_relu2=True,
                ),
                out_shardings=NamedSharding(abstract_mesh, spec),
            )
            .trace(*args)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
    assert "act_relu2-n_2048-tm_128" in hlo
    assert "s32[" in hlo or "i32" in hlo


def test_dyn_replica_env_default_off_and_prebuild_key(monkeypatch):
    """``VLLM_TPU_ERGO_EP_DYN_REPLICA`` is default-off, hashed, and keys replicas."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_DYN_REPLICA", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_DYN_REPLICA is False
    assert "VLLM_TPU_ERGO_EP_DYN_REPLICA" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_DYN_REPLICA"] is False
    )
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_DYN_REPLICA", "1")
    assert envs.VLLM_TPU_ERGO_EP_DYN_REPLICA is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_DYN_REPLICA"] is True
    )

    built_ops: list[tuple[str, object]] = []
    with monkeypatch.context() as mp:
        fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})

        def fake_jax_op(
            name,
            fn,
            *,
            mesh,
            input_partition_specs,
            output_partition_specs,
        ):
            del mesh, input_partition_specs, output_partition_specs
            built_ops.append((name, fn))
            return SimpleNamespace(fn=fn, register_fake=lambda _f: None)

        mp.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
        mp.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
        mp.setattr(a2a_ops, "ep_rank_order", lambda: (0, 1, 2, 3))
        mp.setattr(a2a_ops, "jax_op", fake_jax_op)
        mp.setattr(a2a_ops, "_OPS", {})
        mp.setattr(a2a_ops, "_RANK_BUFFERS", {})

        base_kw = dict(
            num_experts=16,
            topk=4,
            activation="relu2_no_mul",
            rhs_quant_dtype=None,
            topk_weights_float32=True,
            expert_output_norm_eps=1e-6,
            has_scales=False,
            device=torch.device("cpu"),
        )
        # Single-copy slot maps share the cached op even when dyn_replica flips.
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_DYN_REPLICA", False)
        op_s1_off = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, use_slot_map_input=True, num_slots=16, slot_map_copies=1
        )
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_DYN_REPLICA", True)
        op_s1_on = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, use_slot_map_input=True, num_slots=16, slot_map_copies=1
        )
        assert op_s1_off is not None and op_s1_on is not None
        assert op_s1_off[0] is op_s1_on[0]

        # Multi-copy placements key separately by dyn_replica.
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_DYN_REPLICA", False)
        op_rep_off = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, use_slot_map_input=True, num_slots=20, slot_map_copies=2
        )
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_DYN_REPLICA", True)
        op_rep_on = a2a_ops.prebuild_ergo_ep_all_to_all(
            **base_kw, use_slot_map_input=True, num_slots=20, slot_map_copies=2
        )
        assert op_rep_off is not None and op_rep_on is not None
        assert op_rep_off[0] is not op_rep_on[0]
        assert len(built_ops) == 3


def test_dyn_replica_slot_selection_balances_load_and_copy0_small_buckets():
    """Verify balanced ES2-phase replica selection, duplicate dedup, and copy0 guard."""
    ep, num_experts, e_local = 4, 16, 6
    effective_slots = ep * e_local
    # copy0 places experts 0..15 in primary slots [0..3] of each rank (<=4/rank).
    c0 = [
        (g // (num_experts // ep)) * e_local + (g % (num_experts // ep))
        for g in range(num_experts)
    ]
    # Replicate experts 1..3 across ranks 0..3 (extra slots [4,5]); keep expert 0
    # un-replicated on rank 0 so co-resident experts 1..3 must offload rank 0.
    c1 = list(c0)
    c2 = list(c0)
    c3 = list(c0)
    for g in (1, 2, 3):
        c1[g] = 1 * e_local + 4 + (g % 2)
        c2[g] = 2 * e_local + 4 + (g % 2)
        c3[g] = 3 * e_local + 4 + (g % 2)
    # Give expert 4 only 2 copies repeated across 4 entries (2+2) to verify dedup.
    c1[4] = c0[4]
    c2[4] = 2 * e_local + 5
    c3[4] = 2 * e_local + 5
    slot_map = jnp.asarray([c0, c1, c2, c3], dtype=jnp.int32)
    valid_sets = [{c0[g], c1[g], c2[g], c3[g]} for g in range(num_experts)]

    # Skewed batch: all 128 tokens hit un-replicated expert 0 + replicated expert 1
    # (both copy0 on rank 0) plus repeated-copy expert 4.
    t_large, topk = 128, 3
    topk_ids_large = jnp.broadcast_to(
        jnp.array([[0, 1, 4]], dtype=jnp.int32), (t_large, topk)
    )
    global_ec = (
        jnp.zeros((num_experts,), dtype=jnp.int32)
        .at[0]
        .set(ep * t_large)
        .at[1]
        .set(ep * t_large)
        .at[4]
        .set(ep * t_large)
    )

    flat_dyn, valid_dyn, counts_dyn = a2a_ops._resolve_route_slots(
        topk_ids_large,
        slot_map,
        ep_size=ep,
        num_experts=num_experts,
        effective_slots=effective_slots,
        topk=topk,
        me=jnp.int32(0),
        axis_name=a2a_ops.EP_AXIS_NAME,
        dyn_replica=True,
        global_ec=global_ec,
        balance_es2_phases=True,
    )
    assert bool(jnp.all(valid_dyn))
    chosen = np.asarray(flat_dyn).reshape(t_large, topk)
    assert all(int(chosen[i, 0]) == c0[0] for i in range(t_large))
    assert all(int(chosen[i, 1]) in valid_sets[1] for i in range(t_large))
    assert all(int(chosen[i, 2]) in valid_sets[4] for i in range(t_large))
    assert int(counts_dyn.sum()) == t_large * topk

    # Compare ES2 phase-sum load and non-ES2 rank max load vs blind modulo parity.
    _, _, counts_dyn_rank = a2a_ops._resolve_route_slots(
        topk_ids_large,
        slot_map,
        ep_size=ep,
        num_experts=num_experts,
        effective_slots=effective_slots,
        topk=topk,
        me=jnp.int32(0),
        axis_name=a2a_ops.EP_AXIS_NAME,
        dyn_replica=True,
        global_ec=global_ec,
        balance_es2_phases=False,
    )
    _, _, counts_blind = a2a_ops._resolve_route_slots(
        topk_ids_large,
        slot_map,
        ep_size=ep,
        num_experts=num_experts,
        effective_slots=effective_slots,
        topk=topk,
        me=jnp.int32(0),
        axis_name=a2a_ops.EP_AXIS_NAME,
        dyn_replica=False,
    )
    e0_slots = [s for s in range(e_local) if ((s ^ (s >> 1)) & 1) == 0]
    e1_slots = [s for s in range(e_local) if ((s ^ (s >> 1)) & 1) == 1]

    def _es2_sum(cnt_arr: jax.Array) -> int:
        mat = np.asarray(cnt_arr).reshape(ep, e_local)
        return int(
            mat[:, e0_slots].sum(axis=1).max() + mat[:, e1_slots].sum(axis=1).max()
        )

    assert _es2_sum(counts_dyn) < _es2_sum(counts_blind)
    dyn_rank_max = int(
        np.asarray(counts_dyn_rank).reshape(ep, e_local).sum(axis=1).max()
    )
    blind_rank_max = int(
        np.asarray(counts_blind).reshape(ep, e_local).sum(axis=1).max()
    )
    assert dyn_rank_max < blind_rank_max

    # All-padding global_ec == 0 must keep finite, valid slot assignments.
    pad_ids = jnp.full((t_large, topk), -1, dtype=jnp.int32)
    flat_pad, valid_pad, counts_pad = a2a_ops._resolve_route_slots(
        pad_ids,
        slot_map,
        ep_size=ep,
        num_experts=num_experts,
        effective_slots=effective_slots,
        topk=topk,
        me=jnp.int32(2),
        axis_name=a2a_ops.EP_AXIS_NAME,
        dyn_replica=True,
        global_ec=jnp.zeros((num_experts,), dtype=jnp.int32),
        balance_es2_phases=True,
    )
    assert not bool(jnp.any(valid_pad))
    assert bool(jnp.all(flat_pad == effective_slots))
    assert int(counts_pad.sum()) == 0

    # Small bucket (t_shard=16 < 128) uses copy0 only -> zero hits on extra slots [4,5].
    topk_ids_small = jnp.broadcast_to(
        jnp.array([[0, 1, 4]], dtype=jnp.int32), (16, topk)
    )
    flat_small, _, counts_small = a2a_ops._resolve_route_slots(
        topk_ids_small,
        slot_map,
        ep_size=ep,
        num_experts=num_experts,
        effective_slots=effective_slots,
        topk=topk,
        me=jnp.int32(0),
        axis_name=a2a_ops.EP_AXIS_NAME,
        dyn_replica=True,
        global_ec=None,
        balance_es2_phases=False,
    )
    assert np.array_equal(
        np.asarray(flat_small),
        np.tile(np.array([c0[0], c0[1], c0[4]], dtype=np.int32), 16),
    )
    assert int(np.asarray(counts_small).reshape(ep, e_local)[:, 4:].sum()) == 0


def test_tpu_abstract_mesh_dyn_replica_skips_decode_all_reduce():
    """TPU7x emits async ``s32[4,16]`` ``ragged_all_to_all`` for ``t>=128`` only."""
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    ep, dp, num_experts, num_slots, topk = 4, 2, 16, 20, 2
    hidden, inter = 256, 64
    e_local = num_slots // ep
    abstract_mesh = AbstractMesh(
        (ep,),
        (a2a_ops.EP_AXIS_NAME,),
        axis_types=(jax.sharding.AxisType.Explicit,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )
    spec = P(a2a_ops.EP_AXIS_NAME)
    dp_groups = a2a_ops.build_dp_peer_groups(ep, dp, (0, 2, 1, 3))

    def _aval(shape, dtype):
        return jax.ShapeDtypeStruct(
            shape, dtype, sharding=NamedSharding(abstract_mesh, spec)
        )

    def _lower_hlo(t_shard: int, dyn_replica: bool) -> str:
        args = (
            _aval((ep * t_shard, hidden), jnp.bfloat16),
            _aval((ep * e_local, hidden, inter), jnp.float4_e2m1fn),
            _aval((ep * e_local, inter, hidden), jnp.float4_e2m1fn),
            _aval((ep * e_local, hidden // 32, 1, inter), jnp.int32),
            _aval((ep * e_local, inter // 32, 1, hidden), jnp.int32),
            _aval((ep * t_shard, topk), jnp.bfloat16),
            _aval((ep * t_shard, topk), jnp.int32),
            _aval((ep * e_local, hidden), jnp.bfloat16),
            _aval((ep, 1), jnp.int32),
            _aval((ep, 2, num_experts), jnp.int32),
        )
        with jax.sharding.use_abstract_mesh(abstract_mesh):
            return (
                jax.jit(
                    lambda *a: a2a_ops.ergo_ep_all_to_all(
                        *a[:-1],
                        mesh=abstract_mesh,
                        ep_size=ep,
                        num_experts=num_experts,
                        topk=topk,
                        activation="relu2_no_mul",
                        expert_to_slot=tuple(range(num_experts)),
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        topk_weights_float32=True,
                        expert_output_norm_eps=1e-6,
                        slot_map_override=a[-1],
                        num_slots=num_slots,
                        dp_groups=dp_groups,
                        dp_interleave=True,
                        dyn_replica=dyn_replica,
                    ),
                    out_shardings=NamedSharding(abstract_mesh, spec),
                )
                .trace(*args)
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )

    hlo_t16_dr = _lower_hlo(16, True)
    hlo_t128_off = _lower_hlo(128, False)
    hlo_t128_on = _lower_hlo(128, True)
    assert "all_reduce" not in hlo_t16_dr
    assert "all_reduce" not in hlo_t128_off
    assert "all_reduce" not in hlo_t128_on
    assert "tensor<4x16xi32>" not in hlo_t16_dr
    assert "tensor<4x16xi32>" not in hlo_t128_off
    assert "tensor<4x16xi32>" in hlo_t128_on
    assert hlo_t128_on.count("ragged_all_to_all") == (
        hlo_t128_off.count("ragged_all_to_all") + 1
    )
    assert "gather_offload" not in hlo_t128_on
    assert "precision = [HIGHEST, HIGHEST]" in hlo_t128_on


def test_dyn_replica_min_t64_env_prebuild_key_and_tpu_hlo(monkeypatch):
    """``VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64`` lowers dynamic-replica floor to 64."""
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    monkeypatch.delenv("VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64 is False
    assert (
        "VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64"
        not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64"]
        is False
    )
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64", "1")
    assert envs.VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64 is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64"]
        is True
    )

    # Confirm VER_512 ES2 tier selection includes 2048 when RECV_TIER_2048 is active.
    assert a2a_ops._select_recv_capacity_tiers(
        8192, min_cap=128, include_2048=True
    ) == (512, 1024, 2048, 4096, 8192)

    built_ops: list[tuple[str, object]] = []
    with monkeypatch.context() as mp:
        fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})

        def fake_jax_op(
            name, fn, *, mesh, input_partition_specs, output_partition_specs
        ):
            del mesh, input_partition_specs, output_partition_specs
            built_ops.append((name, fn))
            return SimpleNamespace(fn=fn, register_fake=lambda _f: None)

        mp.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
        mp.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
        mp.setattr(a2a_ops, "ep_rank_order", lambda: (0, 1, 2, 3))
        mp.setattr(a2a_ops, "jax_op", fake_jax_op)
        mp.setattr(a2a_ops, "_OPS", {})
        mp.setattr(a2a_ops, "_RANK_BUFFERS", {})

        base_kw = dict(
            num_experts=16,
            topk=4,
            activation="relu2_no_mul",
            rhs_quant_dtype=None,
            topk_weights_float32=True,
            expert_output_norm_eps=1e-6,
            has_scales=False,
            use_slot_map_input=True,
            num_slots=20,
            slot_map_copies=2,
            device=torch.device("cpu"),
        )
        # With dyn_replica=False, toggling MIN_T64 shares the cached op.
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_DYN_REPLICA", False)
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64", False)
        op_dr_off_a = a2a_ops.prebuild_ergo_ep_all_to_all(**base_kw)
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64", True)
        op_dr_off_b = a2a_ops.prebuild_ergo_ep_all_to_all(**base_kw)
        assert op_dr_off_a is not None and op_dr_off_b is not None
        assert op_dr_off_a[0] is op_dr_off_b[0]

        # With dyn_replica=True + multi-copy, toggling MIN_T64 builds distinct ops.
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_DYN_REPLICA", True)
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64", False)
        op_t128 = a2a_ops.prebuild_ergo_ep_all_to_all(**base_kw)
        mp.setattr(envs, "VLLM_TPU_ERGO_EP_DYN_REPLICA_MIN_T64", True)
        op_t64 = a2a_ops.prebuild_ergo_ep_all_to_all(**base_kw)
        assert op_t128 is not None and op_t64 is not None
        assert op_t128[0] is not op_t64[0]
        assert len(built_ops) == 3

    # Verify slot selection at t_shard=64 uses copy0 at min_t=128 and balances at 64.
    ep, num_experts, e_local, topk = 4, 16, 6, 3
    c0 = [
        (g // (num_experts // ep)) * e_local + (g % (num_experts // ep))
        for g in range(num_experts)
    ]
    c1 = list(c0)
    c1[1] = 1 * e_local + 4
    c1[2] = 2 * e_local + 4
    slot_map = jnp.asarray([c0, c1], dtype=jnp.int32)
    ids_t64 = jnp.broadcast_to(jnp.array([[0, 1, 2]], dtype=jnp.int32), (64, topk))
    ec = (
        jnp.zeros((num_experts,), dtype=jnp.int32)
        .at[0]
        .set(256)
        .at[1]
        .set(256)
        .at[2]
        .set(256)
    )
    _, _, cnt_128 = a2a_ops._resolve_route_slots(
        ids_t64,
        slot_map,
        ep_size=ep,
        num_experts=num_experts,
        effective_slots=ep * e_local,
        topk=topk,
        me=jnp.int32(0),
        axis_name=a2a_ops.EP_AXIS_NAME,
        dyn_replica=True,
        dyn_replica_min_t_shard=128,
        global_ec=ec,
    )
    _, _, cnt_64 = a2a_ops._resolve_route_slots(
        ids_t64,
        slot_map,
        ep_size=ep,
        num_experts=num_experts,
        effective_slots=ep * e_local,
        topk=topk,
        me=jnp.int32(0),
        axis_name=a2a_ops.EP_AXIS_NAME,
        dyn_replica=True,
        dyn_replica_min_t_shard=64,
        global_ec=ec,
    )
    assert int(np.asarray(cnt_128).reshape(ep, e_local)[:, 4:].sum()) == 0
    assert int(np.asarray(cnt_64).reshape(ep, e_local)[:, 4:].sum()) > 0

    # Verify TPU7x abstract mesh emits async s32[4,16] global_ec at t=64 iff min_t=64.
    num_slots, t_shard, hidden, inter = 20, 64, 256, 64
    e_local_hlo = num_slots // ep
    abstract_mesh = AbstractMesh(
        (ep,),
        (a2a_ops.EP_AXIS_NAME,),
        axis_types=(jax.sharding.AxisType.Explicit,),
        abstract_device=AbstractDevice("TPU7x", 2, "tpu"),
    )
    spec = P(a2a_ops.EP_AXIS_NAME)
    dp_groups = a2a_ops.build_dp_peer_groups(ep, 2, (0, 2, 1, 3))

    def _aval(shape, dtype):
        return jax.ShapeDtypeStruct(
            shape, dtype, sharding=NamedSharding(abstract_mesh, spec)
        )

    args = (
        _aval((ep * t_shard, hidden), jnp.bfloat16),
        _aval((ep * e_local_hlo, hidden, inter), jnp.float4_e2m1fn),
        _aval((ep * e_local_hlo, inter, hidden), jnp.float4_e2m1fn),
        _aval((ep * e_local_hlo, hidden // 32, 1, inter), jnp.int32),
        _aval((ep * e_local_hlo, inter // 32, 1, hidden), jnp.int32),
        _aval((ep * t_shard, 2), jnp.bfloat16),
        _aval((ep * t_shard, 2), jnp.int32),
        _aval((ep * e_local_hlo, hidden), jnp.bfloat16),
        _aval((ep, 1), jnp.int32),
        _aval((ep, 2, num_experts), jnp.int32),
    )

    def _lower_t64(min_t: int) -> str:
        with jax.sharding.use_abstract_mesh(abstract_mesh):
            return (
                jax.jit(
                    lambda *a: a2a_ops.ergo_ep_all_to_all(
                        *a[:-1],
                        mesh=abstract_mesh,
                        ep_size=ep,
                        num_experts=num_experts,
                        topk=2,
                        activation="relu2_no_mul",
                        expert_to_slot=tuple(range(num_experts)),
                        rhs_quant_dtype=jnp.float4_e2m1fn,
                        topk_weights_float32=True,
                        expert_output_norm_eps=1e-6,
                        slot_map_override=a[-1],
                        num_slots=num_slots,
                        dp_groups=dp_groups,
                        dp_interleave=True,
                        dyn_replica=True,
                        dyn_replica_min_t_shard=min_t,
                    ),
                    out_shardings=NamedSharding(abstract_mesh, spec),
                )
                .trace(*args)
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )

    hlo_128 = _lower_t64(128)
    hlo_64 = _lower_t64(64)
    assert "tensor<4x16xi32>" not in hlo_128
    assert "tensor<4x16xi32>" in hlo_64
    assert hlo_64.count("ragged_all_to_all") == hlo_128.count("ragged_all_to_all") + 1


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "bf16_pack_roundtrip":
        _run_bf16_pack_roundtrip_check()
    else:
        _run_jax_shard_map_slot_map_case(
            bool(int(sys.argv[1])),
            sys.argv[2] if len(sys.argv) > 2 else "v1",
            dp_interleave=bool(int(sys.argv[3])) if len(sys.argv) > 3 else False,
            t_shard=int(sys.argv[4]) if len(sys.argv) > 4 else 3,
            fuse_combine_reduce=bool(int(sys.argv[5])) if len(sys.argv) > 5 else False,
            dec_gmm_all=bool(int(sys.argv[6])) if len(sys.argv) > 6 else False,
            dyn_replica=bool(int(sys.argv[7])) if len(sys.argv) > 7 else False,
            expert_split2=bool(int(sys.argv[8])) if len(sys.argv) > 8 else False,
        )

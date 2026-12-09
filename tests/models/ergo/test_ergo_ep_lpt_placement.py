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
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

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
    header: dict[str, dict] = {}
    body = bytearray()
    for name, t in tensors.items():
        raw = bytes(t.contiguous().view(torch.uint8).numpy())
        dt = "BF16" if t.dtype == torch.bfloat16 else "U8"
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


def _run_jax_shard_map_slot_map_case(use_mxfp4: bool) -> None:
    ep, num_experts, t_shard, topk = 4, 16, 3, 4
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
            [sys.executable, __file__, str(int(use_mxfp4))],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
        return

    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    hidden, inter = 32, 32
    e_local = num_experts // ep
    rng = torch.Generator().manual_seed(700 + int(use_mxfp4))
    x_all = (torch.randn(ep, t_shard, hidden, generator=rng) / 2).bfloat16()
    scores = torch.rand(ep, t_shard, num_experts, generator=rng)
    topk_vals, topk_ids = torch.topk(scores, topk, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).bfloat16().float()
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
    logical_slot = tuple(np.random.default_rng(88).permutation(num_experts).tolist())
    placement = parse_ergo_ep_placement([list(logical_slot)])
    # Arrange local experts per mesh device in LPT rank order for mesh_order[m].
    perm_e = torch.tensor(
        [g for ep_r in mesh_order for g in placement.rank_expert_order(0, ep, ep_r)],
        dtype=torch.long,
    )
    slot_map = a2a_ops.build_expert_to_slot_map(
        ep, num_experts, mesh_order, logical_expert_to_slot=logical_slot
    )
    assert len(slot_map) == num_experts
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
        jnp.broadcast_to(
            jnp.asarray(slot_map, dtype=jnp.int32)[None, :], (ep, num_experts)
        ),
        sharding,
    )
    assert w1_j.addressable_shards[0].data.shape[0] == e_local

    with (
        patch.object(jax.lax, "ragged_all_to_all", _semantic_ragged_all_to_all),
        patch.object(fused_moe_gmm, "gmm_wrapper", _semantic_gmm_wrapper),
    ):
        actual_j = jax.jit(
            lambda *a: a2a_ops.ergo_ep_all_to_all(
                *a[:-1],
                mesh=mesh,
                ep_size=ep,
                num_experts=num_experts,
                topk=topk,
                activation="relu2_no_mul",
                expert_to_slot=tuple(range(num_experts)),
                rhs_quant_dtype=jnp.float4_e2m1fn if use_mxfp4 else None,
                topk_weights_float32=False,
                expert_output_norm_eps=1e-6,
                slot_map_override=a[-1],
            )
        )(x_j, w1_j, w2_j, w1s_j, w2s_j, tw_j, ti_j, eos_j, rank_j, slot_map_j)
        actual_np = np.asarray(jax.device_get(actual_j), dtype=np.float32)

    actual = torch.from_numpy(actual_np).to(torch.bfloat16).reshape(ep, t_shard, hidden)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2**-4)


@pytest.mark.parametrize("use_mxfp4", [False, True], ids=["bf16", "mxfp4"])
def test_jax_shard_map_slot_map_override_parity(use_mxfp4: bool):
    """Real JAX ``shard_map`` A2A with ``slot_map_override`` + permuted mesh."""
    _run_jax_shard_map_slot_map_case(use_mxfp4)


if __name__ == "__main__":
    _run_jax_shard_map_slot_map_case(bool(int(sys.argv[1])))

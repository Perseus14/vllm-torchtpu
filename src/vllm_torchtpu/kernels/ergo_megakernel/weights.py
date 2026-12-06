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
"""Weight packing and sharding helpers for the Ergo Pallas megakernel."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .config import ErgoMegakernelConfig

_BF16_NP = np.dtype(jnp.bfloat16)
_FP4_NP = np.dtype(jnp.float4_e2m1fn)
_FP4_LUT = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=_FP4_NP,
)


def residual_gate_coeffs(scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return FP32 `(branch_coeff, residual_coeff)` matching `ErgoResidualGate`."""
    w = np.asarray(scale, dtype=np.float32)
    branch = 1.0 / (1.0 + np.exp(-w))
    sig_neg = 1.0 / (1.0 + np.exp(w))
    residual = np.sqrt((1.0 + branch) * sig_neg)
    return branch.astype(np.float32), residual.astype(np.float32)


def _decode_e8m0_scale_kmajor(scale_u8: np.ndarray) -> np.ndarray:
    """Decode `[..., N, K // 32]` E8M0 `uint8` -> `[..., K // 32, 1, N]` FP32."""
    s_arr = np.asarray(scale_u8, dtype=np.uint8)
    scale_k = np.swapaxes(s_arr, -1, -2)  # [..., K // 32, N]
    u = scale_k.astype(np.int32)
    bits = np.where(u == 0, np.int32(1 << 22), u << 23)
    scale_f32 = bits.view(np.float32)[..., :, None, :]
    return np.ascontiguousarray(scale_f32)


def pack_mxfp4_kmajor(
    w_u8: np.ndarray, scale_u8: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Unpack `[..., N, K // 2]` E2M1 + `[..., N, K // 32]` E8M0 for `gmm_v2`.

    Returns native `float4_e2m1fn` `[..., K, N]` (K-major) and pre-decoded
    `float32` block-32 scales `[..., K // 32, 1, N]`.
    """
    w_arr = np.asarray(w_u8, dtype=np.uint8)
    n_dim = w_arr.shape[-2]
    k_half = w_arr.shape[-1]
    low = w_arr & np.uint8(0x0F)
    high = (w_arr >> np.uint8(4)) & np.uint8(0x0F)
    unpacked = np.stack((_FP4_LUT[low], _FP4_LUT[high]), axis=-1).reshape(
        *w_arr.shape[:-2], n_dim, 2 * k_half
    )
    w_kmajor = np.swapaxes(unpacked, -1, -2)  # [..., K, N]
    return np.ascontiguousarray(w_kmajor), _decode_e8m0_scale_kmajor(scale_u8)


def _tensor_to_bf16_np(t: Any) -> np.ndarray:
    if hasattr(t, "detach"):
        # Roundtrip via FP32 avoids importing torch; BF16 values are exact in FP32.
        arr = t.detach().cpu().float().numpy()
        return arr.astype(_BF16_NP)
    return np.asarray(t, dtype=_BF16_NP)


def _tensor_to_f32_np(t: Any) -> np.ndarray:
    if hasattr(t, "detach"):
        return t.detach().cpu().float().numpy()
    return np.asarray(t, dtype=np.float32)


def _tensor_to_u8_np(t: Any) -> np.ndarray:
    if hasattr(t, "detach"):
        return np.asarray(t.detach().cpu().numpy(), dtype=np.uint8)
    return np.asarray(t, dtype=np.uint8)


_EXPERT_WT_KEYS = frozenset({"expert_scale", "e_up", "e_down", "e_up_s", "e_down_s"})


def shard_weights_on_mesh(
    weights_np: Mapping[str, np.ndarray],
    mesh: jax.sharding.Mesh,
) -> dict[str, jax.Array]:
    """Place per-rank numpy weight arrays onto a 1D `tp` or 2D `(dp, tp)` mesh."""
    is_dp_tp = mesh.axis_names == ("dp", "tp")
    spec_nr = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("tp"))
    spec_ep = (
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(("dp", "tp")))
        if is_dp_tp
        else spec_nr
    )
    out: dict[str, jax.Array] = {}
    for k, arr in weights_np.items():
        if arr.dtype == _BF16_NP:
            j_arr = jnp.asarray(arr.view(np.uint16)).view(jnp.bfloat16)
        else:
            j_arr = jnp.asarray(arr)
        out[k] = jax.device_put(j_arr, spec_ep if k in _EXPERT_WT_KEYS else spec_nr)
    return out


def prepare_ergo_weights_from_state(
    ckpt: Mapping[str, Any],
    cfg: ErgoMegakernelConfig,
    tp_size: int,
    *,
    ep_size: int | None = None,
) -> dict[str, np.ndarray]:
    """Convert released-layout checkpoint dict into per-rank kernel arrays.

    Non-routed arrays have leading axis ``tp_size`` and routed expert arrays
    have leading axis ``ep_size`` (defaults to ``tp_size`` for Layout A).
    """
    eff_ep = tp_size if ep_size is None else ep_size
    cfg.validate(tp_size, page_size=8, ep_size=eff_ep)
    h = cfg.hidden_size
    l_tot = cfg.num_hidden_layers
    l_dense = cfg.num_dense_blocks
    l_moe = cfg.num_moe_layers
    nh = cfg.num_attention_heads // tp_size
    nkv_r = 1
    rep_kv = tp_size // cfg.num_key_value_heads
    hd = cfg.head_dim
    i_dense_r = cfg.first_dense_intermediate_size // tp_size
    is_r = cfg.shared_intermediate_size // tp_size
    er = cfg.num_experts // eff_ep
    v_r = cfg.vocab_size // tp_size

    emb_full = _tensor_to_f32_np(ckpt["tok_embeddings.weight"])
    lmw_full = _tensor_to_bf16_np(ckpt["output.weight"])
    fnorm_full = _tensor_to_f32_np(ckpt["norm.weight"])

    emb = np.stack([emb_full[r * v_r : (r + 1) * v_r] for r in range(tp_size)], axis=0)
    lmw = np.stack(
        [lmw_full[r * v_r : (r + 1) * v_r].T for r in range(tp_size)], axis=0
    )
    fnorm = np.broadcast_to(fnorm_full[None, :], (tp_size, h)).copy()

    wqkv_ranks: list[list[np.ndarray]] = [[] for _ in range(tp_size)]
    wo_ranks: list[list[np.ndarray]] = [[] for _ in range(tp_size)]
    smalls_list: list[np.ndarray] = []
    qk_norms_list: list[np.ndarray] = []
    dense_up_ranks: list[list[np.ndarray]] = [[] for _ in range(tp_size)]
    dense_down_ranks: list[list[np.ndarray]] = [[] for _ in range(tp_size)]
    sh_up_ranks: list[list[np.ndarray]] = [[] for _ in range(tp_size)]
    sh_down_ranks: list[list[np.ndarray]] = [[] for _ in range(tp_size)]
    router_w_list: list[np.ndarray] = []
    router_bias_list: list[np.ndarray] = []
    exp_scale_ranks: list[list[np.ndarray]] = [[] for _ in range(eff_ep)]
    e_up_ranks: list[list[np.ndarray]] = [[] for _ in range(eff_ep)]
    e_down_ranks: list[list[np.ndarray]] = [[] for _ in range(eff_ep)]
    e_up_s_ranks: list[list[np.ndarray]] = [[] for _ in range(eff_ep)]
    e_down_s_ranks: list[list[np.ndarray]] = [[] for _ in range(eff_ep)]

    q_tot = cfg.num_attention_heads * hd
    k_tot = cfg.num_key_value_heads * hd

    for li in range(l_tot):
        p = f"layers.{li}"
        attn_b, attn_r = residual_gate_coeffs(
            _tensor_to_f32_np(ckpt[f"{p}.post_attention_residual.scale"])
        )
        ffn_b, ffn_r = residual_gate_coeffs(
            _tensor_to_f32_np(ckpt[f"{p}.post_ffn_residual.scale"])
        )
        if cfg.is_moe_layer(li):
            sh_norm = _tensor_to_f32_np(
                ckpt[f"{p}.feed_forward.shared_expert_output_norm.scale"]
            )
        else:
            sh_norm = np.zeros((h,), dtype=np.float32)

        smalls_list.append(
            np.stack(
                (
                    _tensor_to_f32_np(ckpt[f"{p}.attention_norm.weight"]),
                    _tensor_to_f32_np(ckpt[f"{p}.post_attention_norm.weight"]),
                    attn_b,
                    attn_r,
                    _tensor_to_f32_np(ckpt[f"{p}.ffn_norm.weight"]),
                    _tensor_to_f32_np(ckpt[f"{p}.post_ffn_norm.weight"]),
                    ffn_b,
                    ffn_r,
                    sh_norm,
                ),
                axis=0,
            )
        )
        qk_norms_list.append(
            np.stack(
                (
                    _tensor_to_f32_np(ckpt[f"{p}.attention.q_norm.weight"]),
                    _tensor_to_f32_np(ckpt[f"{p}.attention.k_norm.weight"]),
                ),
                axis=0,
            )
        )

        wqkv_full = _tensor_to_bf16_np(ckpt[f"{p}.attention.wqkv.weight"])
        q_full = wqkv_full[:q_tot]
        k_full = wqkv_full[q_tot : q_tot + k_tot]
        v_full = wqkv_full[q_tot + k_tot :]
        wo_full = _tensor_to_bf16_np(ckpt[f"{p}.attention.wo.weight"])
        for r in range(tp_size):
            kv_idx = r // rep_kv
            q_sl = q_full[r * nh * hd : (r + 1) * nh * hd]
            k_sl = k_full[kv_idx * nkv_r * hd : (kv_idx + 1) * nkv_r * hd]
            v_sl = v_full[kv_idx * nkv_r * hd : (kv_idx + 1) * nkv_r * hd]
            wqkv_ranks[r].append(
                np.ascontiguousarray(np.concatenate((q_sl, k_sl, v_sl), axis=0).T)
            )
            wo_ranks[r].append(
                np.ascontiguousarray(wo_full[:, r * nh * hd : (r + 1) * nh * hd].T)
            )

        ff = f"{p}.feed_forward"
        if not cfg.is_moe_layer(li):
            up_full = _tensor_to_bf16_np(ckpt[f"{ff}.up.weight"])
            dn_full = _tensor_to_bf16_np(ckpt[f"{ff}.down.weight"])
            for r in range(tp_size):
                dense_up_ranks[r].append(
                    np.ascontiguousarray(up_full[r * i_dense_r : (r + 1) * i_dense_r].T)
                )
                dense_down_ranks[r].append(
                    np.ascontiguousarray(
                        dn_full[:, r * i_dense_r : (r + 1) * i_dense_r].T
                    )
                )
            continue

        router_w_list.append(_tensor_to_f32_np(ckpt[f"{ff}.gate_kernel"]))
        router_bias_list.append(_tensor_to_f32_np(ckpt[f"{ff}.router_bias"]))
        sh_up_full = _tensor_to_bf16_np(ckpt[f"{ff}.shared_up_proj"])
        sh_dn_full = _tensor_to_bf16_np(ckpt[f"{ff}.shared_down_proj"])
        es_full = _tensor_to_f32_np(ckpt[f"{ff}.expert_output_norm.scale"])

        for r in range(tp_size):
            sh_up_ranks[r].append(
                np.ascontiguousarray(sh_up_full[:, r * is_r : (r + 1) * is_r])
            )
            sh_down_ranks[r].append(
                np.ascontiguousarray(sh_dn_full[r * is_r : (r + 1) * is_r, :])
            )
        for r in range(eff_ep):
            e0, e1 = r * er, (r + 1) * er
            exp_scale_ranks[r].append(np.ascontiguousarray(es_full[e0:e1]))

        if cfg.quantization == "mxfp4":
            up_q_full = _tensor_to_u8_np(ckpt[f"{ff}.up_proj"])
            dn_q_full = _tensor_to_u8_np(ckpt[f"{ff}.down_proj"])
            up_s_full = _tensor_to_u8_np(ckpt[f"{ff}.up_proj_scale"])
            dn_s_full = _tensor_to_u8_np(ckpt[f"{ff}.down_proj_scale"])
            for r in range(eff_ep):
                e0, e1 = r * er, (r + 1) * er
                up_k, up_sk = pack_mxfp4_kmajor(up_q_full[e0:e1], up_s_full[e0:e1])
                dn_k, dn_sk = pack_mxfp4_kmajor(dn_q_full[e0:e1], dn_s_full[e0:e1])
                e_up_ranks[r].append(up_k)
                e_up_s_ranks[r].append(up_sk)
                e_down_ranks[r].append(dn_k)
                e_down_s_ranks[r].append(dn_sk)
        else:
            up_bf_full = _tensor_to_bf16_np(ckpt[f"{ff}.up_proj"])
            dn_bf_full = _tensor_to_bf16_np(ckpt[f"{ff}.down_proj"])
            for r in range(eff_ep):
                e0, e1 = r * er, (r + 1) * er
                e_up_ranks[r].append(np.ascontiguousarray(up_bf_full[e0:e1]))
                e_down_ranks[r].append(np.ascontiguousarray(dn_bf_full[e0:e1]))

    smalls_one = np.stack(smalls_list, axis=0)
    qk_one = np.stack(qk_norms_list, axis=0)
    out: dict[str, np.ndarray] = {
        "emb": np.ascontiguousarray(emb),
        "lmw": np.ascontiguousarray(lmw),
        "fnorm": np.ascontiguousarray(fnorm),
        "wqkv": np.stack(
            [np.stack(wqkv_ranks[r], axis=0) for r in range(tp_size)], axis=0
        ),
        "wo": np.stack([np.stack(wo_ranks[r], axis=0) for r in range(tp_size)], axis=0),
        "smalls": np.broadcast_to(
            smalls_one[None, ...], (tp_size, *smalls_one.shape)
        ).copy(),
        "qk_norms": np.broadcast_to(qk_one[None, ...], (tp_size, *qk_one.shape)).copy(),
    }
    if l_dense > 0:
        out["dense_up"] = np.stack(
            [np.stack(dense_up_ranks[r], axis=0) for r in range(tp_size)], axis=0
        )
        out["dense_down"] = np.stack(
            [np.stack(dense_down_ranks[r], axis=0) for r in range(tp_size)], axis=0
        )
    else:
        out["dense_up"] = np.zeros((tp_size, 1, 8, 128), dtype=_BF16_NP)
        out["dense_down"] = np.zeros((tp_size, 1, 8, 128), dtype=_BF16_NP)

    if l_moe > 0:
        rw_one = np.stack(router_w_list, axis=0)
        rb_one = np.stack(router_bias_list, axis=0)
        out["router_w"] = np.broadcast_to(
            rw_one[None, ...], (tp_size, *rw_one.shape)
        ).copy()
        out["router_bias"] = np.broadcast_to(
            rb_one[None, ...], (tp_size, *rb_one.shape)
        ).copy()
        out["sh_up"] = np.stack(
            [np.stack(sh_up_ranks[r], axis=0) for r in range(tp_size)], axis=0
        )
        out["sh_down"] = np.stack(
            [np.stack(sh_down_ranks[r], axis=0) for r in range(tp_size)], axis=0
        )
        out["expert_scale"] = np.stack(
            [np.stack(exp_scale_ranks[r], axis=0) for r in range(eff_ep)], axis=0
        )
        out["e_up"] = np.stack(
            [np.stack(e_up_ranks[r], axis=0) for r in range(eff_ep)], axis=0
        )
        out["e_down"] = np.stack(
            [np.stack(e_down_ranks[r], axis=0) for r in range(eff_ep)], axis=0
        )
        if cfg.quantization == "mxfp4":
            out["e_up_s"] = np.stack(
                [np.stack(e_up_s_ranks[r], axis=0) for r in range(eff_ep)], axis=0
            )
            out["e_down_s"] = np.stack(
                [np.stack(e_down_s_ranks[r], axis=0) for r in range(eff_ep)], axis=0
            )
        else:
            out["e_up_s"] = np.zeros((eff_ep, 1, 1, 8, 1, 128), dtype=np.float32)
            out["e_down_s"] = np.zeros((eff_ep, 1, 1, 8, 1, 128), dtype=np.float32)
    else:
        raise ValueError(
            "ErgoMegakernelConfig requires num_hidden_layers > num_dense_blocks"
        )
    return out


def _sort_ergo_devices(devices: Sequence[Any] | None = None) -> list[Any]:
    """Order TPU/CPU devices by `(z, y, x, core)` for `HIER=6` and Z exchanges."""
    devs = list(jax.devices("tpu") if devices is None else devices)

    def _sort_key(dev: Any) -> tuple[int, int, int, int, int]:
        coords = getattr(dev, "coords", None)
        if coords is not None and len(coords) >= 3:
            core = int(getattr(dev, "core_on_chip", 0))
            return (int(coords[2]), int(coords[1]), int(coords[0]), core, int(dev.id))
        return (int(getattr(dev, "process_index", 0)), 0, 0, int(dev.id), int(dev.id))

    return sorted(devs, key=_sort_key)


def make_ergo_tp_mesh(devices: Sequence[Any] | None = None) -> jax.sharding.Mesh:
    """Build a 1D `tp` Mesh ordered `(z, y, x, core)` for `HIER=6` collectives."""
    return jax.sharding.Mesh(np.array(_sort_ergo_devices(devices)), ("tp",))


def make_ergo_dp_tp_mesh(
    devices: Sequence[Any] | None = None, *, dp_size: int = 4
) -> jax.sharding.Mesh:
    """Build a 2D `('dp', 'tp')` Mesh ordered `(z, y, x, core)` for Layout D."""
    ordered = _sort_ergo_devices(devices)
    if dp_size <= 0 or len(ordered) % dp_size != 0:
        raise ValueError(f"dp_size={dp_size} must divide device count {len(ordered)}")
    tp_a = len(ordered) // dp_size
    return jax.sharding.Mesh(np.array(ordered).reshape(dp_size, tp_a), ("dp", "tp"))


def _slice_bf16(sl: Any) -> np.ndarray:
    arr = np.asarray(sl)
    if arr.dtype == _BF16_NP:
        return arr
    return arr.astype(_BF16_NP)


def _slice_f32(sl: Any) -> np.ndarray:
    return np.asarray(sl, dtype=np.float32)


def _slice_u8(sl: Any) -> np.ndarray:
    return np.asarray(sl, dtype=np.uint8)


def load_ergo_config_from_dir(
    weights_dir: str, *, aux_layers: tuple[int, ...] = ()
) -> ErgoMegakernelConfig:
    """Construct `ErgoMegakernelConfig` directly from a checkpoint `config.json`."""
    with open(os.path.join(weights_dir, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    q_cfg = raw.get("quantization_config") or {}
    quant = q_cfg.get("quant_method") if isinstance(q_cfg, dict) else None
    if quant is None and "mxfp4" in os.path.basename(os.path.normpath(weights_dir)):
        quant = "mxfp4"
    return ErgoMegakernelConfig(
        vocab_size=int(raw["vocab_size"]),
        hidden_size=int(raw["hidden_size"]),
        num_hidden_layers=int(raw["num_hidden_layers"]),
        num_attention_heads=int(raw["num_attention_heads"]),
        num_key_value_heads=int(raw["num_key_value_heads"]),
        head_dim=int(raw["head_dim"]),
        local_attention_window=int(raw["local_attention_window"]),
        global_attention_every_n_layers=int(raw["global_attention_every_n_layers"]),
        global_attention_scale=raw.get("global_attention_scale"),
        num_dense_blocks=int(raw["num_dense_blocks"]),
        first_dense_intermediate_size=int(raw["first_dense_intermediate_size"]),
        num_experts=int(raw["num_experts"]),
        num_experts_per_tok=int(raw["num_experts_per_tok"]),
        moe_intermediate_size=int(raw["moe_intermediate_size"]),
        shared_intermediate_size=int(raw["shared_intermediate_size"]),
        rope_theta=float(raw.get("rope_theta", 1_000_000.0)),
        rms_norm_eps=float(raw.get("rms_norm_eps", 1e-12)),
        moe_routed_scaling_factor=float(raw.get("moe_routed_scaling_factor", 8.0**0.5)),
        quantization=quant,
        aux_layers=aux_layers,
    )


def load_host_rank_arrays(
    weights_dir: str,
    cfg: ErgoMegakernelConfig,
    *,
    local_ranks: Sequence[int],
    tp_size: int,
    ep_size: int | None = None,
    num_workers: int = 8,
) -> dict[str, np.ndarray]:
    """Read only `local_ranks` slices from safetensors shards into host numpy."""
    import safetensors

    eff_ep = tp_size if ep_size is None else ep_size
    cfg.validate(tp_size, page_size=8, ep_size=eff_ep)
    n_loc = len(local_ranks)

    idx_path = os.path.join(weights_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
    else:
        single_name = "model.safetensors"
        with safetensors.safe_open(
            os.path.join(weights_dir, single_name), framework="numpy"
        ) as sf:
            weight_map = {k: single_name for k in list(sf.keys())}

    h = cfg.hidden_size
    l_tot = cfg.num_hidden_layers
    l_dense = cfg.num_dense_blocks
    l_moe = cfg.num_moe_layers
    nh = cfg.num_attention_heads // tp_size
    rep_kv = tp_size // cfg.num_key_value_heads
    hd = cfg.head_dim
    qkv_w = (nh + 2) * hd
    i_dense_r = cfg.first_dense_intermediate_size // tp_size
    is_r = cfg.shared_intermediate_size // tp_size
    er = cfg.num_experts // eff_ep
    i_moe = cfg.moe_intermediate_size
    v_r = cfg.vocab_size // tp_size
    q_tot = cfg.num_attention_heads * hd
    k_tot = cfg.num_key_value_heads * hd
    is_mxfp4 = cfg.quantization == "mxfp4"
    if l_moe <= 0:
        raise ValueError(
            "ErgoMegakernelConfig requires num_hidden_layers > num_dense_blocks"
        )

    # Pre-allocate ONLY this host's rank slices before streaming shard reads.
    host_arrs: dict[str, np.ndarray] = {
        "emb": np.empty((n_loc, v_r, h), dtype=np.float32),
        "lmw": np.empty((n_loc, h, v_r), dtype=_BF16_NP),
        "fnorm": np.empty((n_loc, h), dtype=np.float32),
        "wqkv": np.empty((n_loc, l_tot, h, qkv_w), dtype=_BF16_NP),
        "wo": np.empty((n_loc, l_tot, nh * hd, h), dtype=_BF16_NP),
        "smalls": np.empty((n_loc, l_tot, 9, h), dtype=np.float32),
        "qk_norms": np.empty((n_loc, l_tot, 2, hd), dtype=np.float32),
        "dense_up": (
            np.empty((n_loc, l_dense, h, i_dense_r), dtype=_BF16_NP)
            if l_dense > 0
            else np.zeros((n_loc, 1, 8, 128), dtype=_BF16_NP)
        ),
        "dense_down": (
            np.empty((n_loc, l_dense, i_dense_r, h), dtype=_BF16_NP)
            if l_dense > 0
            else np.zeros((n_loc, 1, 8, 128), dtype=_BF16_NP)
        ),
        "sh_up": np.empty((n_loc, l_moe, h, is_r), dtype=_BF16_NP),
        "sh_down": np.empty((n_loc, l_moe, is_r, h), dtype=_BF16_NP),
        "router_w": np.empty((n_loc, l_moe, h, cfg.num_experts), dtype=np.float32),
        "router_bias": np.empty((n_loc, l_moe, cfg.num_experts), dtype=np.float32),
        "expert_scale": np.empty((n_loc, l_moe, er, h), dtype=np.float32),
    }
    if is_mxfp4:
        # Store raw packed [..., N, K // 2] uint8 on host to avoid doubling host RAM,
        # then unpack to native float4_e2m1fn [..., K, N] on each device during upload.
        host_arrs["e_up"] = np.empty((n_loc, l_moe, er, i_moe, h // 2), dtype=np.uint8)
        host_arrs["e_down"] = np.empty(
            (n_loc, l_moe, er, h, i_moe // 2), dtype=np.uint8
        )
        host_arrs["e_up_s"] = np.empty(
            (n_loc, l_moe, er, h // 32, 1, i_moe), dtype=np.float32
        )
        host_arrs["e_down_s"] = np.empty(
            (n_loc, l_moe, er, i_moe // 32, 1, h), dtype=np.float32
        )
    else:
        host_arrs["e_up"] = np.empty((n_loc, l_moe, er, h, i_moe), dtype=_BF16_NP)
        host_arrs["e_down"] = np.empty((n_loc, l_moe, er, i_moe, h), dtype=_BF16_NP)
        host_arrs["e_up_s"] = np.zeros((n_loc, 1, 1, 8, 1, 128), dtype=np.float32)
        host_arrs["e_down_s"] = np.zeros((n_loc, 1, 1, 8, 1, 128), dtype=np.float32)

    def _load_globals() -> None:
        with ExitStack() as stack:
            handles: dict[str, Any] = {}

            def _g_sl(tensor_name: str) -> Any:
                sh = weight_map[tensor_name]
                if sh not in handles:
                    handles[sh] = stack.enter_context(
                        safetensors.safe_open(
                            os.path.join(weights_dir, sh), framework="numpy"
                        )
                    )
                return handles[sh].get_slice(tensor_name)

            emb_sl = _g_sl("tok_embeddings.weight")
            lmw_sl = _g_sl("output.weight")
            fnorm = _slice_f32(_g_sl("norm.weight")[:])
            for i, flat_r in enumerate(local_ranks):
                r = flat_r % tp_size
                host_arrs["emb"][i] = _slice_f32(emb_sl[r * v_r : (r + 1) * v_r])
                host_arrs["lmw"][i] = _slice_bf16(lmw_sl[r * v_r : (r + 1) * v_r]).T
                host_arrs["fnorm"][i] = fnorm

    def _load_layer(li: int) -> None:
        p = f"layers.{li}"
        needed = [
            f"{p}.attention_norm.weight",
            f"{p}.post_attention_norm.weight",
            f"{p}.post_attention_residual.scale",
            f"{p}.ffn_norm.weight",
            f"{p}.post_ffn_norm.weight",
            f"{p}.post_ffn_residual.scale",
            f"{p}.attention.q_norm.weight",
            f"{p}.attention.k_norm.weight",
            f"{p}.attention.wqkv.weight",
            f"{p}.attention.wo.weight",
        ]
        ff = f"{p}.feed_forward"
        if not cfg.is_moe_layer(li):
            needed.extend([f"{ff}.up.weight", f"{ff}.down.weight"])
        else:
            needed.extend(
                [
                    f"{ff}.shared_expert_output_norm.scale",
                    f"{ff}.gate_kernel",
                    f"{ff}.router_bias",
                    f"{ff}.shared_up_proj",
                    f"{ff}.shared_down_proj",
                    f"{ff}.expert_output_norm.scale",
                    f"{ff}.up_proj",
                    f"{ff}.down_proj",
                ]
            )
            if is_mxfp4:
                needed.extend([f"{ff}.up_proj_scale", f"{ff}.down_proj_scale"])

        shards = {weight_map[n] for n in needed}
        with ExitStack() as stack:
            handles = {
                sh: stack.enter_context(
                    safetensors.safe_open(
                        os.path.join(weights_dir, sh), framework="numpy"
                    )
                )
                for sh in shards
            }

            def _sl(name: str) -> Any:
                return handles[weight_map[name]].get_slice(name)

            attn_b, attn_r = residual_gate_coeffs(
                _slice_f32(_sl(f"{p}.post_attention_residual.scale")[:])
            )
            ffn_b, ffn_r = residual_gate_coeffs(
                _slice_f32(_sl(f"{p}.post_ffn_residual.scale")[:])
            )
            sh_norm = (
                _slice_f32(_sl(f"{ff}.shared_expert_output_norm.scale")[:])
                if cfg.is_moe_layer(li)
                else np.zeros((h,), dtype=np.float32)
            )
            smalls_row = np.stack(
                (
                    _slice_f32(_sl(f"{p}.attention_norm.weight")[:]),
                    _slice_f32(_sl(f"{p}.post_attention_norm.weight")[:]),
                    attn_b,
                    attn_r,
                    _slice_f32(_sl(f"{p}.ffn_norm.weight")[:]),
                    _slice_f32(_sl(f"{p}.post_ffn_norm.weight")[:]),
                    ffn_b,
                    ffn_r,
                    sh_norm,
                ),
                axis=0,
            )
            qk_row = np.stack(
                (
                    _slice_f32(_sl(f"{p}.attention.q_norm.weight")[:]),
                    _slice_f32(_sl(f"{p}.attention.k_norm.weight")[:]),
                ),
                axis=0,
            )
            wqkv_sl = _sl(f"{p}.attention.wqkv.weight")
            wo_sl = _sl(f"{p}.attention.wo.weight")
            for i, flat_r in enumerate(local_ranks):
                r = flat_r % tp_size
                host_arrs["smalls"][i, li] = smalls_row
                host_arrs["qk_norms"][i, li] = qk_row
                kv_idx = r // rep_kv
                q_sl = _slice_bf16(wqkv_sl[r * nh * hd : (r + 1) * nh * hd])
                k_sl = _slice_bf16(
                    wqkv_sl[q_tot + kv_idx * hd : q_tot + (kv_idx + 1) * hd]
                )
                v_sl = _slice_bf16(
                    wqkv_sl[
                        q_tot + k_tot + kv_idx * hd : q_tot + k_tot + (kv_idx + 1) * hd
                    ]
                )
                host_arrs["wqkv"][i, li] = np.concatenate((q_sl, k_sl, v_sl), axis=0).T
                host_arrs["wo"][i, li] = _slice_bf16(
                    wo_sl[:, r * nh * hd : (r + 1) * nh * hd]
                ).T

            if not cfg.is_moe_layer(li):
                up_sl = _sl(f"{ff}.up.weight")
                dn_sl = _sl(f"{ff}.down.weight")
                for i, flat_r in enumerate(local_ranks):
                    r = flat_r % tp_size
                    host_arrs["dense_up"][i, li] = _slice_bf16(
                        up_sl[r * i_dense_r : (r + 1) * i_dense_r]
                    ).T
                    host_arrs["dense_down"][i, li] = _slice_bf16(
                        dn_sl[:, r * i_dense_r : (r + 1) * i_dense_r]
                    ).T
                return

            mi = li - l_dense
            rw = _slice_f32(_sl(f"{ff}.gate_kernel")[:])
            rb = _slice_f32(_sl(f"{ff}.router_bias")[:])
            sh_up_sl = _sl(f"{ff}.shared_up_proj")
            sh_dn_sl = _sl(f"{ff}.shared_down_proj")
            es_sl = _sl(f"{ff}.expert_output_norm.scale")
            up_sl = _sl(f"{ff}.up_proj")
            dn_sl = _sl(f"{ff}.down_proj")
            up_s_sl = _sl(f"{ff}.up_proj_scale") if is_mxfp4 else None
            dn_s_sl = _sl(f"{ff}.down_proj_scale") if is_mxfp4 else None

            for i, flat_r in enumerate(local_ranks):
                r = flat_r % tp_size
                host_arrs["router_w"][i, mi] = rw
                host_arrs["router_bias"][i, mi] = rb
                host_arrs["sh_up"][i, mi] = _slice_bf16(
                    sh_up_sl[:, r * is_r : (r + 1) * is_r]
                )
                host_arrs["sh_down"][i, mi] = _slice_bf16(
                    sh_dn_sl[r * is_r : (r + 1) * is_r, :]
                )
                e0, e1 = flat_r * er, (flat_r + 1) * er
                host_arrs["expert_scale"][i, mi] = _slice_f32(es_sl[e0:e1])
                if is_mxfp4:
                    assert up_s_sl is not None and dn_s_sl is not None
                    host_arrs["e_up"][i, mi] = _slice_u8(up_sl[e0:e1])
                    host_arrs["e_up_s"][i, mi] = _decode_e8m0_scale_kmajor(
                        _slice_u8(up_s_sl[e0:e1])
                    )
                    host_arrs["e_down"][i, mi] = _slice_u8(dn_sl[e0:e1])
                    host_arrs["e_down_s"][i, mi] = _decode_e8m0_scale_kmajor(
                        _slice_u8(dn_s_sl[e0:e1])
                    )
                else:
                    host_arrs["e_up"][i, mi] = _slice_bf16(up_sl[e0:e1])
                    host_arrs["e_down"][i, mi] = _slice_bf16(dn_sl[e0:e1])

    _load_globals()
    if num_workers <= 1:
        for li in range(l_tot):
            _load_layer(li)
    else:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            list(pool.map(_load_layer, range(l_tot)))
    return host_arrs


def load_ergo_mxfp4_safetensors_sharded(
    weights_dir: str,
    mesh: jax.sharding.Mesh,
    cfg: ErgoMegakernelConfig,
    *,
    num_workers: int = 8,
) -> dict[str, jax.Array]:
    """Stream per-host slices from safetensors shards onto `mesh` layer by layer.

    Each host reads only the TP/EP slices owned by its local devices, keeping
    host RAM small and avoiding co-residency with stock PyTorch weights.
    """
    is_dp_tp = mesh.axis_names == ("dp", "tp")
    tp_size = mesh.shape["tp"] if is_dp_tp else mesh.size
    ep_size = mesh.size
    my_pid = jax.process_index()
    mesh_devs = list(mesh.devices.flat)
    local_pairs = [
        (rank, dev) for rank, dev in enumerate(mesh_devs) if dev.process_index == my_pid
    ]
    host_arrs = load_host_rank_arrays(
        weights_dir,
        cfg,
        local_ranks=[r for r, _ in local_pairs],
        tp_size=tp_size,
        ep_size=ep_size,
        num_workers=num_workers,
    )
    is_mxfp4 = cfg.quantization == "mxfp4"

    @jax.jit
    def _unpack_fp4_kmajor_dev(w_u8: jax.Array) -> jax.Array:
        fp4 = jax.lax.bitcast_convert_type(w_u8, jnp.float4_e2m1fn)
        fp4 = fp4.reshape(*w_u8.shape[:-1], 2 * w_u8.shape[-1])
        return jnp.swapaxes(fp4, -1, -2)

    spec_nr = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("tp"))
    spec_ep = (
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(("dp", "tp")))
        if is_dp_tp
        else spec_nr
    )
    out_jax: dict[str, jax.Array] = {}
    for k in list(host_arrs.keys()):
        arr = host_arrs.pop(k)
        lead_dim = ep_size if k in _EXPERT_WT_KEYS else tp_size
        spec = spec_ep if k in _EXPERT_WT_KEYS else spec_nr
        if is_mxfp4 and k in ("e_up", "e_down"):
            g_shape = (lead_dim, *arr.shape[1:-2], 2 * arr.shape[-1], arr.shape[-2])
        else:
            g_shape = (lead_dim, *arr.shape[1:])
        dev_bufs = []
        for i, (_, dev) in enumerate(local_pairs):
            sl_arr = arr[i : i + 1]
            if sl_arr.dtype == _BF16_NP:
                j_arr = jax.device_put(sl_arr.view(np.uint16), dev).view(jnp.bfloat16)
            elif is_mxfp4 and k in ("e_up", "e_down"):
                j_u8 = jax.device_put(sl_arr, dev)
                j_arr = _unpack_fp4_kmajor_dev(j_u8)
                j_u8.delete()
            else:
                j_arr = jax.device_put(sl_arr, dev)
            dev_bufs.append(j_arr)
        out_jax[k] = jax.make_array_from_single_device_arrays(g_shape, spec, dev_bufs)
        del arr
    return out_jax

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

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .config import ErgoMegakernelConfig

_BF16_NP = np.dtype(jnp.bfloat16)


def residual_gate_coeffs(scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return FP32 `(branch_coeff, residual_coeff)` matching `ErgoResidualGate`."""
    w = np.asarray(scale, dtype=np.float32)
    branch = 1.0 / (1.0 + np.exp(-w))
    sig_neg = 1.0 / (1.0 + np.exp(w))
    residual = np.sqrt((1.0 + branch) * sig_neg)
    return branch.astype(np.float32), residual.astype(np.float32)


def pack_mxfp4_kmajor(
    w_u8: np.ndarray, scale_u8: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Repack `[..., N, K // 2]` E2M1 + `[..., N, K // 32]` E8M0 to K-major.

    `pltpu.bitcast(u8[K // 2, N], float4_e2m1fn)` maps byte `i`'s low nibble to
    row `2 * i` and high nibble to row `2 * i + 1`, so packing pairs along `K`
    produces `[..., K // 2, N]` `uint8` and `[..., K // 32, N]` `uint8`.
    """
    w_arr = np.asarray(w_u8, dtype=np.uint8)
    s_arr = np.asarray(scale_u8, dtype=np.uint8)
    n_dim = w_arr.shape[-2]
    k_half = w_arr.shape[-1]
    low = w_arr & np.uint8(0x0F)
    high = (w_arr >> np.uint8(4)) & np.uint8(0x0F)
    unpacked = np.stack((low, high), axis=-1).reshape(
        *w_arr.shape[:-2], n_dim, 2 * k_half
    )
    k_major = np.swapaxes(unpacked, -1, -2)  # [..., K, N]
    packed_k = k_major[..., 0::2, :] | (k_major[..., 1::2, :] << np.uint8(4))
    scale_k = np.swapaxes(s_arr, -1, -2)  # [..., K // 32, N]
    return np.ascontiguousarray(packed_k), np.ascontiguousarray(scale_k)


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


def shard_weights_on_mesh(
    weights_np: Mapping[str, np.ndarray],
    mesh: jax.sharding.Mesh,
) -> dict[str, jax.Array]:
    """Place per-rank `[tp, ...]` numpy weight arrays onto `mesh` along `P('tp')`."""
    spec = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("tp"))
    out: dict[str, jax.Array] = {}
    for k, arr in weights_np.items():
        if arr.dtype == _BF16_NP:
            j_arr = jnp.asarray(arr.view(np.uint16)).view(jnp.bfloat16)
        else:
            j_arr = jnp.asarray(arr)
        out[k] = jax.device_put(j_arr, spec)
    return out


def prepare_ergo_weights_from_state(
    ckpt: Mapping[str, Any],
    cfg: ErgoMegakernelConfig,
    tp_size: int,
) -> dict[str, np.ndarray]:
    """Convert released-layout checkpoint dict into `[tp_size, ...]` kernel arrays.

    Follows the exact parameter names and layouts of `tests/models/ergo/test_ergo.py`
    (released safetensors / `ErgoForCausalLM` checkpoint conventions).
    """
    cfg.validate(tp_size, page_size=8)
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
    er = cfg.num_experts // tp_size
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
    exp_scale_ranks: list[list[np.ndarray]] = [[] for _ in range(tp_size)]
    e_up_ranks: list[list[np.ndarray]] = [[] for _ in range(tp_size)]
    e_down_ranks: list[list[np.ndarray]] = [[] for _ in range(tp_size)]
    e_up_s_ranks: list[list[np.ndarray]] = [[] for _ in range(tp_size)]
    e_down_s_ranks: list[list[np.ndarray]] = [[] for _ in range(tp_size)]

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
            e0, e1 = r * er, (r + 1) * er
            exp_scale_ranks[r].append(np.ascontiguousarray(es_full[e0:e1]))

        if cfg.quantization == "mxfp4":
            up_q_full = _tensor_to_u8_np(ckpt[f"{ff}.up_proj"])
            dn_q_full = _tensor_to_u8_np(ckpt[f"{ff}.down_proj"])
            up_s_full = _tensor_to_u8_np(ckpt[f"{ff}.up_proj_scale"])
            dn_s_full = _tensor_to_u8_np(ckpt[f"{ff}.down_proj_scale"])
            for r in range(tp_size):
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
            for r in range(tp_size):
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
            [np.stack(exp_scale_ranks[r], axis=0) for r in range(tp_size)], axis=0
        )
        out["e_up"] = np.stack(
            [np.stack(e_up_ranks[r], axis=0) for r in range(tp_size)], axis=0
        )
        out["e_down"] = np.stack(
            [np.stack(e_down_ranks[r], axis=0) for r in range(tp_size)], axis=0
        )
        if cfg.quantization == "mxfp4":
            out["e_up_s"] = np.stack(
                [np.stack(e_up_s_ranks[r], axis=0) for r in range(tp_size)], axis=0
            )
            out["e_down_s"] = np.stack(
                [np.stack(e_down_s_ranks[r], axis=0) for r in range(tp_size)], axis=0
            )
        else:
            out["e_up_s"] = np.zeros((tp_size, 1, 1, 8, 128), dtype=np.uint8)
            out["e_down_s"] = np.zeros((tp_size, 1, 1, 8, 128), dtype=np.uint8)
    else:
        raise ValueError(
            "ErgoMegakernelConfig requires num_hidden_layers > num_dense_blocks"
        )
    return out

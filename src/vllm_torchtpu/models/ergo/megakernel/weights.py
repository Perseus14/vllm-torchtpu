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
"""PyTorch/vLLM weight loading and extraction for the Ergo megakernel."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch

from vllm_torchtpu.kernels.ergo_megakernel import (
    ErgoMegakernelConfig,
    load_host_rank_arrays,
    pack_mxfp4_kmajor,
)
from vllm_torchtpu.kernels.ergo_megakernel.kernel import _EXPERT_WT_KEYS
from vllm_torchtpu.kernels.ergo_megakernel.weights import (
    _BF16_NP,
    _FP4_LUT,
    _FP4_NP,
    _tensor_to_u8_np,
)
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.core.quantization import packed_bf16_bits_to_fp32
from vllm_torchtpu.megakernel.adapter.backbone import find_backbone


def _fp4_np_to_torch_x2(arr: np.ndarray, device: Any) -> torch.Tensor:
    """Pack JAX `float4_e2m1fn` `[..., K, N]` into `torch.float4_e2m1fn_x2`."""
    n = arr.shape[-1]
    u8 = np.asarray(
        jax.lax.bitcast_convert_type(
            jnp.asarray(arr).reshape(*arr.shape[:-1], n // 2, 2), jnp.uint8
        )
    )
    return torch.from_numpy(u8.copy()).view(torch.float4_e2m1fn_x2).to(device)


def _np_to_torch_tensor(arr: np.ndarray, device: Any) -> torch.Tensor:
    if arr.dtype == _BF16_NP:
        return (
            torch.from_numpy(arr.view(np.uint16).copy()).view(torch.bfloat16).to(device)
        )
    if arr.dtype == _FP4_NP:
        return _fp4_np_to_torch_x2(arr, device)
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device)


def _u8_kmajor_to_fp4_torch(arr_u8: np.ndarray, device: Any) -> torch.Tensor:
    """Unpack `[..., N, K // 2]` uint8 to `float4_e2m1fn_x2` `[..., K, N // 2]`."""
    if getattr(device, "type", None) == "tpu":
        from vllm_torchtpu import utils
        from vllm_torchtpu.layers.adapter.fused_moe import load_kmajor_fp4

        t_u8 = torch.from_numpy(np.ascontiguousarray(arr_u8)).to(device)
        out = load_kmajor_fp4(t_u8)
        utils.synchronize_tensors([out])
        del t_u8
        return out
    w_arr = np.asarray(arr_u8, dtype=np.uint8)
    low = w_arr & np.uint8(0x0F)
    high = (w_arr >> np.uint8(4)) & np.uint8(0x0F)
    unpacked = np.stack((_FP4_LUT[low], _FP4_LUT[high]), axis=-1).reshape(
        *w_arr.shape[:-1], 2 * w_arr.shape[-1]
    )
    w_kmajor = np.ascontiguousarray(np.swapaxes(unpacked, -1, -2))
    return _fp4_np_to_torch_x2(w_kmajor, device)


def load_ergo_rank_torch_weights(
    weights_dir: str,
    cfg: ErgoMegakernelConfig,
    *,
    tp_rank: int,
    tp_size: int,
    device: Any,
    ep_rank: int | None = None,
    ep_size: int | None = None,
    num_workers: int = 8,
) -> dict[str, torch.Tensor]:
    """Load `ep_rank`'s (or `tp_rank`'s) weight shards on `device`."""
    eff_ep_size = tp_size if ep_size is None else ep_size
    eff_ep_rank = tp_rank if ep_rank is None else ep_rank
    is_cpu = getattr(device, "type", None) != "tpu"
    local_ranks = (
        list(range(eff_ep_size)) if is_cpu and eff_ep_size > 1 else [eff_ep_rank]
    )
    host_arrs = load_host_rank_arrays(
        weights_dir,
        cfg,
        local_ranks=local_ranks,
        tp_size=tp_size,
        ep_size=eff_ep_size,
        num_workers=num_workers,
    )
    is_mxfp4 = cfg.quantization == "mxfp4"
    out: dict[str, torch.Tensor] = {}
    for k in list(host_arrs.keys()):
        arr = host_arrs.pop(k)
        if is_cpu and eff_ep_size > tp_size and k not in _EXPERT_WT_KEYS:
            arr = arr[:tp_size]
        if is_mxfp4 and k in ("e_up", "e_down"):
            out[k] = _u8_kmajor_to_fp4_torch(arr, device)
        else:
            out[k] = _np_to_torch_tensor(arr, device)
        del arr
    return out


def extract_ergo_torch_weights_from_model(
    model: Any,
    cfg: ErgoMegakernelConfig,
    *,
    tp_rank: int,
    tp_size: int,
    device: Any,
) -> dict[str, torch.Tensor]:
    """Extract megakernel weights from a loaded `ErgoForCausalLM` on `device`."""
    del tp_rank
    backbone = find_backbone(model)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        raise ValueError("Cannot locate lm_head in Ergo model")

    h = cfg.hidden_size
    l_dense = cfg.num_dense_blocks
    l_moe = cfg.num_moe_layers
    is_mxfp4 = cfg.quantization == "mxfp4"
    dev_type = getattr(device, "type", "cpu")

    def _dev_key(dev: Any) -> tuple[str, int]:
        idx = getattr(dev, "index", None)
        return str(getattr(dev, "type", "") or dev), 0 if idx is None else int(idx)

    target_dev_key = _dev_key(device)

    def _to_dev(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        out_t = t.detach()
        if out_t.dtype != dtype:
            out_t = out_t.to(dtype)
        if _dev_key(out_t.device) != target_dev_key:
            out_t = out_t.to(device)
        return out_t.contiguous()

    def _linear_in_out(mod: Any, dtype: torch.dtype) -> torch.Tensor:
        w = mod.weight
        if not getattr(mod, WEIGHT_FLIPPED_ATTR, False):
            w = w.t()
        return _to_dev(w, dtype)

    emb = _to_dev(backbone.embed_tokens.weight, torch.float32)[None, ...]
    lmw = _to_dev(lm_head.weight.t(), torch.bfloat16)[None, ...]
    fnorm = _to_dev(backbone.norm.weight, torch.float32)[None, ...]

    wqkv_l, wo_l, smalls_l, qkn_l = [], [], [], []
    du_l, dd_l = [], []
    shu_l, shd_l, rw_l, rb_l, es_l = [], [], [], [], []
    eu_l, ed_l, eus_l, eds_l = [], [], [], []

    for li, layer in enumerate(backbone.layers):
        att = layer.attention
        wqkv_l.append(_linear_in_out(att.wqkv, torch.bfloat16))
        wo_l.append(_linear_in_out(att.wo, torch.bfloat16))
        qkn_l.append(
            torch.stack(
                (
                    _to_dev(att.q_norm.weight, torch.float32),
                    _to_dev(att.k_norm.weight, torch.float32),
                ),
                dim=0,
            )
        )
        ff = layer.feed_forward
        if cfg.is_moe_layer(li):
            sh_norm = _to_dev(ff.shared_expert_output_norm.scale, torch.float32)
        else:
            sh_norm = torch.zeros((h,), dtype=torch.float32, device=device)

        smalls_l.append(
            torch.stack(
                (
                    _to_dev(layer.attention_norm.weight, torch.float32),
                    _to_dev(layer.post_attention_norm.weight, torch.float32),
                    _to_dev(layer.post_attention_residual.branch_coeff, torch.float32),
                    _to_dev(
                        layer.post_attention_residual.residual_coeff, torch.float32
                    ),
                    _to_dev(layer.ffn_norm.weight, torch.float32),
                    _to_dev(layer.post_ffn_norm.weight, torch.float32),
                    _to_dev(layer.post_ffn_residual.branch_coeff, torch.float32),
                    _to_dev(layer.post_ffn_residual.residual_coeff, torch.float32),
                    sh_norm,
                ),
                dim=0,
            )
        )

        if not cfg.is_moe_layer(li):
            du_l.append(_linear_in_out(ff.up, torch.bfloat16))
            dd_l.append(_linear_in_out(ff.down, torch.bfloat16))
            continue

        rw_l.append(_linear_in_out(ff.gate, torch.float32))
        rb_l.append(_to_dev(ff.gate.e_score_correction_bias, torch.float32))
        shu_l.append(_linear_in_out(ff.shared_up_proj, torch.bfloat16))
        shd_l.append(_linear_in_out(ff.shared_down_proj, torch.bfloat16))
        exp = ff.experts
        es_l.append(_to_dev(ff.expert_output_norm.scale, torch.float32))
        if is_mxfp4:
            if exp.up_proj.dtype == torch.uint8:
                up_k, up_sk = pack_mxfp4_kmajor(
                    _tensor_to_u8_np(exp.up_proj), _tensor_to_u8_np(exp.up_proj_scale)
                )
                dn_k, dn_sk = pack_mxfp4_kmajor(
                    _tensor_to_u8_np(exp.down_proj),
                    _tensor_to_u8_np(exp.down_proj_scale),
                )
                eu_l.append(_fp4_np_to_torch_x2(up_k, device))
                ed_l.append(_fp4_np_to_torch_x2(dn_k, device))
                eus_l.append(_np_to_torch_tensor(up_sk, device))
                eds_l.append(_np_to_torch_tensor(dn_sk, device))
            else:
                eu_l.append(
                    exp.up_proj.detach().contiguous()
                    if _dev_key(exp.up_proj.device) == target_dev_key
                    else exp.up_proj.detach().to(device).contiguous()
                )
                ed_l.append(
                    exp.down_proj.detach().contiguous()
                    if _dev_key(exp.down_proj.device) == target_dev_key
                    else exp.down_proj.detach().to(device).contiguous()
                )
                eus_l.append(
                    _to_dev(packed_bf16_bits_to_fp32(exp.up_proj_scale), torch.float32)
                )
                eds_l.append(
                    _to_dev(
                        packed_bf16_bits_to_fp32(exp.down_proj_scale), torch.float32
                    )
                )
        else:
            eu_l.append(_to_dev(exp.up_proj, torch.bfloat16))
            ed_l.append(_to_dev(exp.down_proj, torch.bfloat16))

    if dev_type != "tpu" and tp_size != 1:
        raise ValueError(
            "extract_ergo_torch_weights_from_model on CPU requires tp_size=1"
        )
    if l_moe <= 0:
        raise ValueError("Ergo megakernel requires num_moe_layers > 0")

    out: dict[str, torch.Tensor] = {
        "emb": emb,
        "lmw": lmw,
        "fnorm": fnorm,
        "wqkv": torch.stack(wqkv_l, dim=0)[None, ...].contiguous(),
        "wo": torch.stack(wo_l, dim=0)[None, ...].contiguous(),
        "smalls": torch.stack(smalls_l, dim=0)[None, ...].contiguous(),
        "qk_norms": torch.stack(qkn_l, dim=0)[None, ...].contiguous(),
        "dense_up": (
            torch.stack(du_l, dim=0)[None, ...].contiguous()
            if l_dense > 0
            else torch.zeros((1, 1, 8, 128), dtype=torch.bfloat16, device=device)
        ),
        "dense_down": (
            torch.stack(dd_l, dim=0)[None, ...].contiguous()
            if l_dense > 0
            else torch.zeros((1, 1, 8, 128), dtype=torch.bfloat16, device=device)
        ),
        "sh_up": torch.stack(shu_l, dim=0)[None, ...].contiguous(),
        "sh_down": torch.stack(shd_l, dim=0)[None, ...].contiguous(),
        "router_w": torch.stack(rw_l, dim=0)[None, ...].contiguous(),
        "router_bias": torch.stack(rb_l, dim=0)[None, ...].contiguous(),
        "expert_scale": torch.stack(es_l, dim=0)[None, ...].contiguous(),
        "e_up": torch.stack(eu_l, dim=0)[None, ...].contiguous(),
        "e_down": torch.stack(ed_l, dim=0)[None, ...].contiguous(),
        "e_up_s": (
            torch.stack(eus_l, dim=0)[None, ...].contiguous()
            if is_mxfp4
            else torch.zeros((1, 1, 1, 8, 1, 128), dtype=torch.float32, device=device)
        ),
        "e_down_s": (
            torch.stack(eds_l, dim=0)[None, ...].contiguous()
            if is_mxfp4
            else torch.zeros((1, 1, 1, 8, 1, 128), dtype=torch.float32, device=device)
        ),
    }
    if dev_type == "tpu":
        from vllm_torchtpu import utils

        utils.synchronize_tensors(list(out.values()))
    return out

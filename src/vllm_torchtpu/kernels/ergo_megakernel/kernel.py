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
"""Single-dispatch TP32+EP32 Pallas decode/verify megakernel for Ergo.

Milestone 1a supports greedy decode/verify (`T` tokens per request, up to
`max_reqs` requests, e.g. `T=4, B<=4 -> MR=16`) over:
- FP32 residual stream and `ErgoResidualGate` (`branch_coeff * branch + res_coeff * x`)
- Dense leading FFN block(s) with non-gated `relu2`
- Sparse MoE blocks with FP32 router logits, sigmoid + router bias + `sqrt(8)`
  routed scaling, EP-local MXFP4 (`float4_e2m1fn` + `e8m0`) or BF16 experts with
  per-expert `ErgoExpertOutputNorm`, and TP-sharded BF16 shared expert with
  `ErgoSharedExpertNorm`
- Hybrid SWA-512 (interleaved RoPE) + global (NoPE) GQA reading/updating native
  RPA v3 5D FP8 KV pages `(num_pages, page_size, 1, 4, HD)` in-place
- Optional auxiliary hidden-state capture for DSpark
- Multi-rank TP collectives via `megakernel.core.collectives.AllReduceRing`
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.core.collectives import (
    AllReduceRing,
    comm_params,
    ring_scratch,
    stage_scratch,
)
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec, Tiles
from vllm_torchtpu.megakernel.core.ops import BF16, F32, FP8, I32, round_bf16, round_up

from .config import ErgoMegakernelConfig

U8 = jnp.uint8

_S_ATTN_NORM = 0
_S_POST_ATTN_NORM = 1
_S_ATTN_B = 2
_S_ATTN_R = 3
_S_FFN_NORM = 4
_S_POST_FFN_NORM = 5
_S_FFN_B = 6
_S_FFN_R = 7
_S_SH_OUT_NORM = 8
_NUM_SMALL_ROWS = 9

_WT_KEYS = (
    "emb",
    "lmw",
    "fnorm",
    "wqkv",
    "wo",
    "smalls",
    "qk_norms",
    "dense_up",
    "dense_down",
    "sh_up",
    "sh_down",
    "router_w",
    "router_bias",
    "expert_scale",
    "e_up",
    "e_down",
    "e_up_s",
    "e_down_s",
)


def _rmsnorm_f32(x: jax.Array, w: jax.Array, eps: float) -> jax.Array:
    xf = x.astype(F32)
    rms = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return xf * rms * w.astype(F32)


def _relu2_bf16(x: jax.Array) -> jax.Array:
    xf = x.astype(F32)
    return jnp.square(jax.nn.relu(xf)).astype(BF16)


def _dequant_mxfp4_tile(
    packed_u8: jax.Array, scale_u8: jax.Array, k_tile: int, n_tile: int
) -> jax.Array:
    """Dequantize K-major MXFP4 `[k_tile // 2, n_tile]` + E8M0 to BF16."""
    w_bf16 = pltpu.bitcast(packed_u8, jnp.float4_e2m1fn).astype(BF16)
    u = scale_u8.astype(I32)
    bits = jnp.where(u == 0, jnp.int32(1 << 22), u << 23)
    sc = lax.bitcast_convert_type(bits, F32).astype(BF16)
    return (w_bf16.reshape(k_tile // 32, 32, n_tile) * sc[:, None, :]).reshape(
        k_tile, n_tile
    )


def _resolve_hier(tp: int, h: int, hier: int | None) -> int:
    if tp == 1:
        return 0
    if hier is not None:
        return hier
    align = (8 if tp <= 16 else tp) * 128
    if tp in (8, 16, 32) and h % align == 0:
        return 6
    return 0


def make_ergo_decode_step(
    mesh: jax.sharding.Mesh,
    cfg: ErgoMegakernelConfig,
    *,
    T: int = 4,
    max_reqs: int = 4,
    page_size: int = 128,
    hier: int | None = None,
    interpret: bool = False,
    return_logits: bool = False,
    k_tile: int = 1024,
    n_tile: int = 1024,
    vmem_limit_mib: int = 62,
) -> Callable[..., tuple[Any, ...]]:
    """Build an SPMD `jit(shard_map(...))` decode/verify step for Ergo."""
    tp = mesh.size
    cfg.validate(tp, page_size)
    if T <= 0 or max_reqs <= 0:
        raise ValueError(f"T={T} and max_reqs={max_reqs} must be positive")
    if page_size < T:
        raise ValueError(f"page_size={page_size} must be >= T={T}")

    r_tok = max_reqs * T
    mr = round_up(r_tok, 8)
    mr_comm = round_up(2 * mr, 16)
    h = cfg.hidden_size
    hd = cfg.head_dim
    nh = cfg.num_attention_heads // tp
    q_nh_t = round_up(T * nh, 8)
    qkv_w = (nh + 2) * hd
    l_tot = cfg.num_hidden_layers
    l_dense = cfg.num_dense_blocks
    l_moe = cfg.num_moe_layers
    i_dense_r = cfg.first_dense_intermediate_size // tp if l_dense > 0 else 128
    is_r = cfg.shared_intermediate_size // tp
    i_moe = cfg.moe_intermediate_size
    er = cfg.num_experts // tp
    e_tot = cfg.num_experts
    topk = cfg.num_experts_per_tok
    v_r = cfg.vocab_size // tp
    is_mxfp4 = cfg.quantization == "mxfp4"

    eff_hier = _resolve_hier(tp, h, hier)
    tiles = Tiles(hier=eff_hier, rsag=False, war=1, mb8=2)
    ex = ExecSpec(B=mr_comm, T=1, R=tp, ctx=page_size, tiles=tiles, interpret=interpret)
    cp = comm_params(ex, tiles, H=h)
    ar_scr_spec = {
        **ring_scratch(cp),
        **stage_scratch(cp),
        "res": pltpu.VMEM((mr_comm, h), F32),
    }
    ar_scr_names = sorted(ar_scr_spec.keys())

    # Tile dimensions dividing their respective matrices.
    ck_qkv = min(h, k_tile)
    cn_wo = min(h, n_tile)
    ck_du = min(h, k_tile)
    cn_du = min(i_dense_r, n_tile)
    ck_dd = min(i_dense_r, k_tile)
    cn_dd = min(h, n_tile)
    ck_shu = min(h, k_tile)
    cn_shu = is_r
    ck_shd = is_r
    cn_shd = min(h, n_tile)
    ck_rtr = min(h, k_tile)
    ck_lm = min(h, k_tile)
    cn_lm = min(v_r, n_tile)
    ek_u = min(h, k_tile)
    en_u = min(i_moe, n_tile)
    ek_d = min(i_moe, k_tile)
    en_d = min(h, n_tile)

    for name, val, div in (
        ("ck_qkv", h, ck_qkv),
        ("cn_wo", h, cn_wo),
        ("ck_du", h, ck_du),
        ("cn_du", i_dense_r, cn_du),
        ("ck_dd", i_dense_r, ck_dd),
        ("cn_dd", h, cn_dd),
        ("ck_shu", h, ck_shu),
        ("cn_shd", h, cn_shd),
        ("ck_rtr", h, ck_rtr),
        ("ck_lm", h, ck_lm),
        ("cn_lm", v_r, cn_lm),
        ("ek_u", h, ek_u),
        ("en_u", i_moe, en_u),
        ("ek_d", i_moe, ek_d),
        ("en_d", h, en_d),
    ):
        assert val % div == 0, f"{name}: {val} not divisible by {div}"
    if is_mxfp4:
        assert ek_u % 32 == 0 and ek_d % 32 == 0

    kv_pad_len = max(128, round_up(T, 128))
    n_aux_out = max(1, len(cfg.aux_layers))
    swa = cfg.local_attention_window
    global_every = cfg.global_attention_every_n_layers
    eps = cfg.rms_norm_eps
    theta = cfg.rope_theta
    base_attn_scale = hd**-0.5
    gl_attn_scale = (
        base_attn_scale
        if cfg.global_attention_scale is None
        else base_attn_scale * cfg.global_attention_scale
    )
    routed_scale = cfg.moe_routed_scaling_factor
    logits_out_shape = (mr, v_r) if return_logits else (8, 128)

    scr_desc: list[tuple[str, Any]] = [
        ("stream", pltpu.VMEM((mr, h), F32)),
        ("emb_row", pltpu.VMEM((8, h), F32)),
        ("smalls", pltpu.VMEM((2, _NUM_SMALL_ROWS, h), F32)),
        ("qkn", pltpu.VMEM((2, 2, hd), F32)),
        ("rot_swap", pltpu.VMEM((hd, hd), BF16)),
        ("qkv_w", pltpu.VMEM((2, ck_qkv, qkv_w), BF16)),
        ("wo_w", pltpu.VMEM((2, nh * hd, cn_wo), BF16)),
        ("kv_ring", pltpu.VMEM((2, page_size, 1, 4, hd), FP8)),
        ("kv_new_buf", pltpu.VMEM((2, mr, 1, 4, hd), FP8)),
        ("att_out", pltpu.VMEM((mr, nh * hd), BF16)),
        ("du_w", pltpu.VMEM((2, ck_du, cn_du), BF16)),
        ("dd_w", pltpu.VMEM((2, ck_dd, cn_dd), BF16)),
        ("shu_w", pltpu.VMEM((2, ck_shu, cn_shu), BF16)),
        ("shd_w", pltpu.VMEM((2, ck_shd, cn_shd), BF16)),
        ("rtr_w", pltpu.VMEM((2, ck_rtr, e_tot), F32)),
        ("rbias", pltpu.VMEM((2, e_tot), F32)),
        ("exp_s", pltpu.VMEM((2, h), F32)),
        ("mid_sh", pltpu.VMEM((mr, is_r), BF16)),
        ("mid_moe", pltpu.VMEM((mr, i_moe), BF16)),
        ("mid_dense", pltpu.VMEM((mr, i_dense_r), BF16)),
        ("routed_acc", pltpu.VMEM((mr, h), F32)),
        ("exp_y", pltpu.VMEM((mr, h), F32)),
        ("lm_w", pltpu.VMEM((2, ck_lm, cn_lm), BF16)),
        ("fnorm_b", pltpu.VMEM((h,), F32)),
        ("pairbuf", pltpu.VMEM((mr, 128), F32)),
        ("pairs", pltpu.VMEM((tp, mr, 128), F32)),
        ("fn_sem", pltpu.SemaphoreType.DMA((5,))),
        ("kv_sem", pltpu.SemaphoreType.DMA((2,))),
        ("kv_wr_sem", pltpu.SemaphoreType.DMA((2,))),
        ("aux_sem", pltpu.SemaphoreType.DMA((1,))),
        ("e_sem", pltpu.SemaphoreType.DMA((4,))),
        ("lm_ssem", pltpu.SemaphoreType.DMA((max(1, tp - 1),))),
        ("lm_rsem", pltpu.SemaphoreType.DMA((max(1, tp - 1),))),
    ]
    if return_logits:
        scr_desc.append(("lg_chunk", pltpu.VMEM((mr, cn_lm), F32)))
    if is_mxfp4:
        scr_desc.extend(
            [
                ("eu_p", pltpu.VMEM((2, ek_u // 2, en_u), U8)),
                ("eu_s", pltpu.VMEM((2, ek_u // 32, en_u), U8)),
                ("ed_p", pltpu.VMEM((2, ek_d // 2, en_d), U8)),
                ("ed_s", pltpu.VMEM((2, ek_d // 32, en_d), U8)),
            ]
        )
    else:
        scr_desc.extend(
            [
                ("eu_bf", pltpu.VMEM((2, ek_u, en_u), BF16)),
                ("ed_bf", pltpu.VMEM((2, ek_d, en_d), BF16)),
            ]
        )
    scr_desc.extend((f"ar_{k}", ar_scr_spec[k]) for k in ar_scr_names)
    scr_names = [name for name, _ in scr_desc]
    scr_specs = [spec for _, spec in scr_desc]

    def kernel_body(*all_args: Any) -> None:
        ctrl_ref = all_args[0]
        pt_ref = all_args[1]
        n_w = len(_WT_KEYS)
        w = dict(zip(_WT_KEYS, all_args[2 : 2 + n_w]))
        kv_in_ref = all_args[2 + n_w]
        next_tok_out, kv_new_out, aux_out_ref, logits_out_ref = all_args[
            3 + n_w : 7 + n_w
        ]
        scr = dict(zip(scr_names, all_args[7 + n_w :]))
        ar_scr = {k: scr[f"ar_{k}"] for k in ar_scr_names}

        me = lax.axis_index("tp") if tp > 1 else jnp.int32(0)
        ar = AllReduceRing(cp, ar_scr, me)
        ri = lax.broadcasted_iota(I32, (hd, hd), 0)
        ci = lax.broadcasted_iota(I32, (hd, hd), 1)
        scr["rot_swap"][...] = jnp.where(
            (ri == ci + 1) & ((ci % 2) == 0),
            jnp.float32(-1.0),
            jnp.where(
                (ri + 1 == ci) & ((ri % 2) == 0),
                jnp.float32(1.0),
                jnp.float32(0.0),
            ),
        ).astype(BF16)
        pltpu.make_async_copy(w["fnorm"], scr["fnorm_b"], scr["fn_sem"].at[3]).start()

        # Embedding lookup (token_id -> F32 row on owning rank, split hi/lo in 1 AR).
        lo_v = me * v_r
        emb_rows: list[jax.Array] = []
        for row_i in range(mr):
            tok_i = ctrl_ref[0, row_i]
            pos_i = ctrl_ref[1, row_i]
            in_sh = (pos_i >= 0) & (tok_i >= lo_v) & (tok_i < lo_v + v_r)
            loc_i = jnp.clip(tok_i - lo_v, 0, v_r - 1)
            blk_start = pl.multiple_of((loc_i // 8) * 8, 8)
            cp_e = pltpu.make_async_copy(
                w["emb"].at[pl.ds(blk_start, 8)],
                scr["emb_row"],
                scr["fn_sem"].at[0],
            )
            cp_e.start()
            cp_e.wait()
            sel = lax.broadcasted_iota(I32, (8, 1), 0) == (loc_i % 8)
            row_val = jnp.sum(jnp.where(sel, scr["emb_row"][...], 0.0), axis=0)
            emb_rows.append(jnp.where(in_sh, row_val, 0.0))
        emb_acc = jnp.stack(emb_rows, axis=0)

        # Prefetch layer-0 metadata & barrier before any remote DMA.
        pltpu.make_async_copy(
            w["smalls"].at[0], scr["smalls"].at[0], scr["fn_sem"].at[1]
        ).start()
        pltpu.make_async_copy(
            w["qk_norms"].at[0], scr["qkn"].at[0], scr["fn_sem"].at[2]
        ).start()
        if tp > 1:
            barrier = pltpu.get_barrier_semaphore()
            for off in range(1, tp):
                pl.semaphore_signal(
                    barrier,
                    1,
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(barrier, tp - 1)

        hi_emb = emb_acc.astype(BF16).astype(F32)
        lo_emb = round_bf16(emb_acc - hi_emb)
        emb_parts = [hi_emb, lo_emb]
        if mr_comm > 2 * mr:
            emb_parts.append(jnp.zeros((mr_comm - 2 * mr, h), F32))
        emb_red = ar.allreduce(0, jnp.concatenate(emb_parts, axis=0), jnp.bool_(True))
        scr["stream"][...] = emb_red[:mr] + emb_red[mr : 2 * mr]

        def _capture_aux_if_needed(next_l_val: int) -> None:
            for ai, target_l in enumerate(cfg.aux_layers):
                if target_l == next_l_val:
                    cp_ax = pltpu.make_async_copy(
                        scr["stream"], aux_out_ref.at[ai], scr["aux_sem"].at[0]
                    )
                    cp_ax.start()
                    cp_ax.wait()

        _capture_aux_if_needed(0)

        # Precompute RoPE cos/sin for all `mr` token positions (`[mr, hd]`).
        q_pos_all = jnp.stack([ctrl_ref[1, i] for i in range(mr)])
        pos_vec = jnp.maximum(q_pos_all, 0).astype(F32)[:, None]
        pair_idx = (lax.broadcasted_iota(I32, (1, hd), 1) // 2).astype(F32)
        inv_freq = 1.0 / (theta ** (2.0 * pair_idx / float(hd)))
        angles = pos_vec * inv_freq
        cos_all = jnp.cos(angles)
        sin_all = jnp.sin(angles)

        def _apply_rope(x_f32_or_bf16: jax.Array) -> jax.Array:
            x_bf = x_f32_or_bf16.astype(BF16)
            x_rot = jnp.dot(x_bf, scr["rot_swap"][...], preferred_element_type=F32)
            return (x_bf.astype(F32) * cos_all + x_rot * sin_all).astype(BF16)

        def _tiled_gemm_k(
            x_bf: jax.Array,
            w_hbm: Any,
            l_idx: Any,
            buf: Any,
            k_tot: int,
            n_tot: int,
            ck: int,
            sem: Any,
        ) -> jax.Array:
            n_chunks = k_tot // ck
            pltpu.make_async_copy(w_hbm.at[l_idx, pl.ds(0, ck)], buf.at[0], sem).start()
            acc = jnp.zeros((mr, n_tot), F32)
            for kc in range(n_chunks):
                s = kc % 2
                pltpu.make_async_copy(
                    w_hbm.at[l_idx, pl.ds(kc * ck, ck)], buf.at[s], sem
                ).wait()
                if kc + 1 < n_chunks:
                    pltpu.make_async_copy(
                        w_hbm.at[l_idx, pl.ds((kc + 1) * ck, ck)],
                        buf.at[1 - s],
                        sem,
                    ).start()
                acc = acc + jnp.dot(
                    x_bf[:, kc * ck : (kc + 1) * ck],
                    buf[s],
                    preferred_element_type=F32,
                )
            return acc

        def _tiled_gemm_kn(
            x_bf: jax.Array,
            w_hbm: Any,
            l_idx: Any,
            buf: Any,
            k_tot: int,
            n_tot: int,
            ck: int,
            cn: int,
            sem: Any,
        ) -> jax.Array:
            k_chunks = k_tot // ck
            n_chunks = n_tot // cn
            pltpu.make_async_copy(
                w_hbm.at[l_idx, pl.ds(0, ck), pl.ds(0, cn)], buf.at[0], sem
            ).start()
            outs: list[jax.Array] = []
            step_idx = 0
            for nc in range(n_chunks):
                acc_n = jnp.zeros((mr, cn), F32)
                for kc in range(k_chunks):
                    s = step_idx % 2
                    pltpu.make_async_copy(
                        w_hbm.at[l_idx, pl.ds(kc * ck, ck), pl.ds(nc * cn, cn)],
                        buf.at[s],
                        sem,
                    ).wait()
                    nxt = step_idx + 1
                    if nxt < n_chunks * k_chunks:
                        n_nc = nxt // k_chunks
                        n_kc = nxt % k_chunks
                        pltpu.make_async_copy(
                            w_hbm.at[l_idx, pl.ds(n_kc * ck, ck), pl.ds(n_nc * cn, cn)],
                            buf.at[1 - s],
                            sem,
                        ).start()
                    acc_n = acc_n + jnp.dot(
                        x_bf[:, kc * ck : (kc + 1) * ck],
                        buf[s],
                        preferred_element_type=F32,
                    )
                    step_idx += 1
                outs.append(acc_n)
            return outs[0] if len(outs) == 1 else jnp.concatenate(outs, axis=1)

        kv_cols = lax.broadcasted_iota(I32, (1, page_size), 1)
        new_cols = lax.broadcasted_iota(I32, (1, kv_pad_len), 1)
        mr_rows_iota = lax.broadcasted_iota(I32, (mr, 1), 0)

        def _run_attention(li: Any, slot: int, is_local: bool, first_attn: Any) -> None:
            sm_slot = scr["smalls"][slot]
            qk_slot = scr["qkn"][slot]
            x_in = _rmsnorm_f32(scr["stream"][...], sm_slot[_S_ATTN_NORM], eps).astype(
                BF16
            )
            qkv = _tiled_gemm_k(
                x_in,
                w["wqkv"],
                li,
                scr["qkv_w"],
                h,
                qkv_w,
                ck_qkv,
                scr["fn_sem"].at[0],
            ).astype(BF16)

            q_norm_w = qk_slot[0]
            k_norm_w = qk_slot[1]
            attn_scale = base_attn_scale if is_local else gl_attn_scale

            # QK RMSNorm + optional RoPE (local layers only)
            q_heads: list[jax.Array] = []
            for hi in range(nh):
                qh = _rmsnorm_f32(
                    qkv[:, hi * hd : (hi + 1) * hd], q_norm_w, eps
                ).astype(BF16)
                if is_local:
                    qh = _apply_rope(qh)
                q_heads.append(qh)

            k_vec = _rmsnorm_f32(qkv[:, nh * hd : (nh + 1) * hd], k_norm_w, eps).astype(
                BF16
            )
            if is_local:
                k_vec = _apply_rope(k_vec)
            v_vec = qkv[:, (nh + 1) * hd : (nh + 2) * hd]

            k_fp8 = k_vec.astype(FP8)
            v_fp8 = v_vec.astype(FP8)
            z_fp8 = jnp.zeros((mr, hd), FP8)
            kv_new_4d = jnp.stack([k_fp8, v_fp8, z_fp8, z_fp8], axis=1)[
                :, None, :, :
            ]  # [mr, 1, 4, hd] FP8

            @pl.when(li >= 2)
            def _wait_prev_kv_new():
                pltpu.make_async_copy(
                    scr["kv_new_buf"].at[slot],
                    kv_new_out.at[li - 2],
                    scr["kv_wr_sem"].at[slot],
                ).wait()

            scr["kv_new_buf"][slot] = kv_new_4d
            pltpu.make_async_copy(
                scr["kv_new_buf"].at[slot],
                kv_new_out.at[li],
                scr["kv_wr_sem"].at[slot],
            ).start()

            # Process each sequence `b` over `[b*T : (b+1)*T]`.
            scr["att_out"][...] = jnp.zeros((mr, nh * hd), BF16)
            kv_hbm_l = kv_in_ref.at[0, li]
            max_seq_pages = pt_ref.shape[1]

            for b in range(max_reqs):
                r0 = b * T
                p0 = ctrl_ref[1, r0]

                @pl.when(p0 >= 0)
                def _seq_attn(*, b: int = b, r0: int = r0, p0: Any = p0) -> None:
                    # Build Q block `[q_nh_t, hd]` (rows t*nh + h).
                    q_list = []
                    for t in range(T):
                        for hi in range(nh):
                            q_list.append(q_heads[hi][r0 + t : r0 + t + 1])
                    while len(q_list) < q_nh_t:
                        q_list.append(jnp.zeros((1, hd), BF16))
                    q_blk = jnp.concatenate(q_list, axis=0)  # [q_nh_t, hd] BF16

                    q_row_pos = jnp.stack(
                        [
                            ctrl_ref[1, r0 + (row // nh)]
                            if (row // nh) < T
                            else jnp.int32(-1)
                            for row in range(q_nh_t)
                        ]
                    )[:, None]  # [q_nh_t, 1]
                    q_valid = q_row_pos >= 0

                    start_pos = (
                        jnp.maximum(jnp.int32(0), p0 - (swa - 1))
                        if is_local
                        else jnp.int32(0)
                    )
                    start_pg = start_pos // page_size
                    # Historical pages cover [start_pos, p0 - 1].
                    n_hist = jnp.where(
                        p0 > start_pos,
                        ((p0 - 1) // page_size) - start_pg + 1,
                        jnp.int32(0),
                    )

                    m_st = jnp.full((q_nh_t, 1), -1e30, F32)
                    l_st = jnp.zeros((q_nh_t, 1), F32)
                    acc_st = jnp.zeros((q_nh_t, hd), F32)

                    def _page_step(pi: Any, st: tuple[jax.Array, jax.Array, jax.Array]):
                        m_c, l_c, acc_c = st
                        s_buf = pi % 2
                        pg = start_pg + pi
                        pt_id = pt_ref[b, jnp.clip(pg, 0, max_seq_pages - 1)]
                        pltpu.make_async_copy(
                            kv_hbm_l.at[pt_id],
                            scr["kv_ring"].at[s_buf],
                            scr["kv_sem"].at[s_buf],
                        ).wait()

                        @pl.when(pi + 1 < n_hist)
                        def _prefetch_pg():
                            n_pg = pg + 1
                            n_pt = pt_ref[b, jnp.clip(n_pg, 0, max_seq_pages - 1)]
                            pltpu.make_async_copy(
                                kv_hbm_l.at[n_pt],
                                scr["kv_ring"].at[1 - s_buf],
                                scr["kv_sem"].at[1 - s_buf],
                            ).start()

                        kv_pg = scr["kv_ring"][s_buf]
                        kp = kv_pg[:, 0, 0, :].astype(BF16)
                        vp = kv_pg[:, 0, 1, :].astype(BF16)

                        sc = (
                            lax.dot_general(
                                q_blk,
                                kp,
                                (((1,), (1,)), ((), ())),
                                preferred_element_type=F32,
                            )
                            * attn_scale
                        )
                        k_pos = pg * page_size + kv_cols
                        allowed = q_valid & (k_pos < p0)
                        if is_local:
                            allowed = allowed & (k_pos > q_row_pos - swa)
                        sc = jnp.where(allowed, sc, -1e30)
                        rmax = jnp.max(sc, axis=-1, keepdims=True)
                        m_n = jnp.maximum(m_c, rmax)
                        alpha = jnp.exp(m_c - m_n)
                        pr = jnp.exp(sc - m_n)
                        pv = lax.dot_general(
                            pr.astype(BF16),
                            vp,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=F32,
                        )
                        l_new = l_c * alpha + jnp.sum(pr, axis=-1, keepdims=True)
                        return m_n, l_new, acc_c * alpha + pv

                    def _run_hist():
                        p_id0 = pt_ref[b, jnp.clip(start_pg, 0, max_seq_pages - 1)]
                        pltpu.make_async_copy(
                            kv_hbm_l.at[p_id0],
                            scr["kv_ring"].at[0],
                            scr["kv_sem"].at[0],
                        ).start()
                        return lax.fori_loop(
                            0, n_hist, _page_step, (m_st, l_st, acc_st)
                        )

                    m_st, l_st, acc_st = lax.cond(
                        n_hist > 0, _run_hist, lambda: (m_st, l_st, acc_st)
                    )

                    # Local `T` tokens attention (padded to `[kv_pad_len, hd]`).
                    k_loc = jnp.concatenate(
                        [
                            k_fp8[r0 : r0 + T].astype(BF16),
                            jnp.zeros((kv_pad_len - T, hd), BF16),
                        ],
                        axis=0,
                    )
                    v_loc = jnp.concatenate(
                        [
                            v_fp8[r0 : r0 + T].astype(BF16),
                            jnp.zeros((kv_pad_len - T, hd), BF16),
                        ],
                        axis=0,
                    )
                    sc_loc = (
                        lax.dot_general(
                            q_blk,
                            k_loc,
                            (((1,), (1,)), ((), ())),
                            preferred_element_type=F32,
                        )
                        * attn_scale
                    )
                    new_pos = jnp.concatenate(
                        [
                            q_pos_all[r0 : r0 + T],
                            jnp.full((kv_pad_len - T,), -1, I32),
                        ]
                    )[None, :]
                    allow_loc = (
                        q_valid
                        & (new_cols < T)
                        & (new_pos >= 0)
                        & (new_pos <= q_row_pos)
                    )
                    if is_local:
                        allow_loc = allow_loc & (new_pos > q_row_pos - swa)
                    sc_loc = jnp.where(allow_loc, sc_loc, -1e30)
                    rmax_l = jnp.max(sc_loc, axis=-1, keepdims=True)
                    m_n = jnp.maximum(m_st, rmax_l)
                    alpha_l = jnp.exp(m_st - m_n)
                    pr_l = jnp.exp(sc_loc - m_n)
                    pv_l = lax.dot_general(
                        pr_l.astype(BF16),
                        v_loc,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=F32,
                    )
                    l_tot_seq = l_st * alpha_l + jnp.sum(pr_l, axis=-1, keepdims=True)
                    acc_tot_seq = acc_st * alpha_l + pv_l
                    out_seq = jnp.where(
                        q_valid & (l_tot_seq > 0.0), acc_tot_seq / l_tot_seq, 0.0
                    ).astype(BF16)

                    seq_att_rows = jnp.concatenate(
                        [
                            jnp.concatenate(
                                [
                                    out_seq[t * nh + hi : t * nh + hi + 1]
                                    for hi in range(nh)
                                ],
                                axis=1,
                            )
                            for t in range(T)
                        ],
                        axis=0,
                    )
                    pad_parts = []
                    if r0 > 0:
                        pad_parts.append(jnp.zeros((r0, nh * hd), BF16))
                    pad_parts.append(seq_att_rows)
                    if mr - r0 - T > 0:
                        pad_parts.append(jnp.zeros((mr - r0 - T, nh * hd), BF16))
                    padded_seq = (
                        pad_parts[0]
                        if len(pad_parts) == 1
                        else jnp.concatenate(pad_parts, axis=0)
                    )
                    seq_mask = (mr_rows_iota >= r0) & (mr_rows_iota < r0 + T)
                    scr["att_out"][...] = jnp.where(
                        seq_mask, padded_seq, scr["att_out"][...]
                    )

            wo_out = _tiled_gemm_kn(
                scr["att_out"][...],
                w["wo"],
                li,
                scr["wo_w"],
                nh * hd,
                h,
                nh * hd,
                cn_wo,
                scr["fn_sem"].at[0],
            )
            wo_pack = jnp.concatenate(
                [wo_out, jnp.zeros((mr_comm - mr, h), F32)], axis=0
            )
            wo_sum = ar.allreduce(1, wo_pack, first_attn)[:mr]
            wo_bf = round_bf16(wo_sum)
            post_att = _rmsnorm_f32(wo_bf, sm_slot[_S_POST_ATTN_NORM], eps)
            scr["stream"][...] = (
                sm_slot[_S_ATTN_B] * post_att + sm_slot[_S_ATTN_R] * scr["stream"][...]
            )

        def _run_dense_ffn(di_idx: int, slot: int) -> None:
            sm_slot = scr["smalls"][slot]
            x_ff = _rmsnorm_f32(scr["stream"][...], sm_slot[_S_FFN_NORM], eps).astype(
                BF16
            )
            up_out = _tiled_gemm_kn(
                x_ff,
                w["dense_up"],
                di_idx,
                scr["du_w"],
                h,
                i_dense_r,
                ck_du,
                cn_du,
                scr["fn_sem"].at[0],
            )
            scr["mid_dense"][...] = _relu2_bf16(up_out)
            dn_out = _tiled_gemm_kn(
                scr["mid_dense"][...],
                w["dense_down"],
                di_idx,
                scr["dd_w"],
                i_dense_r,
                h,
                ck_dd,
                cn_dd,
                scr["fn_sem"].at[0],
            )
            dn_pack = jnp.concatenate(
                [dn_out, jnp.zeros((mr_comm - mr, h), F32)], axis=0
            )
            ffn_sum = ar.allreduce(0, dn_pack, jnp.bool_(False))[:mr]
            post_ff = _rmsnorm_f32(round_bf16(ffn_sum), sm_slot[_S_POST_FFN_NORM], eps)
            scr["stream"][...] = (
                sm_slot[_S_FFN_B] * post_ff + sm_slot[_S_FFN_R] * scr["stream"][...]
            )

        def _run_moe_ffn(mi: Any, slot: int) -> None:
            sm_slot = scr["smalls"][slot]
            x_ff = _rmsnorm_f32(scr["stream"][...], sm_slot[_S_FFN_NORM], eps).astype(
                BF16
            )

            # 1. Shared expert (TP-sharded).
            sh_h = _tiled_gemm_k(
                x_ff,
                w["sh_up"],
                mi,
                scr["shu_w"],
                h,
                is_r,
                ck_shu,
                scr["fn_sem"].at[0],
            )
            scr["mid_sh"][...] = _relu2_bf16(sh_h)
            sh_part = _tiled_gemm_kn(
                scr["mid_sh"][...],
                w["sh_down"],
                mi,
                scr["shd_w"],
                is_r,
                h,
                ck_shd,
                cn_shd,
                scr["fn_sem"].at[0],
            )

            # 2. Router FP32 logits -> sigmoid + bias topk + normalized sqrt(8) weights.
            pltpu.make_async_copy(
                w["router_bias"].at[mi], scr["rbias"].at[slot], scr["fn_sem"].at[4]
            ).start()
            rtr_logits = _tiled_gemm_k(
                x_ff.astype(F32),
                w["router_w"],
                mi,
                scr["rtr_w"],
                h,
                e_tot,
                ck_rtr,
                scr["fn_sem"].at[0],
            )
            pltpu.make_async_copy(
                w["router_bias"].at[mi], scr["rbias"].at[slot], scr["fn_sem"].at[4]
            ).wait()
            q_active_f = jnp.where(q_pos_all >= 0, jnp.float32(1.0), jnp.float32(0.0))
            scores = jax.nn.sigmoid(rtr_logits) * lax.broadcast_in_dim(
                q_active_f, (mr, e_tot), (0,)
            )  # [mr, e_tot] F32
            ranked = scores + scr["rbias"][slot][None, :]
            iota_e = lax.broadcasted_iota(I32, (mr, e_tot), 1)
            chosen_ids_l = []
            chosen_w_l = []
            for _ in range(topk):
                cmax = jnp.max(ranked, axis=-1, keepdims=True)
                best_e = jnp.min(
                    jnp.where(ranked == cmax, iota_e, e_tot), axis=-1, keepdims=True
                )
                hit_e = iota_e == best_e
                chosen_ids_l.append(best_e[:, 0])
                chosen_w_l.append(jnp.sum(jnp.where(hit_e, scores, 0.0), axis=-1))
                ranked = jnp.where(hit_e, -1e30, ranked)
            topk_ids = jnp.stack(chosen_ids_l, axis=1)  # [mr, topk]
            topk_w_raw = jnp.stack(chosen_w_l, axis=1)  # [mr, topk]
            topk_w = (
                topk_w_raw
                / (jnp.sum(topk_w_raw, axis=-1, keepdims=True) + 1e-20)
                * routed_scale
            )
            topk_w = round_bf16(topk_w)

            # 3. EP-local routed experts (`e_loc in 0..er-1`).
            scr["routed_acc"][...] = jnp.zeros((mr, h), F32)
            e_base = me * er

            def _expert_gemm_kn(
                x_in_mat: jax.Array,
                w_q_hbm: Any,
                w_s_hbm: Any,
                w_bf_buf: Any,
                w_p_buf: Any,
                w_s_buf: Any,
                mi_idx: Any,
                e_loc_idx: Any,
                k_tot: int,
                n_tot: int,
                ek: int,
                en: int,
                out_vmem: Any,
                apply_relu2: bool,
            ) -> None:
                n_chunks = n_tot // en
                k_chunks = k_tot // ek
                if is_mxfp4:
                    pltpu.make_async_copy(
                        w_q_hbm.at[mi_idx, e_loc_idx, pl.ds(0, ek // 2), pl.ds(0, en)],
                        w_p_buf.at[0],
                        scr["e_sem"].at[0],
                    ).start()
                    pltpu.make_async_copy(
                        w_s_hbm.at[mi_idx, e_loc_idx, pl.ds(0, ek // 32), pl.ds(0, en)],
                        w_s_buf.at[0],
                        scr["e_sem"].at[1],
                    ).start()
                else:
                    pltpu.make_async_copy(
                        w_q_hbm.at[mi_idx, e_loc_idx, pl.ds(0, ek), pl.ds(0, en)],
                        w_bf_buf.at[0],
                        scr["e_sem"].at[0],
                    ).start()

                step_i = 0
                for nc in range(n_chunks):
                    acc = jnp.zeros((mr, en), F32)
                    for kc in range(k_chunks):
                        s = step_i % 2
                        if is_mxfp4:
                            pltpu.make_async_copy(
                                w_q_hbm.at[
                                    mi_idx,
                                    e_loc_idx,
                                    pl.ds(kc * (ek // 2), ek // 2),
                                    pl.ds(nc * en, en),
                                ],
                                w_p_buf.at[s],
                                scr["e_sem"].at[0],
                            ).wait()
                            pltpu.make_async_copy(
                                w_s_hbm.at[
                                    mi_idx,
                                    e_loc_idx,
                                    pl.ds(kc * (ek // 32), ek // 32),
                                    pl.ds(nc * en, en),
                                ],
                                w_s_buf.at[s],
                                scr["e_sem"].at[1],
                            ).wait()
                        else:
                            pltpu.make_async_copy(
                                w_q_hbm.at[
                                    mi_idx,
                                    e_loc_idx,
                                    pl.ds(kc * ek, ek),
                                    pl.ds(nc * en, en),
                                ],
                                w_bf_buf.at[s],
                                scr["e_sem"].at[0],
                            ).wait()
                        nxt = step_i + 1
                        if nxt < n_chunks * k_chunks:
                            n_nc = nxt // k_chunks
                            n_kc = nxt % k_chunks
                            if is_mxfp4:
                                pltpu.make_async_copy(
                                    w_q_hbm.at[
                                        mi_idx,
                                        e_loc_idx,
                                        pl.ds(n_kc * (ek // 2), ek // 2),
                                        pl.ds(n_nc * en, en),
                                    ],
                                    w_p_buf.at[1 - s],
                                    scr["e_sem"].at[0],
                                ).start()
                                pltpu.make_async_copy(
                                    w_s_hbm.at[
                                        mi_idx,
                                        e_loc_idx,
                                        pl.ds(n_kc * (ek // 32), ek // 32),
                                        pl.ds(n_nc * en, en),
                                    ],
                                    w_s_buf.at[1 - s],
                                    scr["e_sem"].at[1],
                                ).start()
                            else:
                                pltpu.make_async_copy(
                                    w_q_hbm.at[
                                        mi_idx,
                                        e_loc_idx,
                                        pl.ds(n_kc * ek, ek),
                                        pl.ds(n_nc * en, en),
                                    ],
                                    w_bf_buf.at[1 - s],
                                    scr["e_sem"].at[0],
                                ).start()
                        w_tile = (
                            _dequant_mxfp4_tile(w_p_buf[s], w_s_buf[s], ek, en)
                            if is_mxfp4
                            else w_bf_buf[s]
                        )
                        acc = acc + jnp.dot(
                            x_in_mat[:, kc * ek : (kc + 1) * ek],
                            w_tile,
                            preferred_element_type=F32,
                        )
                        step_i += 1
                    val = _relu2_bf16(acc) if apply_relu2 else round_bf16(acc)
                    out_vmem[:, nc * en : (nc + 1) * en] = val

            def _expert_step(e_loc: Any, _: Any) -> None:
                g_e = e_base + e_loc
                tok_w_1d = jnp.sum(jnp.where(topk_ids == g_e, topk_w, 0.0), axis=1)
                is_hit = jnp.max(tok_w_1d) > 0.0

                @pl.when(is_hit)
                def _run_local_expert():
                    pltpu.make_async_copy(
                        w["expert_scale"].at[mi, e_loc],
                        scr["exp_s"].at[0],
                        scr["e_sem"].at[3],
                    ).start()
                    _expert_gemm_kn(
                        x_ff,
                        w["e_up"],
                        w["e_up_s"],
                        scr.get("eu_bf"),
                        scr.get("eu_p"),
                        scr.get("eu_s"),
                        mi,
                        e_loc,
                        h,
                        i_moe,
                        ek_u,
                        en_u,
                        scr["mid_moe"],
                        True,
                    )
                    _expert_gemm_kn(
                        scr["mid_moe"][...],
                        w["e_down"],
                        w["e_down_s"],
                        scr.get("ed_bf"),
                        scr.get("ed_p"),
                        scr.get("ed_s"),
                        mi,
                        e_loc,
                        i_moe,
                        h,
                        ek_d,
                        en_d,
                        scr["exp_y"],
                        False,
                    )

                    pltpu.make_async_copy(
                        w["expert_scale"].at[mi, e_loc],
                        scr["exp_s"].at[0],
                        scr["e_sem"].at[3],
                    ).wait()
                    y_norm = _rmsnorm_f32(
                        scr["exp_y"][...], scr["exp_s"][0], eps
                    ).astype(BF16)
                    tok_w_mat = lax.broadcast_in_dim(tok_w_1d, (mr, h), (0,))
                    scr["routed_acc"][...] = (
                        scr["routed_acc"][...] + y_norm.astype(F32) * tok_w_mat
                    )

            lax.fori_loop(0, er, _expert_step, None)

            # Pack routed_acc + shared_part into ONE AllReduceRing collective.
            moe_parts = [round_bf16(scr["routed_acc"][...]), sh_part]
            if mr_comm > 2 * mr:
                moe_parts.append(jnp.zeros((mr_comm - 2 * mr, h), F32))
            comb_sum = ar.allreduce(
                0, jnp.concatenate(moe_parts, axis=0), jnp.bool_(False)
            )
            routed_sum = round_bf16(comb_sum[:mr])
            sh_normed = _rmsnorm_f32(
                round_bf16(comb_sum[mr : 2 * mr]), sm_slot[_S_SH_OUT_NORM], eps
            ).astype(BF16)
            moe_branch = (
                routed_sum.astype(BF16).astype(F32) + sh_normed.astype(F32)
            ).astype(BF16)
            post_ff = _rmsnorm_f32(moe_branch, sm_slot[_S_POST_FFN_NORM], eps)
            scr["stream"][...] = (
                sm_slot[_S_FFN_B] * post_ff + sm_slot[_S_FFN_R] * scr["stream"][...]
            )

        # Dense leading layers (0 .. l_dense - 1).
        for li in range(l_dense):
            slot = li % 2
            pltpu.make_async_copy(
                w["smalls"].at[li], scr["smalls"].at[slot], scr["fn_sem"].at[1]
            ).wait()
            pltpu.make_async_copy(
                w["qk_norms"].at[li], scr["qkn"].at[slot], scr["fn_sem"].at[2]
            ).wait()
            if li + 1 < l_tot:
                pltpu.make_async_copy(
                    w["smalls"].at[li + 1],
                    scr["smalls"].at[1 - slot],
                    scr["fn_sem"].at[1],
                ).start()
                pltpu.make_async_copy(
                    w["qk_norms"].at[li + 1],
                    scr["qkn"].at[1 - slot],
                    scr["fn_sem"].at[2],
                ).start()
            _run_attention(li, slot, cfg.is_local_layer(li), jnp.bool_(li == 0))
            _run_dense_ffn(li, slot)
            _capture_aux_if_needed(li + 1)

        # Sparse MoE layers (l_dense .. l_tot - 1).
        def _moe_layer_step(li: Any, _: Any) -> None:
            slot = li % 2
            pltpu.make_async_copy(
                w["smalls"].at[li], scr["smalls"].at[slot], scr["fn_sem"].at[1]
            ).wait()
            pltpu.make_async_copy(
                w["qk_norms"].at[li], scr["qkn"].at[slot], scr["fn_sem"].at[2]
            ).wait()

            @pl.when(li + 1 < l_tot)
            def _prefetch_next_meta():
                pltpu.make_async_copy(
                    w["smalls"].at[li + 1],
                    scr["smalls"].at[1 - slot],
                    scr["fn_sem"].at[1],
                ).start()
                pltpu.make_async_copy(
                    w["qk_norms"].at[li + 1],
                    scr["qkn"].at[1 - slot],
                    scr["fn_sem"].at[2],
                ).start()

            is_gl = lax.rem(li + 1, global_every) == 0
            first_att = (li == 0) if l_dense == 0 else jnp.bool_(False)
            jax.lax.cond(
                is_gl,
                lambda: _run_attention(li, slot, False, first_att),
                lambda: _run_attention(li, slot, True, first_att),
            )
            _run_moe_ffn(li - l_dense, slot)
            for ai, target_l in enumerate(cfg.aux_layers):
                if target_l > l_dense:

                    @pl.when((li + 1) == target_l)
                    def _aux_wr(ai=ai):
                        cp_ax = pltpu.make_async_copy(
                            scr["stream"], aux_out_ref.at[ai], scr["aux_sem"].at[0]
                        )
                        cp_ax.start()
                        cp_ax.wait()

        if l_moe > 0:
            lax.fori_loop(l_dense, l_tot, _moe_layer_step, None)

        for d_li in range(max(0, l_tot - 2), l_tot):
            pltpu.make_async_copy(
                scr["kv_new_buf"].at[d_li % 2],
                kv_new_out.at[d_li],
                scr["kv_wr_sem"].at[d_li % 2],
            ).wait()

        ar.drain_sends()

        # Final RMSNorm + LM Head + greedy argmax across vocab shards.
        pltpu.make_async_copy(w["fnorm"], scr["fnorm_b"], scr["fn_sem"].at[3]).wait()
        h_final = _rmsnorm_f32(scr["stream"][...], scr["fnorm_b"][...], eps).astype(
            BF16
        )

        n_lm_chunks = v_r // cn_lm
        k_lm_chunks = h // ck_lm
        pltpu.make_async_copy(
            w["lmw"].at[pl.ds(0, ck_lm), pl.ds(0, cn_lm)],
            scr["lm_w"].at[0],
            scr["fn_sem"].at[0],
        ).start()

        loc_max = jnp.full((mr, 1), -1e30, F32)
        loc_idx = jnp.zeros((mr, 1), I32)
        iota_lm = lax.broadcasted_iota(I32, (mr, cn_lm), 1)
        lm_step = 0
        for nc in range(n_lm_chunks):
            acc_lm = jnp.zeros((mr, cn_lm), F32)
            for kc in range(k_lm_chunks):
                s = lm_step % 2
                pltpu.make_async_copy(
                    w["lmw"].at[pl.ds(kc * ck_lm, ck_lm), pl.ds(nc * cn_lm, cn_lm)],
                    scr["lm_w"].at[s],
                    scr["fn_sem"].at[0],
                ).wait()
                nxt = lm_step + 1
                if nxt < n_lm_chunks * k_lm_chunks:
                    n_nc = nxt // k_lm_chunks
                    n_kc = nxt % k_lm_chunks
                    pltpu.make_async_copy(
                        w["lmw"].at[
                            pl.ds(n_kc * ck_lm, ck_lm), pl.ds(n_nc * cn_lm, cn_lm)
                        ],
                        scr["lm_w"].at[1 - s],
                        scr["fn_sem"].at[0],
                    ).start()
                acc_lm = acc_lm + jnp.dot(
                    h_final[:, kc * ck_lm : (kc + 1) * ck_lm],
                    scr["lm_w"][s],
                    preferred_element_type=F32,
                )
                lm_step += 1

            if return_logits:
                scr["lg_chunk"][...] = acc_lm
                cp_lg = pltpu.make_async_copy(
                    scr["lg_chunk"],
                    logits_out_ref.at[:, pl.ds(nc * cn_lm, cn_lm)],
                    scr["fn_sem"].at[2],
                )
                cp_lg.start()
                cp_lg.wait()
            cmax = jnp.max(acc_lm, axis=-1, keepdims=True)
            cidx = nc * cn_lm + jnp.min(
                jnp.where(acc_lm == cmax, iota_lm, cn_lm), axis=-1, keepdims=True
            )
            take_new = cmax > loc_max
            loc_max = jnp.where(take_new, cmax, loc_max)
            loc_idx = jnp.where(take_new, cidx, loc_idx)

        scr["pairbuf"][...] = jnp.concatenate(
            [
                loc_max,
                (me * v_r + loc_idx).astype(F32),
                jnp.zeros((mr, 126), F32),
            ],
            axis=1,
        )
        scr["pairs"][me] = scr["pairbuf"][...]
        if tp > 1:
            descs = [
                pltpu.make_async_remote_copy(
                    src_ref=scr["pairbuf"],
                    dst_ref=scr["pairs"].at[me],
                    send_sem=scr["lm_ssem"].at[off - 1],
                    recv_sem=scr["lm_rsem"].at[off - 1],
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for off in range(1, tp)
            ]
            for d in descs:
                d.start()
            for d in descs:
                d.wait_recv()
            for d in descs:
                d.wait_send()

        all_vals = scr["pairs"][:, :, 0]  # [tp, mr]
        top_val = jnp.max(all_vals, axis=0)  # [mr]
        wiota = lax.broadcasted_iota(I32, (tp, mr), 0)
        win_r = jnp.min(jnp.where(all_vals == top_val[None, :], wiota, tp), axis=0)
        tok_ids = jnp.sum(
            jnp.where(wiota == win_r[None, :], scr["pairs"][:, :, 1], 0.0), axis=0
        ).astype(I32)
        next_tok_out[...] = tok_ids

    def _scatter_kv_body(
        ctrl_ref: Any,
        pt_ref: Any,
        kv_new_ref: Any,
        kv_in_ref: Any,
        kv_out_ref: Any,
        kv_buf: Any,
        kv_tail: Any,
        kv_sem: Any,
        wr_sem: Any,
    ) -> None:
        max_seq_pages = pt_ref.shape[1]
        page_rows_iota = lax.broadcasted_iota(I32, (page_size, 1), 0)
        pltpu.make_async_copy(kv_new_ref.at[0], kv_buf.at[0], kv_sem.at[0]).start()

        def _scatter_layer(li: Any, _: Any) -> None:
            s = li % 2
            pltpu.make_async_copy(kv_new_ref.at[li], kv_buf.at[s], kv_sem.at[s]).wait()

            @pl.when(li + 1 < l_tot)
            def _prefetch_next_kv():
                pltpu.make_async_copy(
                    kv_new_ref.at[li + 1], kv_buf.at[1 - s], kv_sem.at[1 - s]
                ).start()

            kv_new_4d = kv_buf[s]
            kv_hbm_l = kv_in_ref.at[0, li]
            kv_out_l = kv_out_ref.at[0, li]

            for b in range(max_reqs):
                r0 = b * T
                p0 = ctrl_ref[1, r0]

                @pl.when(p0 >= 0)
                def _scatter_req(*, b: int = b, r0: int = r0, p0: Any = p0) -> None:
                    pg0 = p0 // page_size
                    p_max = p0
                    for t in range(1, T):
                        p_max = jnp.maximum(p_max, ctrl_ref[1, r0 + t])
                    pg1 = p_max // page_size

                    def _patch_page(pg_val: Any) -> None:
                        pt_w = pt_ref[b, jnp.clip(pg_val, 0, max_seq_pages - 1)]
                        cp_rd = pltpu.make_async_copy(
                            kv_hbm_l.at[pt_w], kv_tail, wr_sem.at[0]
                        )
                        cp_rd.start()
                        cp_rd.wait()
                        cur_kv = kv_tail[...]
                        for t in range(T):
                            pt_tok = ctrl_ref[1, r0 + t]
                            match = (
                                (pt_tok >= 0)
                                & ((pt_tok // page_size) == pg_val)
                                & (page_rows_iota == (pt_tok % page_size))
                            )[:, None, None, :]
                            cur_kv = jnp.where(
                                match, kv_new_4d[r0 + t : r0 + t + 1], cur_kv
                            )
                        kv_tail[...] = cur_kv
                        cp_wr = pltpu.make_async_copy(
                            kv_tail, kv_out_l.at[pt_w], wr_sem.at[0]
                        )
                        cp_wr.start()
                        cp_wr.wait()

                    _patch_page(pg0)

                    @pl.when(pg1 > pg0)
                    def _second_page():
                        _patch_page(pg1)

        lax.fori_loop(0, l_tot, _scatter_layer, None)

    in_specs_pallas = [
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
    ] + [pl.BlockSpec(memory_space=pltpu.HBM)] * (len(_WT_KEYS) + 1)
    out_specs_pallas = [
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM if return_logits else pltpu.VMEM),
    ]
    scatter_in_specs = [
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    scatter_scr_specs = [
        pltpu.VMEM((2, mr, 1, 4, hd), FP8),
        pltpu.VMEM((page_size, 1, 4, hd), FP8),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((1,)),
    ]

    def _run_per_rank(
        ctrl: jax.Array,
        page_table: jax.Array,
        weights: Mapping[str, jax.Array],
        kv_caches: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        w_list = [weights[k][0] for k in _WT_KEYS]
        ctrl_l = ctrl[0] if ctrl.ndim == 3 else ctrl
        pt_l = page_table[0] if page_table.ndim == 3 else page_table
        call = pl.pallas_call(
            kernel_body,
            out_shape=(
                jax.ShapeDtypeStruct((mr,), I32),
                jax.ShapeDtypeStruct((l_tot, mr, 1, 4, hd), FP8),
                jax.ShapeDtypeStruct((n_aux_out, mr, h), F32),
                jax.ShapeDtypeStruct(logits_out_shape, F32),
            ),
            in_specs=in_specs_pallas,
            out_specs=out_specs_pallas,
            scratch_shapes=scr_specs,
            compiler_params=pltpu.CompilerParams(
                collective_id=0 if tp > 1 else None,
                vmem_limit_bytes=vmem_limit_mib * 1024**2,
                disable_bounds_checks=True,
                shape_invariant_numerics=True,
            ),
            interpret=interpret,
            name="ergo_decode_megakernel",
        )
        tok, kv_new_all, aux_out, lg = call(ctrl_l, pt_l, *w_list, kv_caches)
        scatter_call = pl.pallas_call(
            _scatter_kv_body,
            out_shape=jax.ShapeDtypeStruct(kv_caches.shape, kv_caches.dtype),
            in_specs=scatter_in_specs,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            input_output_aliases={3: 0},
            scratch_shapes=scatter_scr_specs,
            compiler_params=pltpu.CompilerParams(
                collective_id=None,
                vmem_limit_bytes=4 * 1024**2,
                disable_bounds_checks=True,
                shape_invariant_numerics=True,
            ),
            interpret=interpret,
            name="ergo_scatter_kv",
        )
        kv_updated = scatter_call(ctrl_l, pt_l, kv_new_all, kv_caches)
        return tok[None], kv_updated, aux_out[None], lg[None]

    in_shard_specs = (
        P(),
        P(),
        {k: P("tp") for k in _WT_KEYS},
        P("tp"),
    )
    out_shard_specs = (P("tp"), P("tp"), P("tp"), P("tp"))
    step_sharded = jax.shard_map(
        _run_per_rank,
        mesh=mesh,
        in_specs=in_shard_specs,
        out_specs=out_shard_specs,
        check_vma=False,
    )
    return jax.jit(step_sharded, donate_argnums=(3,))

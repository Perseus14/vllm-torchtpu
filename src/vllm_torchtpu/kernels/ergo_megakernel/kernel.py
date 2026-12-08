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

import functools
from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.megakernel.core.dma import pool_alias
from vllm_torchtpu.megakernel.core.ops import (
    BF16,
    F32,
    FP8,
    I32,
    bswitch,
    round_bf16,
    round_up,
)

from .collectives import ErgoAllReduce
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

_EXPERT_WT_KEYS = frozenset({"expert_scale", "e_up", "e_down", "e_up_s", "e_down_s"})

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


def _dequant_mxfp4_chunked_dot(
    x_in_mat: jax.Array,
    w_fp4_tile: jax.Array,
    scale_bf16: jax.Array,
    k_tile: int,
    n_tile: int,
    *,
    n_sub: int = 256,
) -> jax.Array:
    """Dequantize MXFP4 `[k_tile, n_tile]` with pre-decoded BF16 scale and accumulate.

    Loops N in `n_sub=256` (TPU MXU column size) slices so Mosaic fuses
    dequantization into the matmul consumer and avoids VREG spills.
    """
    w_bf16 = w_fp4_tile.astype(BF16)
    w_deq = (w_bf16.reshape(k_tile // 32, 32, n_tile) * scale_bf16).reshape(
        k_tile, n_tile
    )
    if n_tile <= n_sub:
        return jnp.dot(x_in_mat, w_deq, preferred_element_type=F32)
    accs = [
        jnp.dot(x_in_mat, w_deq[:, sn : sn + n_sub], preferred_element_type=F32)
        for sn in range(0, n_tile, n_sub)
    ]
    return jnp.concatenate(accs, axis=1)


def _r5_block_dot(
    x_3d: jax.Array,
    w_fp4_src: Any,
    scale_3d_src: Any,
    mask_2d: jax.Array,
    off: int,
    dot_tile: int,
    sn: int,
    n_sub: int,
) -> jax.Array:
    """Contract one `[rows, dot_tile]` slice against `float8_e4m3fn` and post-scale."""
    w_b = dot_tile // 32
    b0 = off // 32
    left = jnp.where(mask_2d[None, :, :], x_3d[:, None, off : off + dot_tile], BF16(0))
    w_fp8 = w_fp4_src[off : off + dot_tile, sn : sn + n_sub].astype(FP8)
    part = lax.dot_general(
        left,
        w_fp8,
        (((2,), (0,)), ((), ())),
        preferred_element_type=F32,
    )
    sc_sub = scale_3d_src[b0 : b0 + w_b, 0, sn : sn + n_sub]
    return jnp.sum(part * sc_sub[None, :, :], axis=1)


def _r5_mxfp4_chunked_dot(
    x_in_mat: jax.Array,
    w_fp4_src: Any,
    scale_3d_src: Any,
    k_tile: int,
    n_tile: int,
    *,
    swapped: bool = False,
) -> jax.Array:
    """R5 MXFP4 dot: exact FP4->FP8 weight cast + post-MXU block-32 F32 scaling.

    Slices `w_fp4_src` and `scale_3d_src` per sub-tile inside the loop so Mosaic
    never materializes the full tile in VREGs. When `swapped=True`, contracts
    with `(w_b, rows, dot_tile)` so wide rows (`8`) sit on the sublane axis
    without VREG spills.
    """
    rows = x_in_mat.shape[0]

    def _pick_div(target: int, val: int, fallbacks: tuple[int, ...]) -> int:
        if val % target == 0:
            return target
        for cand in fallbacks:
            if val % cand == 0:
                return cand
        return val

    if swapped:
        dot_tile = _pick_div(256, k_tile, (128, 64, 32))
        n_sub = _pick_div(256, n_tile, (128,))
        n_grp = _pick_div(512, n_tile, (n_sub,))
        w_b = dot_tile // 32
        mask = jnp.arange(w_b, dtype=I32)[:, None] == (
            jnp.arange(dot_tile, dtype=I32)[None, :] // 32
        )
        out_chunks: list[jax.Array] = []
        for n0 in range(0, n_tile, n_grp):
            sn_list = list(range(n0, min(n0 + n_grp, n_tile), n_sub))
            accs_s = [jnp.zeros((rows, n_sub), F32) for _ in sn_list]
            for off in range(0, k_tile, dot_tile):
                b0 = off // 32
                x_sl = x_in_mat[:, off : off + dot_tile]
                left = jnp.where(mask[:, None, :], x_sl[None, :, :], BF16(0))
                for idx, sn in enumerate(sn_list):
                    w_fp8 = w_fp4_src[off : off + dot_tile, sn : sn + n_sub].astype(FP8)
                    part = lax.dot_general(
                        left,
                        w_fp8,
                        (((2,), (0,)), ((), ())),
                        preferred_element_type=F32,
                    )
                    sc_sub = scale_3d_src[b0 : b0 + w_b, 0, sn : sn + n_sub]
                    acc_s = accs_s[idx]
                    for b in range(w_b):
                        acc_s = acc_s + part[b] * sc_sub[b : b + 1, :]
                    accs_s[idx] = acc_s
            out_chunks.extend(accs_s)
        return (
            out_chunks[0]
            if len(out_chunks) == 1
            else jnp.concatenate(out_chunks, axis=1)
        )

    if rows == 1:
        dot_tile = _pick_div(256, k_tile, (128, 64, 32))
        n_sub = _pick_div(512, n_tile, (256, 128))
        w_b = dot_tile // 32
        mask = jnp.arange(w_b, dtype=I32)[:, None] == (
            jnp.arange(dot_tile, dtype=I32)[None, :] // 32
        )
        accs: list[jax.Array] = []
        for sn in range(0, n_tile, n_sub):
            acc_sn = jnp.zeros((1, n_sub), F32)
            for off in range(0, k_tile, dot_tile):
                b0 = off // 32
                left = jnp.where(mask, x_in_mat[:, off : off + dot_tile], BF16(0))
                w_fp8 = w_fp4_src[off : off + dot_tile, sn : sn + n_sub].astype(FP8)
                part = lax.dot_general(
                    left,
                    w_fp8,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=F32,
                )
                sc_sub = scale_3d_src[b0 : b0 + w_b, 0, sn : sn + n_sub]
                acc_sn = acc_sn + jnp.sum(part * sc_sub, axis=0, keepdims=True)
            accs.append(acc_sn)
        return accs[0] if len(accs) == 1 else jnp.concatenate(accs, axis=1)

    target_dt = 512 if rows <= 4 else 256
    dot_tile = _pick_div(target_dt, k_tile, (256, 128, 64, 32))
    n_sub = _pick_div(512 if rows == 2 else 256, n_tile, (256, 128))
    w_b = dot_tile // 32
    mask = jnp.arange(w_b, dtype=I32)[:, None] == (
        jnp.arange(dot_tile, dtype=I32)[None, :] // 32
    )
    if rows == 2:
        n_starts = list(range(0, n_tile, n_sub))
        accs = [jnp.zeros((2, n_sub), F32) for _ in n_starts]
        for off in range(0, k_tile, dot_tile):
            for idx, sn in enumerate(n_starts):
                accs[idx] = accs[idx] + _r5_block_dot(
                    x_in_mat,
                    w_fp4_src,
                    scale_3d_src,
                    mask,
                    off,
                    dot_tile,
                    sn,
                    n_sub,
                )
        return accs[0] if len(accs) == 1 else jnp.concatenate(accs, axis=1)

    accs = []
    for sn in range(0, n_tile, n_sub):
        acc_sn = jnp.zeros((rows, n_sub), F32)
        for off in range(0, k_tile, dot_tile):
            acc_sn = acc_sn + _r5_block_dot(
                x_in_mat,
                w_fp4_src,
                scale_3d_src,
                mask,
                off,
                dot_tile,
                sn,
                n_sub,
            )
        accs.append(acc_sn)
    return accs[0] if len(accs) == 1 else jnp.concatenate(accs, axis=1)


def _kv_dma(
    ref: Any,
    idx: Any,
    vmem_ref: Any,
    sem: Any,
    *,
    read: bool,
    wait: bool,
    sync: bool = False,
) -> None:
    op = (
        pltpu.make_async_copy(ref.at[idx], vmem_ref, sem)
        if read
        else pltpu.make_async_copy(vmem_ref, ref.at[idx], sem)
    )
    if sync:
        op.start()
        op.wait()
    elif wait:
        op.wait()
    else:
        op.start()


def _kv_wr_sub_dma(
    dst_ref: Any,
    pt_w: Any,
    off: Any,
    sz: Any,
    src_vmem: Any,
    sem: Any,
    *,
    interpret_wait: bool,
) -> None:
    dst = (
        dst_ref.at[pt_w, pl.ds(off, sz)]
        if interpret_wait
        else dst_ref.at[pl.ds(off, sz)]
    )
    op = pltpu.make_async_copy(src_vmem, dst, sem)
    op.start()
    if interpret_wait:
        op.wait()


def _min_swa_page_table_width(
    local_attention_window: int, T: int, page_size: int
) -> int:
    """Minimum modulo page-table width covering SWA history read + T-token write."""
    span = max(0, local_attention_window - 1 + max(0, T - 1))
    return 1 + (span + page_size - 1) // page_size


def swa_page_table_width(local_attention_window: int, T: int, page_size: int) -> int:
    """Recommended power-of-2 modulo page-table width for narrow SWA tables."""
    min_pages = _min_swa_page_table_width(local_attention_window, T, page_size)
    width = 1
    while width < min_pages:
        width <<= 1
    return width


def _pick_kv_sub_tokens(tot_tokens: int, page_size: int, q_nh_t: int) -> int:
    """Pick VMEM attention sub-tile width dividing `tot_tokens` without VREG spills."""
    if tot_tokens <= page_size and page_size <= 256:
        return tot_tokens
    target = 256 if q_nh_t >= 24 else 512
    for cand in (target, 256, 128, page_size):
        if cand <= target and tot_tokens % cand == 0:
            return cand
    return tot_tokens


def make_ergo_decode_step(
    mesh: jax.sharding.Mesh,
    cfg: ErgoMegakernelConfig,
    *,
    T: int = 4,
    max_reqs: int = 4,
    page_size: int = 128,
    kv_burst_pages: int | None = None,
    hier: int | None = None,
    rsag: bool = False,
    comm_mode: str = "auto",
    interpret: Any = False,
    return_logits: bool = False,
    return_expert_hits: bool = False,
    return_hidden: bool = False,
    per_layer_kv: bool = False,
    layer_kv_pool: tuple[int, ...] | None = None,
    two_page_tables: bool = False,
    layer_pt_group: tuple[int, ...] | None = None,
    k_tile: int = 1024,
    n_tile: int = 1024,
    expert_k_tile: int | None = None,
    expert_n_tile: int | None = None,
    expert_buffer_count: int | None = None,
    skip_comm: bool = False,
    uniform_routing: bool = False,
    expert_body: str = "r5",
    layout: str = "tp",
    vmem_limit_mib: int = 62,
) -> Callable[..., tuple[Any, ...]]:
    """Build an SPMD `jit(shard_map(...))` decode/verify step for Ergo.

    ``layout='tp'`` runs 1D TP=EP (`('tp',)`). ``layout='dp4'`` runs Layout D
    (``TP_a x DP + EP`` on a 2D ``('dp', 'tp')`` mesh with per-DP ``ctrl``,
    ``page_table``, and ``kv_caches``, in-host ``ErgoAllReduce``, and cross-host
    Z-axis MoE row gather / reduce-scatter). When ``layer_pt_group`` maps each
    layer to a dense group id ``0..G-1``, ``page_table`` has rank-local shape
    ``(G * max_reqs, max_pages)`` with group ``g`` at rows
    ``[g * max_reqs : (g + 1) * max_reqs]``; when combined with
    ``two_page_tables=True``, SWA and global groups split into disjoint
    ``pt_swa`` (modulo-indexed, narrow width) and ``pt_gl`` (full width).
    ``kv_burst_pages`` sets the double-buffered NoPE KV burst size in pages
    (defaulting to ``max(1, 1024 // page_size)`` when ``page_size >= 64``).
    """
    if interpret is True:
        interpret = pltpu.InterpretParams(detect_races=False)
    if layout not in ("tp", "dp4"):
        raise ValueError(f"layout={layout!r} must be 'tp' or 'dp4'")
    is_dp_layout = layout == "dp4"
    if is_dp_layout:
        if mesh.axis_names != ("dp", "tp"):
            raise ValueError(
                f"layout='dp4' requires 2D ('dp', 'tp') mesh, got {mesh.axis_names}"
            )
        dp_size = int(mesh.shape["dp"])
        tp = int(mesh.shape["tp"])
        ep = mesh.size
    else:
        if mesh.axis_names != ("tp",):
            raise ValueError(
                f"layout='tp' requires 1D ('tp',) mesh, got {mesh.axis_names}"
            )
        dp_size = 1
        tp = mesh.size
        ep = mesh.size
    cfg.validate(tp, page_size, ep_size=ep)
    if T <= 0 or max_reqs <= 0:
        raise ValueError(f"T={T} and max_reqs={max_reqs} must be positive")
    if page_size < T:
        raise ValueError(f"page_size={page_size} must be >= T={T}")
    if expert_body not in ("r1", "r5"):
        raise ValueError(f"expert_body={expert_body!r} must be 'r1' or 'r5'")
    if is_dp_layout and cfg.num_experts_per_tok > 64:
        raise ValueError("layout='dp4' requires num_experts_per_tok <= 64")

    r_tok = max_reqs * T
    mr = round_up(r_tok, 8)
    r_tok_e = dp_size * r_tok
    mr_e = dp_size * mr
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
    er = cfg.num_experts // ep
    e_tot = cfg.num_experts
    topk = cfg.num_experts_per_tok
    v_r = cfg.vocab_size // tp
    is_mxfp4 = cfg.quantization == "mxfp4"

    use_half_zg = (
        is_dp_layout and dp_size > 1 and tp >= 2 and tp % 2 == 0 and h % 256 == 0
    )
    h2 = (h // 2) if use_half_zg else h
    use_split_sh_rs = (
        is_dp_layout
        and l_moe > 0
        and not skip_comm
        and tp > 1
        and not ErgoAllReduce.is_flat_mode(
            tp=tp, h=h, hier=hier, rsag=rsag, comm_mode=comm_mode
        )
    )
    slot0_rs_rows = (
        (dp_size * mr)
        if use_split_sh_rs
        else (
            ((dp_size + 1) * mr)
            if (is_dp_layout and not skip_comm and tp > 1)
            else None
        )
    )

    ar_chunk_rows = ErgoAllReduce.default_chunk_rows(
        tp=tp,
        h=h,
        r_tok=r_tok,
        comm_mode=comm_mode,
        hier=hier,
        rsag=rsag,
        skip_comm=skip_comm,
    )
    ar_engine = ErgoAllReduce(
        tp=tp,
        hier=hier,
        rsag=rsag,
        comm_mode=comm_mode,
        skip_comm=skip_comm,
        slot0_rows=2 * r_tok,
        slot1_rows=r_tok,
        h=h,
        chunk_rows=ar_chunk_rows,
        slot0_rs_rows=slot0_rs_rows,
        slot1_allow_fold=not use_split_sh_rs,
    )
    s0_spec = ar_engine.slot_specs[0]
    assert (not use_split_sh_rs) or (s0_spec.mode != "flat")
    zw = h if (skip_comm or s0_spec.mode == "flat") else s0_spec.zw

    # Tile dimensions dividing their respective matrices.
    # At TP_a=8 (layout='dp4'), cap non-routed wqkv/wo/sh_* tiles at 1024 for VMEM.
    nr_cap = 1024 if (is_dp_layout and h >= 4096) else h
    shu_cap = 512 if (is_dp_layout and mr > 32 and h >= 4096) else nr_cap
    ck_qkv = min(h, k_tile, nr_cap)
    cn_wo = min(h, n_tile, nr_cap)
    ck_du = min(h, k_tile)
    cn_du = min(i_dense_r, n_tile)
    ck_dd = min(i_dense_r, k_tile)
    cn_dd = min(h, n_tile)
    ck_shu = min(h, k_tile, shu_cap)
    cn_shu = is_r
    ck_shd = is_r
    cn_shd = min(h, n_tile, nr_cap)
    ck_rtr = min(h, k_tile)
    ck_lm = min(h, k_tile)
    cn_lm = min(v_r, n_tile)
    if (
        is_mxfp4
        and expert_k_tile is None
        and expert_n_tile is None
        and h >= 4096
        and i_moe >= 4096
    ):
        # Match gmm_v2 single-K contraction (k_chunks=1); at Layout D R_h>=32,
        # e_down (ek=i_moe=h/2) doubles en_d 512->1024 at zero extra VMEM vs e_up.
        ek_u = h
        ek_d = i_moe
        if is_dp_layout and mr >= 32:
            en_u = 512 if i_moe % 512 == 0 else min(i_moe, n_tile)
            en_d = 1024 if h % 1024 == 0 else min(h, n_tile)
        else:
            en_u = 1024 if i_moe % 1024 == 0 else min(i_moe, n_tile)
            en_d = 2048 if h % 2048 == 0 else min(h, n_tile)
    else:
        eff_ek_u = (
            h
            if (is_mxfp4 and expert_k_tile is None and h >= 4096)
            else (k_tile if expert_k_tile is None else expert_k_tile)
        )
        eff_ek_d = (
            i_moe
            if (is_mxfp4 and expert_k_tile is None and i_moe >= 4096)
            else (k_tile if expert_k_tile is None else expert_k_tile)
        )
        eff_en = n_tile if expert_n_tile is None else expert_n_tile
        ek_u = min(h, eff_ek_u)
        en_u = min(i_moe, eff_en)
        ek_d = min(i_moe, eff_ek_d)
        en_d = min(h, eff_en)

    t_up_tiles = (h // ek_u) * (i_moe // en_u)
    t_dn_tiles = (i_moe // ek_d) * (h // en_d)
    eff_buf_cnt = (
        (2 if (mr_e >= 32 and is_mxfp4 and h >= 4096) else 3)
        if expert_buffer_count is None
        else expert_buffer_count
    )
    if eff_buf_cnt < 1:
        raise ValueError(f"expert_buffer_count={eff_buf_cnt} must be >= 1")
    nbe = min(eff_buf_cnt, max(t_up_tiles, t_dn_tiles))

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

    use_pool_alias = (
        is_mxfp4
        and not interpret
        and ck_du % 16 == 0
        and cn_du % 128 == 0
        and ck_dd % 16 == 0
        and cn_dd % 128 == 0
        and ck_lm % 16 == 0
        and cn_lm % 128 == 0
        and (ek_u // 2) % 32 == 0
        and en_u % 128 == 0
        and (ek_d // 2) % 32 == 0
        and en_d % 128 == 0
    )
    use_nr_pool = (
        use_pool_alias
        and (nh * hd) % 16 == 0
        and cn_wo % 128 == 0
        and ck_shu % 16 == 0
        and cn_shu % 128 == 0
        and ck_shd % 16 == 0
        and cn_shd % 128 == 0
    )

    kv_pad_len = round_up(T, 8)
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
    l_moe_pad = round_up(max(1, l_moe), 8)
    row_chunk = 16 if mr % 16 == 0 else 8
    chunks_per_dp = mr // row_chunk
    c_tile = 16 if mr_e % 16 == 0 else 8
    hidden_out_shape = (mr, h) if return_hidden else (8, 128)
    if kv_burst_pages is None:
        gl_burst_pages = max(1, 1024 // page_size) if page_size >= 64 else 1
    else:
        if kv_burst_pages < 1:
            raise ValueError(f"kv_burst_pages={kv_burst_pages} must be >= 1")
        gl_burst_pages = int(kv_burst_pages)
    gl_burst_tokens = gl_burst_pages * page_size
    pg_sub_tok = _pick_kv_sub_tokens(page_size, page_size, q_nh_t)
    burst_sub_tok = _pick_kv_sub_tokens(gl_burst_tokens, page_size, q_nh_t)

    if per_layer_kv:
        layer_pool = (
            tuple(range(l_tot)) if layer_kv_pool is None else tuple(layer_kv_pool)
        )
        if len(layer_pool) != l_tot or any(p < 0 for p in layer_pool):
            raise ValueError(
                f"layer_kv_pool must map all {l_tot} layers to non-negative pool ids"
            )
        n_kv = max(layer_pool) + 1 if layer_pool else 0
        if sorted(set(layer_pool)) != list(range(n_kv)):
            raise ValueError(f"layer_kv_pool ids must cover 0..{n_kv - 1} densely")
        swa_pools = tuple(
            sorted({layer_pool[i] for i in range(l_tot) if cfg.is_local_layer(i)})
        )
        gl_pools = tuple(
            sorted({layer_pool[i] for i in range(l_tot) if not cfg.is_local_layer(i)})
        )
        swa_pool_pos = {p: idx for idx, p in enumerate(swa_pools)}
        gl_pool_pos = {p: idx for idx, p in enumerate(gl_pools)}
        layer_kv_slots = tuple(
            swa_pool_pos[layer_pool[i]]
            if cfg.is_local_layer(i)
            else gl_pool_pos[layer_pool[i]]
            for i in range(l_tot)
        )
    else:
        layer_pool = (0,) * l_tot
        n_kv = 1
        swa_pools = (0,)
        gl_pools = (0,)
        layer_kv_slots = ()

    use_pt_groups = layer_pt_group is not None
    if layer_pt_group is not None:
        pt_group = tuple(layer_pt_group)
        if len(pt_group) != l_tot or any(g < 0 for g in pt_group):
            raise ValueError(
                f"layer_pt_group must map all {l_tot} layers to non-negative group ids"
            )
        n_pt_groups = max(pt_group) + 1 if pt_group else 0
        if sorted(set(pt_group)) != list(range(n_pt_groups)):
            raise ValueError(
                f"layer_pt_group ids must cover 0..{n_pt_groups - 1} densely"
            )
        if two_page_tables:
            swa_gids = sorted(
                {pt_group[i] for i in range(l_tot) if cfg.is_local_layer(i)}
            )
            gl_gids = sorted(
                {pt_group[i] for i in range(l_tot) if not cfg.is_local_layer(i)}
            )
            if not swa_gids or not gl_gids:
                raise ValueError(
                    "two_page_tables=True with layer_pt_group requires both SWA "
                    "and global layers"
                )
            overlap_gids = set(swa_gids) & set(gl_gids)
            if overlap_gids:
                raise ValueError(
                    f"two_page_tables=True with layer_pt_group requires disjoint SWA "
                    f"and global group ids, got overlap {sorted(overlap_gids)}"
                )
            swa_gid_map = {g: idx for idx, g in enumerate(swa_gids)}
            gl_gid_map = {g: idx for idx, g in enumerate(gl_gids)}
            n_swa_pt_groups = len(swa_gids)
            n_gl_pt_groups = len(gl_gids)
            pt_row_offsets = tuple(
                (
                    swa_gid_map[pt_group[i]]
                    if cfg.is_local_layer(i)
                    else gl_gid_map[pt_group[i]]
                )
                * max_reqs
                for i in range(l_tot)
            )
        else:
            n_swa_pt_groups = n_pt_groups
            n_gl_pt_groups = n_pt_groups
            pt_row_offsets = tuple(g * max_reqs for g in pt_group)
    else:
        pt_group = ()
        n_pt_groups = 1
        n_swa_pt_groups = 1
        n_gl_pt_groups = 1
        pt_row_offsets = ()
    n_pt = 2 if two_page_tables else 1
    pt_extra = (1 if use_pt_groups else 0) + (1 if per_layer_kv else 0)

    scr_desc: list[tuple[str, Any]] = [
        ("stream", pltpu.VMEM((mr, h), F32)),
        ("x_work", pltpu.VMEM((mr, h), BF16)),
        ("sh_part", pltpu.VMEM((mr, h), BF16)),
        ("smalls", pltpu.VMEM((2, _NUM_SMALL_ROWS, h), F32)),
        ("qkn", pltpu.VMEM((2, 2, hd), F32)),
        ("rot_swap", pltpu.VMEM((hd, hd), BF16)),
        ("qkv_w", pltpu.VMEM((2, ck_qkv, qkv_w), BF16)),
        ("kv_ring", pltpu.VMEM((2, gl_burst_tokens, 1, 4, hd), FP8)),
        ("kv_new_buf", pltpu.VMEM((2, mr, 1, 4, hd), FP8)),
        ("att_out", pltpu.VMEM((mr, nh * hd), BF16)),
        ("rtr_w", pltpu.VMEM((2, ck_rtr, e_tot), F32)),
        ("rbias", pltpu.VMEM((2, e_tot), F32)),
        ("exp_s", pltpu.VMEM((2, h), F32)),
        ("mid_sh", pltpu.VMEM((mr, is_r), BF16)),
        ("mid_moe", pltpu.VMEM((c_tile, i_moe), BF16)),
        ("routed_acc", pltpu.VMEM((mr_e, h), F32)),
        ("exp_y", pltpu.VMEM((c_tile, h), F32)),
        ("fnorm_b", pltpu.VMEM((h,), F32)),
        ("pairbuf", pltpu.VMEM((mr, 128), F32)),
        ("pairs", pltpu.VMEM((tp, mr, 128), F32)),
        ("fn_sem", pltpu.SemaphoreType.DMA((5,))),
        ("qkv_sem", pltpu.SemaphoreType.DMA((2,))),
        ("wo_sem", pltpu.SemaphoreType.DMA((2,))),
        ("shu_sem", pltpu.SemaphoreType.DMA((2,))),
        ("shd_sem", pltpu.SemaphoreType.DMA((2,))),
        ("rtr_sem", pltpu.SemaphoreType.DMA((2,))),
        ("du_sem", pltpu.SemaphoreType.DMA((2,))),
        ("lm_sem", pltpu.SemaphoreType.DMA((2,))),
        ("kv_sem", pltpu.SemaphoreType.DMA((2,))),
        ("kv_wr_sem", pltpu.SemaphoreType.DMA((2,))),
        ("aux_sem", pltpu.SemaphoreType.DMA((1,))),
        ("ew_sem", pltpu.SemaphoreType.DMA((nbe,))),
        ("es_sem", pltpu.SemaphoreType.DMA((nbe,))),
        ("exps_sem", pltpu.SemaphoreType.DMA((2,))),
        ("lm_ssem", pltpu.SemaphoreType.DMA((max(1, tp - 1),))),
        ("lm_rsem", pltpu.SemaphoreType.DMA((max(1, tp - 1),))),
    ]
    if is_dp_layout:
        scr_desc.extend(
            [
                ("z_tk_send", pltpu.VMEM((mr, 128), F32)),
                ("z_g_tk_recv", pltpu.VMEM((dp_size, mr, 128), F32)),
                ("z_rs_send", pltpu.VMEM((dp_size, mr, zw), BF16)),
                ("z_rs_recv", pltpu.VMEM((dp_size, mr, zw), BF16)),
                ("zg_ssem", pltpu.SemaphoreType.DMA((max(1, dp_size - 1), 2))),
                ("zg_rsem", pltpu.SemaphoreType.DMA((max(1, dp_size - 1), 2))),
                ("zrs_ssem", pltpu.SemaphoreType.DMA((max(1, dp_size - 1),))),
                ("zrs_rsem", pltpu.SemaphoreType.DMA((max(1, dp_size - 1),))),
            ]
        )
        if use_half_zg:
            scr_desc.extend(
                [
                    ("z_x_send", pltpu.VMEM((mr, h2), BF16)),
                    ("z_g_x_recv", pltpu.VMEM((2, dp_size, mr, h2), BF16)),
                    ("zg_d2d_ssem", pltpu.SemaphoreType.DMA((1,))),
                    ("zg_d2d_rsem", pltpu.SemaphoreType.DMA((1,))),
                ]
            )
        else:
            scr_desc.append(("z_g_x_recv", pltpu.VMEM((dp_size, mr, h), BF16)))
    if return_logits:
        scr_desc.append(("lg_chunk", pltpu.VMEM((mr, cn_lm), F32)))
    mr_16 = round_up(mr, 16)
    if use_nr_pool:
        wo_bytes = pool_alias.storage_size((2, nh * hd, cn_wo), BF16)
        shu_bytes = pool_alias.storage_size((2, ck_shu, cn_shu), BF16)
        shd_bytes = pool_alias.storage_size((2, ck_shd, cn_shd), BF16)
        mid_dense_bytes = pool_alias.storage_size((mr_16, i_dense_r), BF16)
        nr_pool_bytes = max(wo_bytes, shu_bytes + shd_bytes, mid_dense_bytes)
        scr_desc.append(("nr_w_pool", pltpu.VMEM((nr_pool_bytes // 4096, 8, 128), F32)))
    else:
        wo_bytes = shu_bytes = shd_bytes = mid_dense_bytes = 0
        scr_desc.extend(
            [
                ("wo_w", pltpu.VMEM((2, nh * hd, cn_wo), BF16)),
                ("shu_w", pltpu.VMEM((2, ck_shu, cn_shu), BF16)),
                ("shd_w", pltpu.VMEM((2, ck_shd, cn_shd), BF16)),
                ("mid_dense", pltpu.VMEM((mr, i_dense_r), BF16)),
            ]
        )
    if use_pool_alias:
        emb_bytes = pool_alias.storage_size((8, h), F32)
        du_bytes = pool_alias.storage_size((2, ck_du, cn_du), BF16)
        dd_bytes = pool_alias.storage_size((2, ck_dd, cn_dd), BF16)
        lm_bytes = pool_alias.storage_size((2, ck_lm, cn_lm), BF16)
        wu_bytes = pool_alias.storage_size((ek_u // 2, en_u), U8)
        wd_bytes = pool_alias.storage_size((ek_d // 2, en_d), U8)
        su_bytes = pool_alias.storage_size((ek_u // 32, 8, en_u), F32)
        sd_bytes = pool_alias.storage_size((ek_d // 32, 8, en_d), F32)
        slot_w_bytes = max(wu_bytes, wd_bytes)
        slot_s_bytes = max(su_bytes, sd_bytes)
        slot_s_chunks = slot_s_bytes // 4096
        s_pool_bytes = max(emb_bytes, du_bytes, dd_bytes, lm_bytes, nbe * slot_s_bytes)
        scr_desc.extend(
            [
                ("moe_w_pool", pltpu.VMEM((nbe, slot_w_bytes // 4096, 32, 128), U8)),
                ("fn_s_pool", pltpu.VMEM((s_pool_bytes // 4096, 8, 128), F32)),
            ]
        )
    else:
        emb_bytes = du_bytes = dd_bytes = lm_bytes = 0
        wu_bytes = wd_bytes = su_bytes = sd_bytes = slot_s_chunks = 0
        scr_desc.extend(
            [
                ("emb_row", pltpu.VMEM((8, h), F32)),
                ("du_w", pltpu.VMEM((2, ck_du, cn_du), BF16)),
                ("dd_w", pltpu.VMEM((2, ck_dd, cn_dd), BF16)),
                ("lm_w", pltpu.VMEM((2, ck_lm, cn_lm), BF16)),
            ]
        )
        if is_mxfp4:
            scr_desc.extend(
                [
                    ("eu_w", pltpu.VMEM((nbe, ek_u, en_u), jnp.float4_e2m1fn)),
                    ("eu_s", pltpu.VMEM((nbe, ek_u // 32, 1, en_u), F32)),
                    ("ed_w", pltpu.VMEM((nbe, ek_d, en_d), jnp.float4_e2m1fn)),
                    ("ed_s", pltpu.VMEM((nbe, ek_d // 32, 1, en_d), F32)),
                ]
            )
        else:
            scr_desc.extend(
                [
                    ("eu_bf", pltpu.VMEM((nbe, ek_u, en_u), BF16)),
                    ("ed_bf", pltpu.VMEM((nbe, ek_d, en_d), BF16)),
                ]
            )
    scr_desc.extend(ar_engine.scratch_specs())
    scr_names = [name for name, _ in scr_desc]
    scr_specs = [spec for _, spec in scr_desc]

    def _pad_live_rows(x_live: jax.Array) -> jax.Array:
        if mr == r_tok:
            return x_live
        return jnp.concatenate(
            [x_live, jnp.zeros((mr - r_tok, h), x_live.dtype)], axis=0
        )

    def kernel_body(*all_args: Any) -> None:
        ctrl_ref = all_args[0]
        pt_ref = all_args[1]
        pt_gl_ref = all_args[2] if two_page_tables else all_args[1]
        meta_idx = 1 + n_pt
        pt_off_ref = all_args[meta_idx] if use_pt_groups else None
        kv_slot_ref = (
            all_args[meta_idx + (1 if use_pt_groups else 0)] if per_layer_kv else None
        )
        n_w = len(_WT_KEYS)
        wt_base = 1 + n_pt + pt_extra
        w = dict(zip(_WT_KEYS, all_args[wt_base : wt_base + n_w]))
        kv_in_refs = all_args[wt_base + n_w : wt_base + n_w + n_kv]
        n_out = 6 if return_expert_hits else 5
        out_refs = all_args[wt_base + n_w + n_kv : wt_base + n_w + n_kv + n_out]
        (
            next_tok_out,
            kv_new_out,
            aux_out_ref,
            logits_out_ref,
            hidden_out_ref,
        ) = out_refs[:5]
        hits_out_ref = out_refs[5] if return_expert_hits else None
        scr = dict(zip(scr_names, all_args[wt_base + n_w + n_kv + n_out :]))
        if hits_out_ref is not None:
            hits_out_ref[...] = jnp.zeros((l_moe_pad, 128), I32)

        if is_dp_layout:
            dp_idx: Any = lax.axis_index("dp") if dp_size > 1 else jnp.int32(0)
            me = lax.axis_index("tp") if tp > 1 else jnp.int32(0)
            ep_me = dp_idx * tp + me
        else:
            dp_idx = None
            me = lax.axis_index("tp") if tp > 1 else jnp.int32(0)
            ep_me = me

        def _dev_id(peer_tp: Any) -> tuple[Any, ...]:
            if dp_idx is None:
                return (peer_tp,)
            return (dp_idx, peer_tp)

        ar = ar_engine.bind(scr, me, dp_idx=dp_idx)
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
        emb_row_ref = (
            pool_alias.view(scr["fn_s_pool"].at[: emb_bytes // 4096], (8, h), F32)
            if use_pool_alias
            else scr["emb_row"]
        )
        lo_v = me * v_r
        n_emb_blks = (r_tok + 7) // 8

        def _emb_blk_body(bi: Any, _: Any) -> None:
            r_base = pl.multiple_of(bi * 8, 8)
            blk_rows: list[jax.Array] = []
            for j in range(8):
                row_i = r_base + j
                tok_i = ctrl_ref[0, row_i]
                pos_i = ctrl_ref[1, row_i]
                in_sh = (
                    (row_i < r_tok)
                    & (pos_i >= 0)
                    & (tok_i >= lo_v)
                    & (tok_i < lo_v + v_r)
                )
                loc_i = jnp.clip(tok_i - lo_v, 0, v_r - 1)
                blk_start = pl.multiple_of((loc_i // 8) * 8, 8)
                cp_e = pltpu.make_async_copy(
                    w["emb"].at[pl.ds(blk_start, 8)],
                    emb_row_ref,
                    scr["fn_sem"].at[0],
                )
                cp_e.start()
                cp_e.wait()
                sel = lax.broadcasted_iota(I32, (8, 1), 0) == (loc_i % 8)
                row_val = jnp.sum(jnp.where(sel, emb_row_ref[...], 0.0), axis=0)
                blk_rows.append(jnp.where(in_sh, row_val, 0.0))
            scr["stream"].at[pl.ds(r_base, 8)][...] = jnp.stack(blk_rows, axis=0)
            return None

        lax.fori_loop(0, n_emb_blks, _emb_blk_body, None)

        # Prefetch layer-0 metadata & barrier before any remote DMA.
        pltpu.make_async_copy(
            w["smalls"].at[0], scr["smalls"].at[0], scr["fn_sem"].at[1]
        ).start()
        pltpu.make_async_copy(
            w["qk_norms"].at[0], scr["qkn"].at[0], scr["fn_sem"].at[2]
        ).start()
        if ep > 1 and not skip_comm:
            barrier = pltpu.get_barrier_semaphore()
            if is_dp_layout:
                assert dp_idx is not None
                for d_off in range(dp_size):
                    for t_off in range(tp):
                        if d_off == 0 and t_off == 0:
                            continue
                        pl.semaphore_signal(
                            barrier,
                            1,
                            device_id=(dp_idx ^ d_off, me ^ t_off),
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                pl.semaphore_wait(barrier, dp_size * tp - 1)
            else:
                for off in range(1, tp):
                    pl.semaphore_signal(
                        barrier,
                        1,
                        device_id=(me ^ off,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                pl.semaphore_wait(barrier, tp - 1)

        du_w_ref = (
            pool_alias.view(
                scr["fn_s_pool"].at[: du_bytes // 4096], (2, ck_du, cn_du), BF16
            )
            if use_pool_alias
            else scr["du_w"]
        )
        dd_w_ref = (
            pool_alias.view(
                scr["fn_s_pool"].at[: dd_bytes // 4096], (2, ck_dd, cn_dd), BF16
            )
            if use_pool_alias
            else scr["dd_w"]
        )
        lm_w_ref = (
            pool_alias.view(
                scr["fn_s_pool"].at[: lm_bytes // 4096], (2, ck_lm, cn_lm), BF16
            )
            if use_pool_alias
            else scr["lm_w"]
        )
        wo_w_ref = (
            pool_alias.view(
                scr["nr_w_pool"].at[: wo_bytes // 4096], (2, nh * hd, cn_wo), BF16
            )
            if use_nr_pool
            else scr["wo_w"]
        )
        shu_w_ref = (
            pool_alias.view(
                scr["nr_w_pool"].at[: shu_bytes // 4096], (2, ck_shu, cn_shu), BF16
            )
            if use_nr_pool
            else scr["shu_w"]
        )
        shd_w_ref = (
            pool_alias.view(
                scr["nr_w_pool"].at[
                    shu_bytes // 4096 : (shu_bytes + shd_bytes) // 4096
                ],
                (2, ck_shd, cn_shd),
                BF16,
            )
            if use_nr_pool
            else scr["shd_w"]
        )
        mid_dense_rows = mr_16 if use_nr_pool else mr
        mid_dense_ref = (
            pool_alias.view(
                scr["nr_w_pool"].at[: mid_dense_bytes // 4096],
                (mr_16, i_dense_r),
                BF16,
            )
            if use_nr_pool
            else scr["mid_dense"]
        )

        def _prefetch_wqkv(li_next: Any) -> None:
            for p in range(min(2, h // ck_qkv)):
                pltpu.make_async_copy(
                    w["wqkv"].at[li_next, pl.ds(p * ck_qkv, ck_qkv)],
                    scr["qkv_w"].at[p],
                    scr["qkv_sem"].at[p],
                ).start()

        def _prefetch_wo(li_idx: Any) -> None:
            for p in range(min(2, h // cn_wo)):
                pltpu.make_async_copy(
                    w["wo"].at[li_idx, pl.ds(0, nh * hd), pl.ds(p * cn_wo, cn_wo)],
                    wo_w_ref.at[p],
                    scr["wo_sem"].at[p],
                ).start()

        def _prefetch_dense_up(di_idx: Any) -> None:
            k_du_c = h // ck_du
            n_du_tot = (i_dense_r // cn_du) * k_du_c
            for p in range(min(2, n_du_tot)):
                p_nc, p_kc = p // k_du_c, p % k_du_c
                pltpu.make_async_copy(
                    w["dense_up"].at[
                        di_idx, pl.ds(p_kc * ck_du, ck_du), pl.ds(p_nc * cn_du, cn_du)
                    ],
                    du_w_ref.at[p],
                    scr["du_sem"].at[p],
                ).start()

        def _prefetch_moe_entry(mi_idx: Any, slot_idx: int) -> None:
            pltpu.make_async_copy(
                w["router_bias"].at[mi_idx],
                scr["rbias"].at[slot_idx],
                scr["fn_sem"].at[4],
            ).start()
            for p in range(min(2, h // ck_shu)):
                pltpu.make_async_copy(
                    w["sh_up"].at[mi_idx, pl.ds(p * ck_shu, ck_shu)],
                    shu_w_ref.at[p],
                    scr["shu_sem"].at[p],
                ).start()
            n_shd_tot = h // cn_shd
            for p in range(min(2, n_shd_tot)):
                pltpu.make_async_copy(
                    w["sh_down"].at[
                        mi_idx, pl.ds(0, ck_shd), pl.ds(p * cn_shd, cn_shd)
                    ],
                    shd_w_ref.at[p],
                    scr["shd_sem"].at[p],
                ).start()
            for p in range(min(2, h // ck_rtr)):
                pltpu.make_async_copy(
                    w["router_w"].at[mi_idx, pl.ds(p * ck_rtr, ck_rtr)],
                    scr["rtr_w"].at[p],
                    scr["rtr_sem"].at[p],
                ).start()

        def _prefetch_lmw() -> None:
            k_lm_c = h // ck_lm
            n_lm_tot = (v_r // cn_lm) * k_lm_c
            for p in range(min(2, n_lm_tot)):
                p_nc, p_kc = p // k_lm_c, p % k_lm_c
                pltpu.make_async_copy(
                    w["lmw"].at[pl.ds(p_kc * ck_lm, ck_lm), pl.ds(p_nc * cn_lm, cn_lm)],
                    lm_w_ref.at[p],
                    scr["lm_sem"].at[p],
                ).start()

        n_row_chunks = mr // row_chunk

        def _pack_emb_hi_lo(ci: Any, _: Any) -> None:
            r0_c = pl.multiple_of(ci * row_chunk, row_chunk)
            s_blk = scr["stream"].at[pl.ds(r0_c, row_chunk)][...]
            hi_blk = s_blk.astype(BF16)
            lo_blk = (s_blk - hi_blk.astype(F32)).astype(BF16)
            scr["x_work"].at[pl.ds(r0_c, row_chunk)][...] = hi_blk
            scr["sh_part"].at[pl.ds(r0_c, row_chunk)][...] = lo_blk
            return None

        lax.fori_loop(0, n_row_chunks, _pack_emb_hi_lo, None)
        emb_red = ar.allreduce(
            0,
            jnp.concatenate([scr["x_work"][:r_tok], scr["sh_part"][:r_tok]], axis=0),
            jnp.bool_(True),
            on_r0_start=(lambda: _prefetch_wqkv(0)) if l_tot > 0 else _prefetch_lmw,
            out_dtype=BF16,
        )
        scr["x_work"][...] = _pad_live_rows(emb_red[:r_tok])
        scr["sh_part"][...] = _pad_live_rows(emb_red[r_tok : 2 * r_tok])

        def _unpack_emb_sum(ci: Any, _: Any) -> None:
            r0_c = pl.multiple_of(ci * row_chunk, row_chunk)
            hi_blk = scr["x_work"].at[pl.ds(r0_c, row_chunk)][...].astype(F32)
            lo_blk = scr["sh_part"].at[pl.ds(r0_c, row_chunk)][...].astype(F32)
            scr["stream"].at[pl.ds(r0_c, row_chunk)][...] = hi_blk + lo_blk
            return None

        lax.fori_loop(0, n_row_chunks, _unpack_emb_sum, None)

        def _rmsnorm_to_ref(src_ref: Any, w_norm: jax.Array, dst_ref: Any) -> None:
            def _norm_chunk(ci: Any, _: Any) -> None:
                r0_c = pl.multiple_of(ci * row_chunk, row_chunk)
                x_blk = src_ref.at[pl.ds(r0_c, row_chunk)][...]
                dst_ref.at[pl.ds(r0_c, row_chunk)][...] = _rmsnorm_f32(
                    x_blk, w_norm, eps
                ).astype(BF16)
                return None

            lax.fori_loop(0, n_row_chunks, _norm_chunk, None)

        def _apply_post_ar_residual(
            sum_ref: Any,
            norm_w: jax.Array,
            scale_b: jax.Array,
            scale_r: jax.Array,
        ) -> None:
            def _res_chunk(ci: Any, _: Any) -> None:
                r0_c = pl.multiple_of(ci * row_chunk, row_chunk)
                sum_blk = sum_ref.at[pl.ds(r0_c, row_chunk)][...].astype(F32)
                post = _rmsnorm_f32(sum_blk, norm_w, eps)
                cur = scr["stream"].at[pl.ds(r0_c, row_chunk)][...]
                scr["stream"].at[pl.ds(r0_c, row_chunk)][...] = (
                    scale_b * post + scale_r * cur
                )
                return None

            lax.fori_loop(0, n_row_chunks, _res_chunk, None)

        def _apply_moe_post_ar_residual(
            routed_ref: Any,
            sh_ref: Any,
            sh_norm_w: jax.Array,
            norm_w: jax.Array,
            scale_b: jax.Array,
            scale_r: jax.Array,
        ) -> None:
            def _moe_res_chunk(ci: Any, _: Any) -> None:
                r0_c = pl.multiple_of(ci * row_chunk, row_chunk)
                rt_blk = routed_ref.at[pl.ds(r0_c, row_chunk)][...].astype(F32)
                sh_blk = sh_ref.at[pl.ds(r0_c, row_chunk)][...].astype(F32)
                sh_normed = _rmsnorm_f32(sh_blk, sh_norm_w, eps).astype(BF16)
                moe_br = (rt_blk + sh_normed.astype(F32)).astype(BF16).astype(F32)
                post = _rmsnorm_f32(moe_br, norm_w, eps)
                cur = scr["stream"].at[pl.ds(r0_c, row_chunk)][...]
                scr["stream"].at[pl.ds(r0_c, row_chunk)][...] = (
                    scale_b * post + scale_r * cur
                )
                return None

            lax.fori_loop(0, n_row_chunks, _moe_res_chunk, None)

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

        def _slice_x_k(x_src: Any, kc: int, ck: int, *, as_f32: bool = False) -> Any:
            x_sl = (
                x_src[:, kc * ck : (kc + 1) * ck]
                if isinstance(x_src, jax.Array)
                else x_src.at[:, pl.ds(kc * ck, ck)][...]
            )
            return x_sl.astype(F32) if as_f32 else x_sl

        def _tiled_gemm_k(
            x_bf: Any,
            w_hbm: Any,
            l_idx: Any,
            buf: Any,
            k_tot: int,
            n_tot: int,
            ck: int,
            sem_pair: Any,
            preloaded: int = 0,
            *,
            x_f32: bool = False,
        ) -> jax.Array:
            n_chunks = k_tot // ck
            for p in range(preloaded, min(2, n_chunks)):
                pltpu.make_async_copy(
                    w_hbm.at[l_idx, pl.ds(p * ck, ck)],
                    buf.at[p],
                    sem_pair.at[p],
                ).start()
            acc = jnp.zeros((mr, n_tot), F32)
            for kc in range(n_chunks):
                s = kc % 2
                pltpu.make_async_copy(
                    w_hbm.at[l_idx, pl.ds(kc * ck, ck)],
                    buf.at[s],
                    sem_pair.at[s],
                ).wait()
                acc = acc + jnp.dot(
                    _slice_x_k(x_bf, kc, ck, as_f32=x_f32),
                    buf[s],
                    preferred_element_type=F32,
                )
                nxt = kc + 2
                if nxt < n_chunks:
                    pltpu.make_async_copy(
                        w_hbm.at[l_idx, pl.ds(nxt * ck, ck)],
                        buf.at[s],
                        sem_pair.at[s],
                    ).start()
            return acc

        def _tiled_gemm_kn(
            x_bf: Any,
            w_hbm: Any,
            l_idx: Any,
            buf: Any,
            k_tot: int,
            n_tot: int,
            ck: int,
            cn: int,
            sem_pair: Any,
            preloaded: int = 0,
            *,
            out_ref: Any | None = None,
            out_dtype: Any = F32,
        ) -> jax.Array | None:
            k_chunks = k_tot // ck
            n_chunks = n_tot // cn
            total_tiles = n_chunks * k_chunks
            for p in range(preloaded, min(2, total_tiles)):
                p_nc, p_kc = p // k_chunks, p % k_chunks
                pltpu.make_async_copy(
                    w_hbm.at[l_idx, pl.ds(p_kc * ck, ck), pl.ds(p_nc * cn, cn)],
                    buf.at[p],
                    sem_pair.at[p],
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
                        sem_pair.at[s],
                    ).wait()
                    acc_n = acc_n + jnp.dot(
                        _slice_x_k(x_bf, kc, ck),
                        buf[s],
                        preferred_element_type=F32,
                    )
                    nxt = step_idx + 2
                    if nxt < total_tiles:
                        n_nc = nxt // k_chunks
                        n_kc = nxt % k_chunks
                        pltpu.make_async_copy(
                            w_hbm.at[l_idx, pl.ds(n_kc * ck, ck), pl.ds(n_nc * cn, cn)],
                            buf.at[s],
                            sem_pair.at[s],
                        ).start()
                    step_idx += 1
                res_n = acc_n.astype(BF16) if out_dtype == BF16 else acc_n
                if out_ref is not None:
                    out_ref[:, nc * cn : (nc + 1) * cn] = res_n
                else:
                    outs.append(res_n)
            if out_ref is not None:
                return None
            return outs[0] if len(outs) == 1 else jnp.concatenate(outs, axis=1)

        def _tiled_gemm_kn_single_sem(
            x_bf: Any,
            w_hbm: Any,
            l_idx: Any,
            buf: Any,
            k_tot: int,
            n_tot: int,
            ck: int,
            cn: int,
            sem: Any,
            *,
            out_ref: Any | None = None,
            out_dtype: Any = F32,
        ) -> jax.Array | None:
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
                        _slice_x_k(x_bf, kc, ck),
                        buf[s],
                        preferred_element_type=F32,
                    )
                    step_idx += 1
                res_n = acc_n.astype(BF16) if out_dtype == BF16 else acc_n
                if out_ref is not None:
                    out_ref[:, nc * cn : (nc + 1) * cn] = res_n
                else:
                    outs.append(res_n)
            if out_ref is not None:
                return None
            return outs[0] if len(outs) == 1 else jnp.concatenate(outs, axis=1)

        kv_cols_pg = lax.broadcasted_iota(I32, (1, pg_sub_tok), 1)
        kv_cols_burst = (
            kv_cols_pg
            if burst_sub_tok == pg_sub_tok
            else lax.broadcasted_iota(I32, (1, burst_sub_tok), 1)
        )
        new_cols = lax.broadcasted_iota(I32, (1, kv_pad_len), 1)
        cos_q = (
            cos_all
            if nh == 1
            else jnp.broadcast_to(cos_all[:, None, :], (mr, nh, hd)).reshape(
                mr * nh, hd
            )
        )
        sin_q = (
            sin_all
            if nh == 1
            else jnp.broadcast_to(sin_all[:, None, :], (mr, nh, hd)).reshape(
                mr * nh, hd
            )
        )
        q_pos_q = (
            q_pos_all[:, None]
            if nh == 1
            else jnp.concatenate(
                [
                    jnp.broadcast_to(q_pos_all[r : r + 1, None], (nh, 1))
                    for r in range(mr)
                ],
                axis=0,
            )
        )
        cos_qk_cat = jnp.concatenate([cos_q, cos_all], axis=0)
        sin_qk_cat = jnp.concatenate([sin_q, sin_all], axis=0)

        def _apply_rope_batch(
            x_bf: jax.Array, cos_b: jax.Array, sin_b: jax.Array
        ) -> jax.Array:
            x_rot = jnp.dot(x_bf, scr["rot_swap"][...], preferred_element_type=F32)
            return (x_bf.astype(F32) * cos_b + x_rot * sin_b).astype(BF16)

        def _run_attention(
            li: Any,
            slot: int,
            is_local: bool,
            first_attn: Any,
            on_ar_start: Callable[[], None] | None = None,
            prev_ar_rs_only: Any = False,
        ) -> None:
            sm_slot = scr["smalls"][slot]
            qk_slot = scr["qkn"][slot]
            _rmsnorm_to_ref(scr["stream"], sm_slot[_S_ATTN_NORM], scr["x_work"])
            qkv = _tiled_gemm_k(
                scr["x_work"],
                w["wqkv"],
                li,
                scr["qkv_w"],
                h,
                qkv_w,
                ck_qkv,
                scr["qkv_sem"],
                preloaded=min(2, h // ck_qkv),
            ).astype(BF16)
            _prefetch_wo(li)

            pt_active = pt_ref if (is_local or not two_page_tables) else pt_gl_ref
            max_seq_pages = pt_active.shape[1]
            if use_pt_groups:
                if isinstance(li, int):
                    pt_row_base: Any = jnp.int32(pt_row_offsets[li])
                elif pt_off_ref is not None:
                    pt_row_base = pt_off_ref[li]
                else:
                    pt_row_base = jnp.int32(0)
            else:
                pt_row_base = jnp.int32(0)

            eff_burst = gl_burst_pages if (not is_local and gl_burst_pages > 1) else 1
            pool_list = (swa_pools if is_local else gl_pools) or (0,)
            pool_slot = (
                jnp.int32(layer_kv_slots[li])
                if (per_layer_kv and isinstance(li, int))
                else (kv_slot_ref[li] if kv_slot_ref is not None else jnp.int32(0))
            )

            def _pt_lookup(pt_b_arg: Any, pg: Any) -> Any:
                col = (
                    lax.rem(pg, max_seq_pages)
                    if (is_local and two_page_tables)
                    else jnp.clip(pg, 0, max_seq_pages - 1)
                )
                return pt_active[pt_b_arg, col]

            def _kv_1pg_dst(s_buf: Any) -> Any:
                return (
                    scr["kv_ring"].at[s_buf]
                    if gl_burst_pages == 1
                    else scr["kv_ring"].at[s_buf, pl.ds(0, page_size)]
                )

            def _kv_rd_start(pg_idx: Any, dst_ref: Any, sem_ref: Any) -> None:
                if not per_layer_kv:
                    pltpu.make_async_copy(
                        kv_in_refs[0].at[0, li, pg_idx], dst_ref, sem_ref
                    ).start()
                elif isinstance(li, int):
                    pltpu.make_async_copy(
                        kv_in_refs[layer_pool[li]].at[pg_idx], dst_ref, sem_ref
                    ).start()
                else:
                    bswitch(
                        pool_slot,
                        [
                            functools.partial(
                                _kv_dma,
                                kv_in_refs[p],
                                pg_idx,
                                dst_ref,
                                sem_ref,
                                read=True,
                                wait=False,
                            )
                            for p in pool_list
                        ],
                    )

            def _kv_rd_wait(pg_idx: Any, dst_ref: Any, sem_ref: Any) -> None:
                if not per_layer_kv:
                    pltpu.make_async_copy(
                        kv_in_refs[0].at[0, li, pg_idx], dst_ref, sem_ref
                    ).wait()
                elif isinstance(li, int):
                    pltpu.make_async_copy(
                        kv_in_refs[layer_pool[li]].at[pg_idx], dst_ref, sem_ref
                    ).wait()
                elif interpret:
                    bswitch(
                        pool_slot,
                        [
                            functools.partial(
                                _kv_dma,
                                kv_in_refs[p],
                                pg_idx,
                                dst_ref,
                                sem_ref,
                                read=True,
                                wait=True,
                            )
                            for p in pool_list
                        ],
                    )
                else:
                    pltpu.make_async_copy(dst_ref, dst_ref, sem_ref).wait()

            def _kv_burst_start(pt_b_arg: Any, pg_base: Any, s_buf: Any) -> None:
                def _start_burst_ref(kv_base_ref: Any) -> None:
                    def _start_p(p: Any, _: Any) -> None:
                        pt_id = _pt_lookup(pt_b_arg, pg_base + p)
                        pltpu.make_async_copy(
                            kv_base_ref.at[pt_id],
                            scr["kv_ring"].at[s_buf, pl.ds(p * page_size, page_size)],
                            scr["kv_sem"].at[s_buf],
                        ).start()
                        return None

                    lax.fori_loop(0, eff_burst, _start_p, None)

                if not per_layer_kv:
                    _start_burst_ref(kv_in_refs[0].at[0, li])
                elif isinstance(li, int):
                    _start_burst_ref(kv_in_refs[layer_pool[li]])
                else:
                    bswitch(
                        pool_slot,
                        [
                            functools.partial(_start_burst_ref, kv_in_refs[p])
                            for p in pool_list
                        ],
                    )

            def _kv_burst_wait(pt_b_arg: Any, pg_base: Any, s_buf: Any) -> None:
                if not interpret:
                    dst_b = scr["kv_ring"].at[s_buf]
                    pltpu.make_async_copy(dst_b, dst_b, scr["kv_sem"].at[s_buf]).wait()
                else:
                    for p in range(eff_burst):
                        pt_id = _pt_lookup(pt_b_arg, pg_base + p)
                        _kv_rd_wait(
                            pt_id,
                            scr["kv_ring"].at[s_buf, pl.ds(p * page_size, page_size)],
                            scr["kv_sem"].at[s_buf],
                        )

            p0_l: list[Any] = []
            start_pg_l: list[Any] = []
            n_hist_l: list[Any] = []
            n_full_l: list[Any] = []
            n_tail_l: list[Any] = []
            pt_b_l: list[Any] = []
            for b in range(max_reqs):
                p0_b = ctrl_ref[1, b * T]
                s_pos_b = (
                    jnp.maximum(jnp.int32(0), p0_b - (swa - 1))
                    if is_local
                    else jnp.int32(0)
                )
                s_pg_b = s_pos_b // page_size
                n_h_b = jnp.where(
                    (p0_b >= 0) & (p0_b > s_pos_b),
                    ((p0_b - 1) // page_size) - s_pg_b + 1,
                    jnp.int32(0),
                )
                pt_b_init = pt_row_base + b if use_pt_groups else b
                p0_l.append(p0_b)
                start_pg_l.append(s_pg_b)
                n_hist_l.append(n_h_b)
                if eff_burst > 1:
                    n_full_l.append(n_h_b // eff_burst)
                    n_tail_l.append(lax.rem(n_h_b, eff_burst))
                else:
                    n_full_l.append(jnp.int32(0))
                    n_tail_l.append(n_h_b)
                pt_b_l.append(pt_b_init)

            def _pf_seq_head(b_idx: int) -> None:
                @pl.when(n_hist_l[b_idx] > 0)
                def _pf_b():
                    if eff_burst > 1:

                        @pl.when(n_full_l[b_idx] > 0)
                        def _pf_b_full():
                            _kv_burst_start(
                                pt_b_l[b_idx], start_pg_l[b_idx], jnp.int32(0)
                            )

                        @pl.when(n_full_l[b_idx] == 0)
                        def _pf_b_tail():
                            _kv_rd_start(
                                _pt_lookup(pt_b_l[b_idx], start_pg_l[b_idx]),
                                _kv_1pg_dst(0),
                                scr["kv_sem"].at[0],
                            )
                    else:
                        _kv_rd_start(
                            _pt_lookup(pt_b_l[b_idx], start_pg_l[b_idx]),
                            _kv_1pg_dst(0),
                            scr["kv_sem"].at[0],
                        )

            if max_reqs > 0:
                _pf_seq_head(0)

            q_norm_w = qk_slot[0]
            k_norm_w = qk_slot[1]
            attn_scale = base_attn_scale if is_local else gl_attn_scale

            # Batched QK RMSNorm + optional RoPE across all `nh` Q heads and K.
            q_raw = qkv[:, :hd] if nh == 1 else qkv[:, : nh * hd].reshape(mr * nh, hd)
            q_normed = _rmsnorm_f32(q_raw, q_norm_w, eps).astype(BF16)
            k_normed = _rmsnorm_f32(
                qkv[:, nh * hd : (nh + 1) * hd], k_norm_w, eps
            ).astype(BF16)
            if is_local:
                qk_rope = _apply_rope_batch(
                    jnp.concatenate([q_normed, k_normed], axis=0),
                    cos_qk_cat,
                    sin_qk_cat,
                )
                q_all = qk_rope[: mr * nh]
                k_vec = qk_rope[mr * nh :]
            else:
                q_all = q_normed
                k_vec = k_normed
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
            att_chunks: list[jax.Array] = []
            for b in range(max_reqs):
                r0 = b * T
                p0 = p0_l[b]
                start_pg = start_pg_l[b]
                n_hist = n_hist_l[b]
                n_full = n_full_l[b]
                n_tail = n_tail_l[b]
                pt_b = pt_b_l[b]

                def _pf_next_b(b_idx: int = b) -> None:
                    if b_idx + 1 < max_reqs:
                        _pf_seq_head(b_idx + 1)

                def _active_seq(
                    *,
                    b: int = b,
                    r0: int = r0,
                    p0: Any = p0,
                    start_pg: Any = start_pg,
                    n_hist: Any = n_hist,
                    n_full: Any = n_full,
                    n_tail: Any = n_tail,
                    pt_b: Any = pt_b,
                    pf_fn: Callable[[], None] = _pf_next_b,
                ) -> jax.Array:
                    q_seq = q_all[r0 * nh : (r0 + T) * nh]
                    q_blk = (
                        q_seq
                        if q_nh_t == T * nh
                        else jnp.concatenate(
                            [q_seq, jnp.zeros((q_nh_t - T * nh, hd), BF16)], axis=0
                        )
                    )
                    q_pos_seq = q_pos_q[r0 * nh : (r0 + T) * nh]
                    q_row_pos = (
                        q_pos_seq
                        if q_nh_t == T * nh
                        else jnp.concatenate(
                            [q_pos_seq, jnp.full((q_nh_t - T * nh, 1), -1, I32)],
                            axis=0,
                        )
                    )
                    q_valid = q_row_pos >= 0

                    m_st = jnp.full((q_nh_t, 1), -1e30, F32)
                    l_st = jnp.zeros((q_nh_t, 1), F32)
                    acc_st = jnp.zeros((q_nh_t, hd), F32)

                    def _attend_sub_chunk(
                        m_c: jax.Array,
                        l_c: jax.Array,
                        acc_c: jax.Array,
                        kv_sub: jax.Array,
                        base_pos: Any,
                        cols_iota: jax.Array,
                    ) -> tuple[jax.Array, jax.Array, jax.Array]:
                        kp = kv_sub[:, 0, 0, :].astype(BF16)
                        vp = kv_sub[:, 0, 1, :].astype(BF16)
                        sc = (
                            lax.dot_general(
                                q_blk,
                                kp,
                                (((1,), (1,)), ((), ())),
                                preferred_element_type=F32,
                            )
                            * attn_scale
                        )
                        k_pos = base_pos + cols_iota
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

                    def _1pg_loop(
                        base_pg: Any,
                        n_pages: Any,
                        buf_off: Any,
                        st_init: tuple[jax.Array, jax.Array, jax.Array],
                    ) -> tuple[jax.Array, jax.Array, jax.Array]:
                        def _page_step(
                            ti: Any, st: tuple[jax.Array, jax.Array, jax.Array]
                        ) -> tuple[jax.Array, jax.Array, jax.Array]:
                            m_c, l_c, acc_c = st
                            s_buf = (buf_off + ti) % 2
                            pg = base_pg + ti
                            pt_id = _pt_lookup(pt_b, pg)
                            _kv_rd_wait(
                                pt_id, _kv_1pg_dst(s_buf), scr["kv_sem"].at[s_buf]
                            )

                            @pl.when(ti + 1 < n_pages)
                            def _prefetch_pg():
                                n_pt = _pt_lookup(pt_b, pg + 1)
                                _kv_rd_start(
                                    n_pt,
                                    _kv_1pg_dst(1 - s_buf),
                                    scr["kv_sem"].at[1 - s_buf],
                                )

                            if pg_sub_tok == page_size:
                                return _attend_sub_chunk(
                                    m_c,
                                    l_c,
                                    acc_c,
                                    _kv_1pg_dst(s_buf)[...],
                                    pg * page_size,
                                    kv_cols_pg,
                                )
                            for j in range(page_size // pg_sub_tok):
                                kv_sub = scr["kv_ring"].at[
                                    s_buf, pl.ds(j * pg_sub_tok, pg_sub_tok)
                                ][...]
                                m_c, l_c, acc_c = _attend_sub_chunk(
                                    m_c,
                                    l_c,
                                    acc_c,
                                    kv_sub,
                                    pg * page_size + j * pg_sub_tok,
                                    kv_cols_pg,
                                )
                            return m_c, l_c, acc_c

                        return lax.fori_loop(0, n_pages, _page_step, st_init)

                    if eff_burst > 1:

                        def _burst_step(
                            bi: Any, st: tuple[jax.Array, jax.Array, jax.Array]
                        ) -> tuple[jax.Array, jax.Array, jax.Array]:
                            m_c, l_c, acc_c = st
                            s_buf = bi % 2
                            pg_base = start_pg + bi * eff_burst
                            _kv_burst_wait(pt_b, pg_base, s_buf)

                            @pl.when(bi + 1 < n_full)
                            def _pf_next_burst():
                                _kv_burst_start(pt_b, pg_base + eff_burst, 1 - s_buf)

                            @pl.when((bi + 1 == n_full) & (n_tail > 0))
                            def _pf_first_tail():
                                _kv_rd_start(
                                    _pt_lookup(pt_b, pg_base + eff_burst),
                                    _kv_1pg_dst(1 - s_buf),
                                    scr["kv_sem"].at[1 - s_buf],
                                )

                            if burst_sub_tok == gl_burst_tokens:
                                return _attend_sub_chunk(
                                    m_c,
                                    l_c,
                                    acc_c,
                                    scr["kv_ring"][s_buf],
                                    pg_base * page_size,
                                    kv_cols_burst,
                                )
                            for j in range(gl_burst_tokens // burst_sub_tok):
                                kv_sub = scr["kv_ring"].at[
                                    s_buf, pl.ds(j * burst_sub_tok, burst_sub_tok)
                                ][...]
                                m_c, l_c, acc_c = _attend_sub_chunk(
                                    m_c,
                                    l_c,
                                    acc_c,
                                    kv_sub,
                                    pg_base * page_size + j * burst_sub_tok,
                                    kv_cols_burst,
                                )
                            return m_c, l_c, acc_c

                        def _run_bursts():
                            return lax.fori_loop(
                                0, n_full, _burst_step, (m_st, l_st, acc_st)
                            )

                        m_st, l_st, acc_st = lax.cond(
                            n_full > 0, _run_bursts, lambda: (m_st, l_st, acc_st)
                        )
                        tail_pg0 = start_pg + n_full * eff_burst
                        tail_buf0 = lax.rem(n_full, 2)
                        m_st, l_st, acc_st = lax.cond(
                            n_tail > 0,
                            lambda: _1pg_loop(
                                tail_pg0, n_tail, tail_buf0, (m_st, l_st, acc_st)
                            ),
                            lambda: (m_st, l_st, acc_st),
                        )
                    else:
                        m_st, l_st, acc_st = lax.cond(
                            n_hist > 0,
                            lambda: _1pg_loop(
                                start_pg, n_hist, jnp.int32(0), (m_st, l_st, acc_st)
                            ),
                            lambda: (m_st, l_st, acc_st),
                        )
                    # Overlap next sequence's page-0 fetch behind local-T attention.
                    pf_fn()

                    # Local `T` tokens attention (padded to `[kv_pad_len, hd]`).
                    k_loc = (
                        k_fp8[r0 : r0 + T].astype(BF16)
                        if kv_pad_len == T
                        else jnp.concatenate(
                            [
                                k_fp8[r0 : r0 + T].astype(BF16),
                                jnp.zeros((kv_pad_len - T, hd), BF16),
                            ],
                            axis=0,
                        )
                    )
                    v_loc = (
                        v_fp8[r0 : r0 + T].astype(BF16)
                        if kv_pad_len == T
                        else jnp.concatenate(
                            [
                                v_fp8[r0 : r0 + T].astype(BF16),
                                jnp.zeros((kv_pad_len - T, hd), BF16),
                            ],
                            axis=0,
                        )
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
                    new_pos = (
                        q_pos_all[r0 : r0 + T]
                        if kv_pad_len == T
                        else jnp.concatenate(
                            [
                                q_pos_all[r0 : r0 + T],
                                jnp.full((kv_pad_len - T,), -1, I32),
                            ]
                        )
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
                    out_live = out_seq[: T * nh]
                    return out_live if nh == 1 else out_live.reshape(T, nh * hd)

                def _inactive_seq(pf_fn: Callable[[], None] = _pf_next_b) -> jax.Array:
                    pf_fn()
                    return jnp.zeros((T, nh * hd), BF16)

                att_chunks.append(lax.cond(p0 >= 0, _active_seq, _inactive_seq))

            att_rows = (
                att_chunks[0] if max_reqs == 1 else jnp.concatenate(att_chunks, axis=0)
            )
            scr["att_out"][...] = (
                att_rows
                if mr == r_tok
                else jnp.concatenate(
                    [att_rows, jnp.zeros((mr - r_tok, nh * hd), BF16)], axis=0
                )
            )

            _tiled_gemm_kn(
                scr["att_out"][...],
                w["wo"],
                li,
                wo_w_ref,
                nh * hd,
                h,
                nh * hd,
                cn_wo,
                scr["wo_sem"],
                preloaded=min(2, h // cn_wo),
                out_ref=scr["x_work"],
                out_dtype=BF16,
            )
            wo_sum = ar.allreduce(
                1,
                scr["x_work"][:r_tok],
                first_attn,
                prev_rs_only=prev_ar_rs_only,
                on_r0_start=on_ar_start,
                out_dtype=BF16,
            )
            scr["x_work"][...] = _pad_live_rows(wo_sum)
            _apply_post_ar_residual(
                scr["x_work"],
                sm_slot[_S_POST_ATTN_NORM],
                sm_slot[_S_ATTN_B],
                sm_slot[_S_ATTN_R],
            )

        def _run_dense_ffn(
            di_idx: int, slot: int, on_ar_start: Callable[[], None] | None = None
        ) -> None:
            sm_slot = scr["smalls"][slot]
            _rmsnorm_to_ref(scr["stream"], sm_slot[_S_FFN_NORM], scr["x_work"])
            n_du_tiles = (i_dense_r // cn_du) * (h // ck_du)
            up_out = _tiled_gemm_kn(
                scr["x_work"],
                w["dense_up"],
                di_idx,
                du_w_ref,
                h,
                i_dense_r,
                ck_du,
                cn_du,
                scr["du_sem"],
                preloaded=min(2, n_du_tiles),
            )
            assert up_out is not None
            md_act = _relu2_bf16(up_out)
            mid_dense_ref[...] = (
                md_act
                if mid_dense_rows == mr
                else jnp.concatenate(
                    [md_act, jnp.zeros((mid_dense_rows - mr, i_dense_r), BF16)], axis=0
                )
            )
            md_in = (
                mid_dense_ref[...][:mr] if mid_dense_rows != mr else mid_dense_ref[...]
            )
            _tiled_gemm_kn_single_sem(
                md_in,
                w["dense_down"],
                di_idx,
                dd_w_ref,
                i_dense_r,
                h,
                ck_dd,
                cn_dd,
                scr["fn_sem"].at[0],
                out_ref=scr["x_work"],
                out_dtype=BF16,
            )
            dn_pack = jnp.concatenate(
                [scr["x_work"][:r_tok], jnp.zeros((r_tok, h), BF16)], axis=0
            )
            ffn_sum = ar.allreduce(
                0,
                dn_pack,
                jnp.bool_(False),
                on_r0_start=on_ar_start,
                out_dtype=BF16,
            )[:r_tok]
            scr["x_work"][...] = _pad_live_rows(ffn_sum)
            _apply_post_ar_residual(
                scr["x_work"],
                sm_slot[_S_POST_FFN_NORM],
                sm_slot[_S_FFN_B],
                sm_slot[_S_FFN_R],
            )

        tril_dot_rows = max(128, mr_e)
        tril_bf = jnp.tril(jnp.ones((tril_dot_rows, tril_dot_rows), BF16))
        n_e_chunks = mr_e // row_chunk

        def _zg_x_descs() -> list[Any]:
            assert dp_idx is not None
            if use_half_zg:
                c_idx_z = lax.rem(me, 2)
                src_ref = scr["z_x_send"]
                dst_ref = scr["z_g_x_recv"].at[c_idx_z, dp_idx]
            else:
                src_ref = scr["x_work"]
                dst_ref = scr["z_g_x_recv"].at[dp_idx]
            return [
                pltpu.make_async_remote_copy(
                    src_ref=src_ref,
                    dst_ref=dst_ref,
                    send_sem=scr["zg_ssem"].at[dx - 1, 0],
                    recv_sem=scr["zg_rsem"].at[dx - 1, 0],
                    device_id=(dp_idx ^ dx, me),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for dx in range(1, dp_size)
            ]

        def _zg_tk_descs() -> list[Any]:
            assert dp_idx is not None
            return [
                pltpu.make_async_remote_copy(
                    src_ref=scr["z_tk_send"],
                    dst_ref=scr["z_g_tk_recv"].at[dp_idx],
                    send_sem=scr["zg_ssem"].at[dx - 1, 1],
                    recv_sem=scr["zg_rsem"].at[dx - 1, 1],
                    device_id=(dp_idx ^ dx, me),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for dx in range(1, dp_size)
            ]

        def _zg_d2d_descs() -> list[Any]:
            assert dp_idx is not None
            c_idx_z = lax.rem(me, 2)
            return [
                pltpu.make_async_remote_copy(
                    src_ref=scr["z_g_x_recv"].at[c_idx_z],
                    dst_ref=scr["z_g_x_recv"].at[c_idx_z],
                    send_sem=scr["zg_d2d_ssem"].at[0],
                    recv_sem=scr["zg_d2d_rsem"].at[0],
                    device_id=(dp_idx, me ^ 1),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            ]

        def _zrs_descs() -> list[Any]:
            assert dp_idx is not None
            return [
                pltpu.make_async_remote_copy(
                    src_ref=scr["z_rs_send"].at[dp_idx ^ dx],
                    dst_ref=scr["z_rs_recv"].at[dp_idx],
                    send_sem=scr["zrs_ssem"].at[dx - 1],
                    recv_sem=scr["zrs_rsem"].at[dx - 1],
                    device_id=(dp_idx ^ dx, me),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for dx in range(1, dp_size)
            ]

        def _run_moe_ffn(mi: Any, slot: int) -> None:
            if is_dp_layout and dp_size > 1 and not skip_comm:

                @pl.when(mi > 0)
                def _wait_prev_zg():
                    for d in _zg_x_descs():
                        d.wait_send()
                    if use_half_zg:
                        for d in _zg_d2d_descs():
                            d.wait_send()
                    for d in _zg_tk_descs():
                        d.wait_send()

            sm_slot = scr["smalls"][slot]
            _rmsnorm_to_ref(scr["stream"], sm_slot[_S_FFN_NORM], scr["x_work"])

            # Start half-hidden Z-gather immediately so x_work transfer overlaps
            # router GEMM + topk Z-gather + expert priming + shared expert.
            if is_dp_layout:
                assert dp_idx is not None
                if skip_comm or dp_size == 1:
                    for d_i in range(dp_size):
                        if use_half_zg:
                            scr["z_g_x_recv"][0, d_i] = scr["x_work"][:, :h2]
                            scr["z_g_x_recv"][1, d_i] = scr["x_work"][:, h2:]
                        else:
                            scr["z_g_x_recv"][d_i] = scr["x_work"][...]
                else:
                    if use_half_zg:
                        c_idx_z = lax.rem(me, 2)
                        h_lo = pl.multiple_of(c_idx_z * h2, h2)

                        def _fill_half_x(ci: Any, _: Any) -> None:
                            r0_c = pl.multiple_of(ci * row_chunk, row_chunk)
                            half_blk = scr["x_work"].at[
                                pl.ds(r0_c, row_chunk), pl.ds(h_lo, h2)
                            ][...]
                            scr["z_x_send"].at[pl.ds(r0_c, row_chunk)][...] = half_blk
                            scr["z_g_x_recv"].at[
                                c_idx_z, dp_idx, pl.ds(r0_c, row_chunk)
                            ][...] = half_blk
                            return None

                        lax.fori_loop(0, n_row_chunks, _fill_half_x, None)
                    else:
                        scr["z_g_x_recv"][dp_idx] = scr["x_work"][...]
                    for d in _zg_x_descs():
                        d.start()

            # 1. Router FP32 logits -> sigmoid + bias topk + normalized sqrt(8) weights.
            # Run router (+ Layout D topk Z-gather) before shared expert so active local
            # expert DMAs can start and overlap behind the shared-expert GEMMs.
            rtr_logits = _tiled_gemm_k(
                scr["x_work"],
                w["router_w"],
                mi,
                scr["rtr_w"],
                h,
                e_tot,
                ck_rtr,
                scr["rtr_sem"],
                preloaded=min(2, h // ck_rtr),
                x_f32=True,
            )
            pltpu.make_async_copy(
                w["router_bias"].at[mi], scr["rbias"].at[slot], scr["fn_sem"].at[4]
            ).wait()
            q_active_f = jnp.where(q_pos_all >= 0, jnp.float32(1.0), jnp.float32(0.0))

            def _make_uniform_ids(row_base: Any) -> jax.Array:
                g_idx = (
                    lax.broadcasted_iota(I32, (mr, topk), 0) + row_base
                ) * topk + lax.broadcasted_iota(I32, (mr, topk), 1)
                return (g_idx % ep) * er + ((g_idx // ep) % er)

            rtr_live: Any = jnp.bool_(True)
            if uniform_routing:
                # Keep router GEMM + bias load live while assigning round-robin balanced
                # experts so ablation isolates routing skew from compute/comm.
                rtr_live = jnp.abs(
                    jnp.sum(rtr_logits) + jnp.sum(scr["rbias"][slot])
                ) >= jnp.float32(0.0)
                row_base = (dp_idx * mr) if dp_idx is not None else 0
                topk_ids = jnp.where(
                    rtr_live, _make_uniform_ids(row_base), jnp.int32(0)
                )
                topk_w = jnp.where(
                    lax.broadcast_in_dim(q_active_f, (mr, topk), (0,)) > 0.0,
                    jnp.float32(routed_scale / topk),
                    jnp.float32(0.0),
                )
                topk_w = round_bf16(topk_w)
            else:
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

            def _run_sh_up() -> None:
                sh_h = _tiled_gemm_k(
                    scr["x_work"],
                    w["sh_up"],
                    mi,
                    shu_w_ref,
                    h,
                    is_r,
                    ck_shu,
                    scr["shu_sem"],
                    preloaded=min(2, h // ck_shu),
                )
                scr["mid_sh"][...] = _relu2_bf16(sh_h)

            n_shd_chunks = h // cn_shd
            n_shd_mid = max(1, n_shd_chunks // 2)

            def _run_sh_down_range(nc_lo: int, nc_hi: int) -> None:
                # `ck_shd == is_r` always (`k_chunks == 1`), so `step_idx == nc`.
                for nc in range(nc_lo, nc_hi):
                    s = nc % 2
                    pltpu.make_async_copy(
                        w["sh_down"].at[
                            mi, pl.ds(0, ck_shd), pl.ds(nc * cn_shd, cn_shd)
                        ],
                        shd_w_ref.at[s],
                        scr["shd_sem"].at[s],
                    ).wait()
                    acc_n = jnp.dot(
                        scr["mid_sh"][...],
                        shd_w_ref[s],
                        preferred_element_type=F32,
                    )
                    nxt = nc + 2
                    if nxt < n_shd_chunks:
                        pltpu.make_async_copy(
                            w["sh_down"].at[
                                mi, pl.ds(0, ck_shd), pl.ds(nxt * cn_shd, cn_shd)
                            ],
                            shd_w_ref.at[s],
                            scr["shd_sem"].at[s],
                        ).start()
                    if n_shd_chunks == 1:
                        scr["sh_part"][...] = acc_n.astype(BF16)
                    else:
                        scr["sh_part"][:, nc * cn_shd : (nc + 1) * cn_shd] = (
                            acc_n.astype(BF16)
                        )

            # 1b. Layout D topk Z-gather overlapped with sh_up (+ remaining zg_x);
            #     wait zg_tk + zg_x before hits_2d so zg_d2d hides behind priming.
            if is_dp_layout:
                assert dp_idx is not None

                def _pack_tk(ids_arr: jax.Array) -> jax.Array:
                    return jnp.concatenate(
                        [
                            ids_arr.astype(F32),
                            jnp.zeros((mr, 64 - topk), F32),
                            topk_w,
                            jnp.zeros((mr, 64 - topk), F32),
                        ],
                        axis=1,
                    )

                tk_pad = _pack_tk(topk_ids)
                scr["z_tk_send"][...] = tk_pad
                if skip_comm or dp_size == 1:
                    if uniform_routing:
                        for d_i in range(dp_size):
                            uni_d = jnp.where(
                                rtr_live, _make_uniform_ids(d_i * mr), jnp.int32(0)
                            )
                            scr["z_g_tk_recv"][d_i] = _pack_tk(uni_d)
                    else:
                        zero_tk = jnp.zeros((mr, 128), F32)
                        for d_i in range(dp_size):
                            scr["z_g_tk_recv"][d_i] = zero_tk
                        scr["z_g_tk_recv"][dp_idx] = tk_pad
                    _run_sh_up()
                else:
                    scr["z_g_tk_recv"][dp_idx] = tk_pad
                    zg_tk = _zg_tk_descs()
                    for d in zg_tk:
                        d.start()
                    _run_sh_up()
                    for d in zg_tk:
                        d.wait_recv()
                    for d in _zg_x_descs():
                        d.wait_recv()
                    if use_half_zg:
                        for d in _zg_d2d_descs():
                            d.start()
                tk_all = jnp.concatenate(
                    [scr["z_g_tk_recv"][d_i] for d_i in range(dp_size)], axis=0
                )
                topk_ids_e = tk_all[:, :topk].astype(I32)
                topk_w_e = tk_all[:, 64 : 64 + topk]
            else:
                topk_ids_e = topk_ids
                topk_w_e = topk_w

            # Build compact active local expert hit list (`0..n_hits-1`, no cumsum)
            # and exact R4 pass counts so the tile ring crosses passes and experts.
            e_base = ep_me * er
            er_pad = round_up(er, 8)
            row_iota_e = lax.broadcasted_iota(I32, (er_pad, 1), 0)
            hits_2d = jnp.zeros((er_pad, 1), I32)
            passes_2d = jnp.zeros((er_pad, 1), I32)
            n_hits = jnp.int32(0)
            for el in range(er):
                c_el = jnp.sum(
                    (
                        jnp.sum(
                            jnp.where(topk_ids_e == e_base + el, topk_w_e, 0.0), axis=1
                        )
                        > 0.0
                    ).astype(I32)
                )
                is_h = c_el > 0
                np_el = (c_el + c_tile - 1) // c_tile
                hits_2d = jnp.where(
                    is_h & (row_iota_e == n_hits), jnp.int32(el), hits_2d
                )
                passes_2d = jnp.where(is_h & (row_iota_e == n_hits), np_el, passes_2d)
                n_hits = n_hits + is_h.astype(I32)

            def _hit_expert_at(k_idx: Any) -> Any:
                return jnp.sum(jnp.where(row_iota_e == k_idx, hits_2d, 0))

            def _hit_passes_at(k_idx: Any) -> Any:
                return jnp.sum(jnp.where(row_iota_e == k_idx, passes_2d, 0))

            t_exp = t_up_tiles + t_dn_tiles
            assert nbe < t_exp, (
                f"R2 double-buffered exp_s requires nbe={nbe} < t_exp={t_exp}"
            )
            k_chunks_u = h // ek_u
            k_chunks_d = i_moe // ek_d
            wu_chunks = wu_bytes // 4096
            wd_chunks = wd_bytes // 4096
            su_chunks = su_bytes // 4096
            sd_chunks = sd_bytes // 4096
            eu_hbm = w["e_up"].bitcast(U8) if use_pool_alias else w["e_up"]
            ed_hbm = w["e_down"].bitcast(U8) if use_pool_alias else w["e_down"]
            eu_buf = scr.get("eu_bf") if not is_mxfp4 else scr.get("eu_w")
            ed_buf = scr.get("ed_bf") if not is_mxfp4 else scr.get("ed_w")
            eu_s_buf = scr.get("eu_s")
            ed_s_buf = scr.get("ed_s")

            def _slot_refs(
                slot_idx: Any,
                w_buf: Any,
                s_buf: Any,
                ek: int,
                en: int,
                w_chunks: int,
                s_chunks: int,
            ) -> tuple[Any, Any]:
                if use_pool_alias:
                    w_sl = pool_alias.view(
                        scr["moe_w_pool"].at[slot_idx, :w_chunks],
                        (ek // 2, en),
                        U8,
                    )
                    s0 = slot_idx * slot_s_chunks
                    s_sl = pool_alias.view(
                        scr["fn_s_pool"].at[pl.ds(s0, s_chunks)],
                        (ek // 32, 8, en),
                        F32,
                    )
                    return w_sl, s_sl
                return w_buf.at[slot_idx], (s_buf.at[slot_idx] if is_mxfp4 else None)

            def _copy_expert_tile(
                w_hbm_src: Any,
                s_hbm_src: Any,
                w_buf: Any,
                s_buf: Any,
                ek: int,
                en: int,
                w_chunks: int,
                s_chunks: int,
                mi_idx: Any,
                e_loc_idx: Any,
                t_nc: Any,
                t_kc: Any,
                slot_idx: Any,
                *,
                wait: bool,
            ) -> None:
                w_sl, s_sl = _slot_refs(
                    slot_idx, w_buf, s_buf, ek, en, w_chunks, s_chunks
                )
                if is_mxfp4:
                    k0 = t_kc * (ek // 2) if use_pool_alias else t_kc * ek
                    k_len = ek // 2 if use_pool_alias else ek
                    cp_w = pltpu.make_async_copy(
                        w_hbm_src.at[
                            mi_idx,
                            e_loc_idx,
                            pl.ds(k0, k_len),
                            pl.ds(t_nc * en, en),
                        ],
                        w_sl,
                        scr["ew_sem"].at[slot_idx],
                    )
                    s_dst = s_sl.at[:, :1, :] if use_pool_alias else s_sl
                    cp_s = pltpu.make_async_copy(
                        s_hbm_src.at[
                            mi_idx,
                            e_loc_idx,
                            pl.ds(t_kc * (ek // 32), ek // 32),
                            :1,
                            pl.ds(t_nc * en, en),
                        ],
                        s_dst,
                        scr["es_sem"].at[slot_idx],
                    )
                    if wait:
                        cp_w.wait()
                        cp_s.wait()
                    else:
                        cp_w.start()
                        cp_s.start()
                else:
                    cp_w = pltpu.make_async_copy(
                        w_hbm_src.at[
                            mi_idx,
                            e_loc_idx,
                            pl.ds(t_kc * ek, ek),
                            pl.ds(t_nc * en, en),
                        ],
                        w_sl,
                        scr["ew_sem"].at[slot_idx],
                    )
                    if wait:
                        cp_w.wait()
                    else:
                        cp_w.start()

            def _ring_start_e_tile(e_tgt: Any, et_g: Any, slot_idx: Any) -> None:
                def _start_up() -> None:
                    t_nc_u = et_g if k_chunks_u == 1 else lax.div(et_g, k_chunks_u)
                    t_kc_u = (
                        jnp.int32(0) if k_chunks_u == 1 else lax.rem(et_g, k_chunks_u)
                    )
                    _copy_expert_tile(
                        eu_hbm,
                        w["e_up_s"],
                        eu_buf,
                        eu_s_buf,
                        ek_u,
                        en_u,
                        wu_chunks,
                        su_chunks,
                        mi,
                        e_tgt,
                        t_nc_u,
                        t_kc_u,
                        slot_idx,
                        wait=False,
                    )

                def _start_dn() -> None:
                    dn_t = et_g - t_up_tiles
                    t_nc_d = dn_t if k_chunks_d == 1 else lax.div(dn_t, k_chunks_d)
                    t_kc_d = (
                        jnp.int32(0) if k_chunks_d == 1 else lax.rem(dn_t, k_chunks_d)
                    )
                    _copy_expert_tile(
                        ed_hbm,
                        w["e_down_s"],
                        ed_buf,
                        ed_s_buf,
                        ek_d,
                        en_d,
                        wd_chunks,
                        sd_chunks,
                        mi,
                        e_tgt,
                        t_nc_d,
                        t_kc_d,
                        slot_idx,
                        wait=False,
                    )

                lax.cond(et_g < t_up_tiles, _start_up, _start_dn)

            # 2. Prime first active expert's scale + initial ring slots before shared
            # expert so weight DMAs overlap with sh_up / sh_down compute.
            @pl.when(n_hits > 0)
            def _prime_first_expert() -> None:
                e0 = _hit_expert_at(0)
                pltpu.make_async_copy(
                    w["expert_scale"].at[mi, e0],
                    scr["exp_s"].at[0],
                    scr["exps_sem"].at[0],
                ).start()

                def _prime_step(pt: Any, _: Any) -> None:
                    _ring_start_e_tile(e0, pt, pt)
                    return None

                lax.fori_loop(0, nbe, _prime_step, None)

            # 3. For layout='tp', run shared expert before routed experts to hide
            #    e0 priming. For layout='dp4', sh_up already overlapped zg_tk/zg_x
            #    and sh_down runs inside Host-RS; only drain zg_d2d here.
            if is_dp_layout:
                if dp_size > 1 and not skip_comm and use_half_zg:
                    for d in _zg_d2d_descs():
                        d.wait_recv()
            else:
                _run_sh_up()
                _run_sh_down_range(0, n_shd_chunks)

            # 4. Active EP-local routed experts with continuous ring prefetch.
            scr["routed_acc"][...] = jnp.zeros((mr_e, h), F32)

            def _expert_gemm_kn(
                x_in_mat: jax.Array,
                w_hbm_src: Any,
                s_hbm: Any,
                w_buf: Any,
                s_buf: Any,
                mi_idx: Any,
                e_loc_idx: Any,
                k_tot: int,
                n_tot: int,
                ek: int,
                en: int,
                w_mat_bytes: int,
                s_mat_bytes: int,
                out_vmem: Any,
                apply_relu2: bool,
                g_base: Any,
                prefetch_fn: Callable[[Any, Any], None],
                *,
                use_r5: bool = False,
                use_r5_swapped: bool = False,
            ) -> None:
                out_rows = x_in_mat.shape[0]
                n_chunks = n_tot // en
                k_chunks = k_tot // ek
                w_chunks = w_mat_bytes // 4096
                s_chunks = s_mat_bytes // 4096

                def _compute_slot_acc(s: Any, x_sl: jax.Array) -> jax.Array:
                    w_sl, s_sl = _slot_refs(s, w_buf, s_buf, ek, en, w_chunks, s_chunks)
                    if is_mxfp4:
                        if use_r5:
                            w_fp4_src = (
                                w_sl.bitcast(jnp.float4_e2m1fn)
                                if use_pool_alias
                                else w_buf.at[s]
                            )
                            sc_src = s_sl if use_pool_alias else s_buf.at[s]
                            return _r5_mxfp4_chunked_dot(
                                x_sl,
                                w_fp4_src,
                                sc_src,
                                ek,
                                en,
                                swapped=use_r5_swapped,
                            )
                        w_fp4 = (
                            w_sl.bitcast(jnp.float4_e2m1fn)[...]
                            if use_pool_alias
                            else w_buf[s]
                        )
                        sc_bf16 = (
                            s_sl[:, pl.ds(0, 32, 0), :].astype(BF16)
                            if use_pool_alias
                            else jnp.broadcast_to(
                                s_buf[s].astype(BF16), (ek // 32, 32, en)
                            )
                        )
                        return _dequant_mxfp4_chunked_dot(x_sl, w_fp4, sc_bf16, ek, en)
                    return jnp.dot(x_sl, w_buf[s], preferred_element_type=F32)

                if k_chunks == 1 and n_chunks > 1 and (interpret or en % 128 == 0):

                    def _nc_body(nc: Any, _: Any) -> None:
                        g = g_base + nc
                        s = lax.rem(g, nbe)
                        _copy_expert_tile(
                            w_hbm_src,
                            s_hbm,
                            w_buf,
                            s_buf,
                            ek,
                            en,
                            w_chunks,
                            s_chunks,
                            mi_idx,
                            e_loc_idx,
                            nc,
                            0,
                            s,
                            wait=True,
                        )
                        tile_acc = _compute_slot_acc(s, x_in_mat)
                        val = (
                            _relu2_bf16(tile_acc)
                            if apply_relu2
                            else round_bf16(tile_acc)
                        )
                        if out_rows < c_tile:
                            padded_val = jnp.pad(val, ((0, 8 - out_rows), (0, 0)))
                            out_vmem.at[:8, pl.ds(nc * en, en)][...] = padded_val
                        else:
                            out_vmem.at[:, pl.ds(nc * en, en)][...] = val
                        prefetch_fn(g + nbe, s)
                        return None

                    lax.fori_loop(0, n_chunks, _nc_body, None)
                    return None

                step_i = 0
                for nc in range(n_chunks):
                    acc: Any = None if k_chunks == 1 else jnp.zeros((out_rows, en), F32)
                    for kc in range(k_chunks):
                        g = g_base + step_i
                        s = lax.rem(g, nbe)
                        _copy_expert_tile(
                            w_hbm_src,
                            s_hbm,
                            w_buf,
                            s_buf,
                            ek,
                            en,
                            w_chunks,
                            s_chunks,
                            mi_idx,
                            e_loc_idx,
                            nc,
                            kc,
                            s,
                            wait=True,
                        )
                        tile_acc = _compute_slot_acc(
                            s, x_in_mat[:, kc * ek : (kc + 1) * ek]
                        )
                        acc = tile_acc if acc is None else (acc + tile_acc)
                        prefetch_fn(g + nbe, s)
                        step_i += 1
                    val = _relu2_bf16(acc) if apply_relu2 else round_bf16(acc)
                    if out_rows < c_tile:
                        out_vmem[:8, nc * en : (nc + 1) * en] = jnp.pad(
                            val, ((0, 8 - out_rows), (0, 0))
                        )
                    else:
                        out_vmem[:, nc * en : (nc + 1) * en] = val
                return None

            def _read_expert_x_chunk(ci: Any) -> jax.Array:
                if is_dp_layout:
                    if use_half_zg:
                        if chunks_per_dp == 1:
                            h0 = scr["z_g_x_recv"][0, ci]
                            h1 = scr["z_g_x_recv"][1, ci]
                            return jnp.concatenate([h0, h1], axis=1)
                        d_i = ci // chunks_per_dp
                        sub_off = pl.multiple_of(
                            (ci % chunks_per_dp) * row_chunk, row_chunk
                        )
                        h0 = scr["z_g_x_recv"].at[0, d_i, pl.ds(sub_off, row_chunk)][
                            ...
                        ]
                        h1 = scr["z_g_x_recv"].at[1, d_i, pl.ds(sub_off, row_chunk)][
                            ...
                        ]
                        return jnp.concatenate([h0, h1], axis=1)
                    if chunks_per_dp == 1:
                        return scr["z_g_x_recv"][ci]
                    d_i = ci // chunks_per_dp
                    sub_off = pl.multiple_of(
                        (ci % chunks_per_dp) * row_chunk, row_chunk
                    )
                    return scr["z_g_x_recv"].at[d_i, pl.ds(sub_off, row_chunk)][...]
                if mr == row_chunk:
                    return scr["x_work"][...]
                r0_c = pl.multiple_of(ci * row_chunk, row_chunk)
                return scr["x_work"].at[pl.ds(r0_c, row_chunk)][...]

            def _hit_expert_step(k_hit: Any, g_exp_cur: Any) -> Any:
                e_loc = _hit_expert_at(k_hit)
                n_passes_exp = _hit_passes_at(k_hit)
                g_exp_next = g_exp_cur + n_passes_exp * t_exp
                exp_s_slot = lax.rem(k_hit, 2)

                @pl.when(k_hit + 1 < n_hits)
                def _pf_next_exps() -> None:
                    nxt_s = 1 - exp_s_slot
                    pltpu.make_async_copy(
                        w["expert_scale"].at[mi, _hit_expert_at(k_hit + 1)],
                        scr["exp_s"].at[nxt_s],
                        scr["exps_sem"].at[nxt_s],
                    ).start()

                def _pf_ring(nxt: Any, slot_idx: Any) -> None:
                    same_exp = nxt < g_exp_next

                    @pl.when(same_exp | (k_hit + 1 < n_hits))
                    def _do_pf() -> None:
                        e_tgt = jnp.where(same_exp, e_loc, _hit_expert_at(k_hit + 1))
                        et = jnp.where(
                            same_exp,
                            lax.rem(nxt - g_exp_cur, t_exp),
                            nxt - g_exp_next,
                        )
                        _ring_start_e_tile(e_tgt, et, slot_idx)

                g_e = e_base + e_loc
                tok_w_1d = jnp.sum(jnp.where(topk_ids_e == g_e, topk_w_e, 0.0), axis=1)
                active_mask = tok_w_1d > 0.0
                c_act = jnp.sum(active_mask.astype(I32))

                def _compact_prefix_state() -> tuple[
                    jax.Array, jax.Array, jax.Array, jax.Array
                ]:
                    act_bf = active_mask.astype(BF16)
                    act_pad = (
                        act_bf
                        if mr_e == tril_dot_rows
                        else jnp.pad(act_bf, (0, tril_dot_rows - mr_e))
                    )
                    pref_all = (
                        jnp.dot(
                            tril_bf,
                            jnp.broadcast_to(act_pad[:, None], (tril_dot_rows, 128)),
                            preferred_element_type=F32,
                        )[:mr_e, 0].astype(I32)
                        - 1
                    )
                    return (
                        pref_all,
                        lax.broadcasted_iota(I32, (row_chunk, mr_e), 1),
                        lax.broadcasted_iota(I32, (row_chunk, mr_e), 0),
                        active_mask.astype(I32),
                    )

                def _gather_compact_x(
                    n_slots: int,
                    local_slot: jax.Array,
                    mr_col_iota: jax.Array,
                    rc_row_iota: jax.Array,
                    active_i32: jax.Array,
                ) -> jax.Array:
                    g_slot_iota = lax.broadcasted_iota(I32, (n_slots, row_chunk), 0)

                    def _gather_chunk(ci: Any, acc_x: jax.Array) -> jax.Array:
                        r0_c = pl.multiple_of(ci * row_chunk, row_chunk)
                        sel_blk = mr_col_iota == (rc_row_iota + r0_c)
                        ls_blk = jnp.sum(
                            jnp.where(sel_blk, local_slot[None, :], 0), axis=1
                        )
                        act_blk = (
                            jnp.sum(jnp.where(sel_blk, active_i32[None, :], 0), axis=1)
                            > 0
                        )
                        has_row = jnp.any(act_blk & (ls_blk >= 0) & (ls_blk < n_slots))

                        def _do_gather() -> jax.Array:
                            p_blk = jnp.where(
                                act_blk[None, :] & (g_slot_iota == ls_blk[None, :]),
                                BF16(1.0),
                                BF16(0.0),
                            )
                            x_blk = _read_expert_x_chunk(ci)
                            return acc_x + jnp.dot(
                                p_blk, x_blk, preferred_element_type=F32
                            )

                        return lax.cond(has_row, _do_gather, lambda: acc_x)

                    return lax.fori_loop(
                        0,
                        n_e_chunks,
                        _gather_chunk,
                        jnp.zeros((n_slots, h), F32),
                    ).astype(BF16)

                def _scatter_compact_y(
                    n_slots: int,
                    local_slot: jax.Array,
                    mr_col_iota: jax.Array,
                    rc_row_iota: jax.Array,
                    active_i32: jax.Array,
                    y_norm: jax.Array,
                ) -> None:
                    s_slot_iota = lax.broadcasted_iota(I32, (row_chunk, n_slots), 1)

                    def _scatter_chunk(ci: Any, _: Any) -> None:
                        r0_c = pl.multiple_of(ci * row_chunk, row_chunk)
                        sel_blk = mr_col_iota == (rc_row_iota + r0_c)
                        ls_blk = jnp.sum(
                            jnp.where(sel_blk, local_slot[None, :], 0), axis=1
                        )
                        act_blk = (
                            jnp.sum(jnp.where(sel_blk, active_i32[None, :], 0), axis=1)
                            > 0
                        )

                        @pl.when(jnp.any(act_blk & (ls_blk >= 0) & (ls_blk < n_slots)))
                        def _do_scatter() -> None:
                            w_blk = jnp.sum(
                                jnp.where(sel_blk, tok_w_1d[None, :], 0.0), axis=1
                            )
                            pw_blk = jnp.where(
                                act_blk[:, None] & (s_slot_iota == ls_blk[:, None]),
                                w_blk[:, None],
                                0.0,
                            ).astype(BF16)
                            delta = jnp.dot(pw_blk, y_norm, preferred_element_type=F32)
                            scr["routed_acc"].at[pl.ds(r0_c, row_chunk)][...] = (
                                scr["routed_acc"].at[pl.ds(r0_c, row_chunk)][...]
                                + delta
                            )

                        return None

                    lax.fori_loop(0, n_e_chunks, _scatter_chunk, None)

                def _run_compact_passes() -> None:
                    pref_all, mr_col_iota, rc_row_iota, active_i32 = (
                        _compact_prefix_state()
                    )

                    def _pass_body(p_i: Any, _: Any) -> None:
                        local_slot = pref_all - p_i * c_tile
                        x_c = _gather_compact_x(
                            c_tile, local_slot, mr_col_iota, rc_row_iota, active_i32
                        )
                        g_base_p = g_exp_cur + p_i * t_exp
                        _expert_gemm_kn(
                            x_c,
                            eu_hbm,
                            w["e_up_s"],
                            eu_buf,
                            eu_s_buf,
                            mi,
                            e_loc,
                            h,
                            i_moe,
                            ek_u,
                            en_u,
                            wu_bytes,
                            su_bytes,
                            scr["mid_moe"],
                            True,
                            g_base_p,
                            _pf_ring,
                        )
                        _expert_gemm_kn(
                            scr["mid_moe"][...],
                            ed_hbm,
                            w["e_down_s"],
                            ed_buf,
                            ed_s_buf,
                            mi,
                            e_loc,
                            i_moe,
                            h,
                            ek_d,
                            en_d,
                            wd_bytes,
                            sd_bytes,
                            scr["exp_y"],
                            False,
                            g_base_p + t_up_tiles,
                            _pf_ring,
                        )

                        @pl.when(p_i == 0)
                        def _wait_exp_s():
                            pltpu.make_async_copy(
                                w["expert_scale"].at[mi, e_loc],
                                scr["exp_s"].at[exp_s_slot],
                                scr["exps_sem"].at[exp_s_slot],
                            ).wait()

                        y_norm = _rmsnorm_f32(
                            scr["exp_y"][...], scr["exp_s"][exp_s_slot], eps
                        ).astype(BF16)
                        _scatter_compact_y(
                            c_tile,
                            local_slot,
                            mr_col_iota,
                            rc_row_iota,
                            active_i32,
                            y_norm,
                        )
                        return None

                    lax.fori_loop(0, n_passes_exp, _pass_body, None)

                def _run_compact_r5(compact_rows: int) -> None:
                    idx_2d = lax.broadcasted_iota(I32, (mr_e, 1), 0)
                    am_2d = active_mask[:, None]
                    idx8 = lax.broadcasted_iota(I32, (8, 1), 0)
                    idx_rb = lax.broadcasted_iota(I32, (row_chunk, 1), 0)
                    i0 = jnp.min(jnp.where(am_2d, idx_2d, mr_e))
                    ci0 = i0 // row_chunk
                    blk0 = (
                        0
                        if mr_e == row_chunk
                        else pl.multiple_of(ci0 * row_chunk, row_chunk)
                    )
                    sub0 = idx_rb == (i0 % row_chunk)
                    row0_2d = idx_2d == i0
                    tok_w_2d = tok_w_1d[:, None]
                    xw_blk0 = _read_expert_x_chunk(ci0)
                    if compact_rows == 1:
                        x_c = jnp.sum(
                            jnp.where(sub0, xw_blk0.astype(F32), 0.0),
                            axis=0,
                            keepdims=True,
                        ).astype(BF16)
                        i1 = i0
                        blk1 = blk0
                        sub1 = sub0
                        row1_2d = row0_2d
                    else:
                        i1 = jnp.max(jnp.where(am_2d, idx_2d, -1))
                        ci1 = i1 // row_chunk
                        blk1 = (
                            0
                            if mr_e == row_chunk
                            else pl.multiple_of(ci1 * row_chunk, row_chunk)
                        )
                        sub1 = idx_rb == (i1 % row_chunk)
                        row1_2d = idx_2d == i1
                        xw_blk1 = _read_expert_x_chunk(ci1)
                        x0 = jnp.sum(
                            jnp.where(sub0, xw_blk0.astype(F32), 0.0),
                            axis=0,
                            keepdims=True,
                        )
                        x1 = jnp.sum(
                            jnp.where(sub1, xw_blk1.astype(F32), 0.0),
                            axis=0,
                            keepdims=True,
                        )
                        x_c = jnp.concatenate([x0, x1], axis=0).astype(BF16)
                    _expert_gemm_kn(
                        x_c,
                        eu_hbm,
                        w["e_up_s"],
                        eu_buf,
                        eu_s_buf,
                        mi,
                        e_loc,
                        h,
                        i_moe,
                        ek_u,
                        en_u,
                        wu_bytes,
                        su_bytes,
                        scr["mid_moe"],
                        True,
                        g_exp_cur,
                        _pf_ring,
                        use_r5=True,
                    )
                    mid_8 = scr["mid_moe"].at[:8, :][...].astype(F32)
                    m0 = jnp.sum(
                        jnp.where(idx8 == 0, mid_8, 0.0), axis=0, keepdims=True
                    )
                    if compact_rows == 1:
                        mid_c = m0.astype(BF16)
                    else:
                        m1 = jnp.sum(
                            jnp.where(idx8 == 1, mid_8, 0.0), axis=0, keepdims=True
                        )
                        mid_c = jnp.concatenate([m0, m1], axis=0).astype(BF16)
                    _expert_gemm_kn(
                        mid_c,
                        ed_hbm,
                        w["e_down_s"],
                        ed_buf,
                        ed_s_buf,
                        mi,
                        e_loc,
                        i_moe,
                        h,
                        ek_d,
                        en_d,
                        wd_bytes,
                        sd_bytes,
                        scr["exp_y"],
                        False,
                        g_exp_cur + t_up_tiles,
                        _pf_ring,
                        use_r5=True,
                    )
                    pltpu.make_async_copy(
                        w["expert_scale"].at[mi, e_loc],
                        scr["exp_s"].at[exp_s_slot],
                        scr["exps_sem"].at[exp_s_slot],
                    ).wait()
                    y_8 = scr["exp_y"].at[:8, :][...]
                    y0 = jnp.sum(jnp.where(idx8 == 0, y_8, 0.0), axis=0, keepdims=True)
                    if compact_rows == 1:
                        y_norm_0 = _rmsnorm_f32(
                            y0, scr["exp_s"][exp_s_slot], eps
                        ).astype(BF16)
                        w0 = jnp.sum(jnp.where(row0_2d, tok_w_2d, 0.0))
                        if mr_e == row_chunk:
                            scr["routed_acc"][...] = scr["routed_acc"][...] + jnp.where(
                                sub0,
                                y_norm_0.astype(F32) * w0,
                                0.0,
                            )
                        else:
                            scr["routed_acc"].at[pl.ds(blk0, row_chunk)][...] = scr[
                                "routed_acc"
                            ].at[pl.ds(blk0, row_chunk)][...] + jnp.where(
                                sub0,
                                y_norm_0.astype(F32) * w0,
                                0.0,
                            )
                    else:
                        y1 = jnp.sum(
                            jnp.where(idx8 == 1, y_8, 0.0), axis=0, keepdims=True
                        )
                        y_c = jnp.concatenate([y0, y1], axis=0)
                        y_norm_c = _rmsnorm_f32(
                            y_c, scr["exp_s"][exp_s_slot], eps
                        ).astype(BF16)
                        w0 = jnp.sum(jnp.where(row0_2d, tok_w_2d, 0.0))
                        w1 = jnp.sum(jnp.where(row1_2d, tok_w_2d, 0.0))
                        iota2 = lax.broadcasted_iota(I32, (2, 1), 0)
                        y_norm_f = y_norm_c.astype(F32)
                        y0_w = (
                            jnp.sum(
                                jnp.where(iota2 == 0, y_norm_f, 0.0),
                                axis=0,
                                keepdims=True,
                            )
                            * w0
                        )
                        y1_w = (
                            jnp.sum(
                                jnp.where(iota2 == 1, y_norm_f, 0.0),
                                axis=0,
                                keepdims=True,
                            )
                            * w1
                        )
                        if mr_e == row_chunk:
                            scr["routed_acc"][...] = scr["routed_acc"][...] + jnp.where(
                                sub0, y0_w, jnp.where(sub1, y1_w, 0.0)
                            )
                        else:
                            scr["routed_acc"].at[pl.ds(blk0, row_chunk)][...] = scr[
                                "routed_acc"
                            ].at[pl.ds(blk0, row_chunk)][...] + jnp.where(
                                sub0,
                                y0_w,
                                0.0,
                            )
                            scr["routed_acc"].at[pl.ds(blk1, row_chunk)][...] = scr[
                                "routed_acc"
                            ].at[pl.ds(blk1, row_chunk)][...] + jnp.where(
                                sub1,
                                y1_w,
                                0.0,
                            )

                def _run_compact_r5_wide() -> None:
                    wide_rows = 8
                    pref_all, mr_col_iota, rc_row_iota, active_i32 = (
                        _compact_prefix_state()
                    )
                    x_c = _gather_compact_x(
                        wide_rows, pref_all, mr_col_iota, rc_row_iota, active_i32
                    )
                    _expert_gemm_kn(
                        x_c,
                        eu_hbm,
                        w["e_up_s"],
                        eu_buf,
                        eu_s_buf,
                        mi,
                        e_loc,
                        h,
                        i_moe,
                        ek_u,
                        en_u,
                        wu_bytes,
                        su_bytes,
                        scr["mid_moe"],
                        True,
                        g_exp_cur,
                        _pf_ring,
                        use_r5=True,
                        use_r5_swapped=True,
                    )
                    mid_v = (
                        scr["mid_moe"][...]
                        if c_tile == wide_rows
                        else scr["mid_moe"].at[:wide_rows][...]
                    )
                    _expert_gemm_kn(
                        mid_v,
                        ed_hbm,
                        w["e_down_s"],
                        ed_buf,
                        ed_s_buf,
                        mi,
                        e_loc,
                        i_moe,
                        h,
                        ek_d,
                        en_d,
                        wd_bytes,
                        sd_bytes,
                        scr["exp_y"],
                        False,
                        g_exp_cur + t_up_tiles,
                        _pf_ring,
                        use_r5=True,
                        use_r5_swapped=True,
                    )
                    pltpu.make_async_copy(
                        w["expert_scale"].at[mi, e_loc],
                        scr["exp_s"].at[exp_s_slot],
                        scr["exps_sem"].at[exp_s_slot],
                    ).wait()
                    exp_v = (
                        scr["exp_y"][...]
                        if c_tile == wide_rows
                        else scr["exp_y"].at[:wide_rows][...]
                    )
                    y_norm = _rmsnorm_f32(exp_v, scr["exp_s"][exp_s_slot], eps).astype(
                        BF16
                    )
                    _scatter_compact_y(
                        wide_rows,
                        pref_all,
                        mr_col_iota,
                        rc_row_iota,
                        active_i32,
                        y_norm,
                    )

                if is_mxfp4 and expert_body == "r5":
                    if r_tok_e == 1:
                        _run_compact_r5(1)
                    elif r_tok_e == 2:
                        lax.cond(
                            c_act == 1,
                            lambda: _run_compact_r5(1),
                            lambda: _run_compact_r5(2),
                        )
                    elif r_tok_e <= 8:
                        lax.cond(
                            c_act <= 2,
                            lambda: lax.cond(
                                c_act == 1,
                                lambda: _run_compact_r5(1),
                                lambda: _run_compact_r5(2),
                            ),
                            _run_compact_r5_wide,
                        )
                    else:
                        lax.cond(
                            c_act <= 2,
                            lambda: lax.cond(
                                c_act == 1,
                                lambda: _run_compact_r5(1),
                                lambda: _run_compact_r5(2),
                            ),
                            lambda: lax.cond(
                                c_act <= 8,
                                _run_compact_r5_wide,
                                _run_compact_passes,
                            ),
                        )
                else:
                    _run_compact_passes()

                return g_exp_next

            lax.fori_loop(0, n_hits, _hit_expert_step, jnp.int32(0))
            if hits_out_ref is not None:
                hit_rows = lax.broadcasted_iota(I32, (l_moe_pad, 128), 0)
                hits_out_ref[...] = jnp.where(hit_rows == mi, n_hits, hits_out_ref[...])

            # Pack routed_acc + shared_part live rows into ONE collective.
            li_abs = mi + l_dense

            def _on_moe_ar() -> None:
                @pl.when(li_abs + 1 < l_tot)
                def _next_qkv():
                    _prefetch_wqkv(li_abs + 1)

                @pl.when(li_abs + 1 == l_tot)
                def _next_lm():
                    _prefetch_lmw()

            if is_dp_layout and not skip_comm:
                assert dp_idx is not None
                if dp_size > 1:

                    @pl.when(mi > 0)
                    def _wait_prev_z_rs():
                        for d in _zrs_descs():
                            d.wait_send()

                def _zrs_start() -> list[Any]:
                    if dp_size == 1:
                        return []
                    scr["z_rs_recv"][dp_idx] = scr["z_rs_send"][dp_idx]
                    descs = _zrs_descs()
                    for d in descs:
                        d.start()
                    return descs

                def _zrs_finish(descs: list[Any]) -> jax.Array:
                    if dp_size == 1:
                        return scr["z_rs_send"][dp_idx]
                    for d in descs:
                        d.wait_recv()
                    acc_rt = scr["z_rs_recv"][0].astype(F32)
                    for d_i in range(1, dp_size):
                        acc_rt = acc_rt + scr["z_rs_recv"][d_i].astype(F32)
                    return acc_rt.astype(BF16)

                if use_split_sh_rs:
                    ar.reduce_scatter_to_zrs(
                        0,
                        scr["routed_acc"],
                        None,
                        scr["z_rs_send"],
                        dp_size=dp_size,
                        mr=mr,
                        row_chunk=row_chunk,
                        prev_rs_full=(mi > 0),
                        on_r0_start=lambda: _run_sh_down_range(0, n_shd_mid),
                        on_r1_start=(
                            (lambda: _run_sh_down_range(n_shd_mid, n_shd_chunks))
                            if n_shd_mid < n_shd_chunks
                            else None
                        ),
                    )
                    zrs_descs = _zrs_start()
                    sh_loc = ar.reduce_scatter(
                        1,
                        scr["sh_part"][:r_tok],
                        match_slot=0,
                        on_r0_start=_on_moe_ar,
                        out_dtype=BF16,
                    )
                    routed_loc = _zrs_finish(zrs_descs)
                else:
                    # flat (or tp<=1) has no all_gather(0) barrier, so pack
                    # sh_part with routed_acc on slot 0 instead of using slot 1.
                    _run_sh_down_range(0, n_shd_chunks)
                    sh_loc = ar.reduce_scatter_to_zrs(
                        0,
                        scr["routed_acc"],
                        scr["sh_part"],
                        scr["z_rs_send"],
                        dp_size=dp_size,
                        mr=mr,
                        row_chunk=row_chunk,
                        prev_rs_full=(mi > 0),
                        on_r0_start=_on_moe_ar,
                    )
                    assert sh_loc is not None
                    routed_loc = _zrs_finish(_zrs_start())
                comb_sum = ar.all_gather(
                    0,
                    jnp.concatenate([routed_loc[:r_tok], sh_loc[:r_tok]], axis=0),
                    out_dtype=BF16,
                )
            else:
                if is_dp_layout:
                    assert dp_idx is not None
                    _run_sh_down_range(0, n_shd_chunks)

                    def _copy_dp_routed(ci: Any, _: Any) -> None:
                        r0_c = pl.multiple_of(ci * row_chunk, row_chunk)
                        r0_acc = pl.multiple_of(dp_idx * mr + ci * row_chunk, row_chunk)
                        scr["x_work"].at[pl.ds(r0_c, row_chunk)][...] = (
                            scr["routed_acc"]
                            .at[pl.ds(r0_acc, row_chunk)][...]
                            .astype(BF16)
                        )
                        return None

                    lax.fori_loop(0, n_row_chunks, _copy_dp_routed, None)
                else:

                    def _round_routed_to_xwork(ci: Any, _: Any) -> None:
                        r0_c = pl.multiple_of(ci * row_chunk, row_chunk)
                        scr["x_work"].at[pl.ds(r0_c, row_chunk)][...] = (
                            scr["routed_acc"]
                            .at[pl.ds(r0_c, row_chunk)][...]
                            .astype(BF16)
                        )
                        return None

                    lax.fori_loop(0, n_row_chunks, _round_routed_to_xwork, None)

                comb_sum = ar.allreduce(
                    0,
                    jnp.concatenate(
                        [scr["x_work"][:r_tok], scr["sh_part"][:r_tok]], axis=0
                    ),
                    jnp.bool_(False),
                    on_r0_start=_on_moe_ar,
                    out_dtype=BF16,
                )
            scr["x_work"][...] = _pad_live_rows(comb_sum[:r_tok])
            scr["sh_part"][...] = _pad_live_rows(comb_sum[r_tok : 2 * r_tok])
            _apply_moe_post_ar_residual(
                scr["x_work"],
                scr["sh_part"],
                sm_slot[_S_SH_OUT_NORM],
                sm_slot[_S_POST_FFN_NORM],
                sm_slot[_S_FFN_B],
                sm_slot[_S_FFN_R],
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
            _run_attention(
                li,
                slot,
                cfg.is_local_layer(li),
                jnp.bool_(li == 0),
                lambda li=li: _prefetch_dense_up(li),
            )
            _run_dense_ffn(
                li,
                slot,
                (lambda li=li: _prefetch_wqkv(li + 1))
                if (li + 1 < l_tot)
                else _prefetch_lmw,
            )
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
            prev_s1_rs_only = (li > l_dense) if use_split_sh_rs else False

            def _on_att_ar() -> None:
                _prefetch_moe_entry(li - l_dense, slot)

            jax.lax.cond(
                is_gl,
                lambda: _run_attention(
                    li, slot, False, first_att, _on_att_ar, prev_s1_rs_only
                ),
                lambda: _run_attention(
                    li, slot, True, first_att, _on_att_ar, prev_s1_rs_only
                ),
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

        if is_dp_layout and l_moe > 0 and dp_size > 1 and not skip_comm:
            for d in _zg_x_descs():
                d.wait_send()
            if use_half_zg:
                for d in _zg_d2d_descs():
                    d.wait_send()
            for d in _zg_tk_descs():
                d.wait_send()
            for d in _zrs_descs():
                d.wait_send()
        ar.drain_sends(
            rs_full_slots={0}
            if (is_dp_layout and l_moe > 0 and not skip_comm and tp > 1)
            else None,
            rs_only_slots={1} if use_split_sh_rs else None,
        )

        # Final RMSNorm + LM Head + greedy argmax across vocab shards.
        pltpu.make_async_copy(w["fnorm"], scr["fnorm_b"], scr["fn_sem"].at[3]).wait()
        _rmsnorm_to_ref(scr["stream"], scr["fnorm_b"][...], scr["x_work"])
        if return_hidden:
            hidden_out_ref[...] = scr["x_work"][...]
        else:
            hidden_out_ref[...] = jnp.zeros((8, 128), BF16)

        n_lm_chunks = v_r // cn_lm
        k_lm_chunks = h // ck_lm
        n_lm_total = n_lm_chunks * k_lm_chunks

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
                    lm_w_ref.at[s],
                    scr["lm_sem"].at[s],
                ).wait()
                acc_lm = acc_lm + jnp.dot(
                    scr["x_work"].at[:, pl.ds(kc * ck_lm, ck_lm)][...],
                    lm_w_ref[s],
                    preferred_element_type=F32,
                )
                nxt = lm_step + 2
                if nxt < n_lm_total:
                    n_nc = nxt // k_lm_chunks
                    n_kc = nxt % k_lm_chunks
                    pltpu.make_async_copy(
                        w["lmw"].at[
                            pl.ds(n_kc * ck_lm, ck_lm), pl.ds(n_nc * cn_lm, cn_lm)
                        ],
                        lm_w_ref.at[s],
                        scr["lm_sem"].at[s],
                    ).start()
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
        if tp > 1 and not skip_comm:
            scr["pairs"][me] = scr["pairbuf"][...]
            descs = [
                pltpu.make_async_remote_copy(
                    src_ref=scr["pairbuf"],
                    dst_ref=scr["pairs"].at[me],
                    send_sem=scr["lm_ssem"].at[off - 1],
                    recv_sem=scr["lm_rsem"].at[off - 1],
                    device_id=_dev_id(me ^ off),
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
        else:
            next_tok_out[...] = (me * v_r + loc_idx[:, 0]).astype(I32)

    def _scatter_kv_body(*s_args: Any) -> None:
        ctrl_ref = s_args[0]
        pt_ref = s_args[1]
        pt_gl_ref = s_args[2] if two_page_tables else s_args[1]
        meta_idx = 1 + n_pt
        pt_off_ref = s_args[meta_idx] if use_pt_groups else None
        kv_pool_ref = (
            s_args[meta_idx + (1 if use_pt_groups else 0)] if per_layer_kv else None
        )
        kv_base = 1 + n_pt + pt_extra
        kv_new_ref = s_args[kv_base]
        kv_in_refs = s_args[kv_base + 1 : kv_base + 1 + n_kv]
        kv_out_refs = s_args[kv_base + 1 + n_kv : kv_base + 1 + 2 * n_kv]
        kv_buf, kv_sem, wr_sem = s_args[kv_base + 1 + 2 * n_kv :]
        del kv_in_refs
        max_swa_pages = pt_ref.shape[1]
        max_gl_pages = pt_gl_ref.shape[1]
        max_swa_rows = pt_ref.shape[0]
        max_gl_rows = pt_gl_ref.shape[0]

        def _count_req(b: Any, acc: Any) -> Any:
            r0 = b * T
            still = ctrl_ref[1, r0] >= 0
            nv = jnp.where(still, jnp.int32(1), jnp.int32(0))
            for t in range(1, T):
                ok = still & (ctrl_ref[1, r0 + t] >= 0)
                nv = jnp.where(ok, jnp.int32(t + 1), nv)
                still = ok
            return acc + nv

        total_wr_rows = lax.fori_loop(0, max_reqs, _count_req, jnp.int32(0))
        if not interpret:
            if per_layer_kv:
                kv_out_flats = [r.reshape(-1, 1, 4, hd) for r in kv_out_refs]
                flat_out_dummy = kv_out_flats[0].at[pl.ds(0, total_wr_rows)]
                kv_out_flat = None
            else:
                kv_out_flat = kv_out_refs[0].reshape(l_tot, -1, 1, 4, hd)
                kv_out_flats = []
                flat_out_dummy = kv_out_flat.at[0, pl.ds(0, total_wr_rows)]
        else:
            kv_out_flat = None
            kv_out_flats = []
            flat_out_dummy = None

        def _scatter_layer(li: Any, _: Any) -> None:
            s = li % 2
            nxt = 1 - s
            pltpu.make_async_copy(kv_new_ref.at[li], kv_buf.at[s], kv_sem.at[s]).wait()
            if not interpret:

                @pl.when(li >= 1)
                def _wait_prev_wr():
                    pltpu.make_async_copy(
                        kv_buf.at[nxt, pl.ds(0, total_wr_rows)],
                        flat_out_dummy,
                        wr_sem.at[nxt],
                    ).wait()

            @pl.when(li + 1 < l_tot)
            def _prefetch_next_kv():
                pltpu.make_async_copy(
                    kv_new_ref.at[li + 1], kv_buf.at[nxt], kv_sem.at[nxt]
                ).start()

            is_local = lax.rem(li + 1, global_every) != 0
            pt_row_base = pt_off_ref[li] if pt_off_ref is not None else jnp.int32(0)
            flat_kv_l = (
                None
                if per_layer_kv
                else (
                    kv_out_flat.at[li]
                    if kv_out_flat is not None
                    else kv_out_refs[0].at[0, li]
                )
            )

            def _wr_segment(pt_w: Any, off: Any, sz: Any, src_off: Any) -> None:
                src_vmem = kv_buf.at[s, pl.ds(src_off, sz)]
                if not per_layer_kv:
                    assert flat_kv_l is not None
                    dst = (
                        flat_kv_l.at[pt_w, pl.ds(off, sz)]
                        if interpret
                        else flat_kv_l.at[pl.ds(pt_w * page_size + off, sz)]
                    )
                    op = pltpu.make_async_copy(src_vmem, dst, wr_sem.at[s])
                    op.start()
                    if interpret:
                        op.wait()
                elif interpret:
                    pool_idx = kv_pool_ref[li] if kv_pool_ref is not None else li
                    bswitch(
                        pool_idx,
                        [
                            functools.partial(
                                _kv_wr_sub_dma,
                                kv_out_refs[p],
                                pt_w,
                                off,
                                sz,
                                src_vmem,
                                wr_sem.at[s],
                                interpret_wait=True,
                            )
                            for p in range(n_kv)
                        ],
                    )
                else:
                    row_start = pt_w * page_size + off
                    pool_idx = kv_pool_ref[li] if kv_pool_ref is not None else li
                    bswitch(
                        pool_idx,
                        [
                            functools.partial(
                                _kv_wr_sub_dma,
                                kv_out_flats[p],
                                pt_w,
                                row_start,
                                sz,
                                src_vmem,
                                wr_sem.at[s],
                                interpret_wait=False,
                            )
                            for p in range(n_kv)
                        ],
                    )

            def _scatter_req(b: Any, _: Any) -> None:
                r0 = b * T
                p0 = ctrl_ref[1, r0]

                @pl.when(p0 >= 0)
                def _write_req() -> None:
                    still = p0 >= 0
                    n_valid = jnp.where(still, jnp.int32(1), jnp.int32(0))
                    for t in range(1, T):
                        ok = still & (ctrl_ref[1, r0 + t] >= 0)
                        n_valid = jnp.where(ok, jnp.int32(t + 1), n_valid)
                        still = ok

                    off0 = p0 % page_size
                    sz0 = jnp.minimum(page_size - off0, n_valid)
                    sz1 = n_valid - sz0
                    pg0 = p0 // page_size
                    pt_b = (pt_row_base + b) if use_pt_groups else b
                    if two_page_tables:
                        swa_pg0 = lax.rem(pg0, max_swa_pages)
                        swa_pg1 = lax.rem(pg0 + 1, max_swa_pages)
                        gl_pg0 = jnp.clip(pg0, 0, max_gl_pages - 1)
                        gl_pg1 = jnp.clip(pg0 + 1, 0, max_gl_pages - 1)
                        swa_r = (
                            jnp.minimum(pt_b, max_swa_rows - 1)
                            if use_pt_groups
                            else pt_b
                        )
                        gl_r = (
                            jnp.minimum(pt_b, max_gl_rows - 1)
                            if use_pt_groups
                            else pt_b
                        )
                        pt_w0 = jnp.where(
                            is_local, pt_ref[swa_r, swa_pg0], pt_gl_ref[gl_r, gl_pg0]
                        )
                        pt_w1 = jnp.where(
                            is_local, pt_ref[swa_r, swa_pg1], pt_gl_ref[gl_r, gl_pg1]
                        )
                    else:
                        pg0_clip = jnp.clip(pg0, 0, max_swa_pages - 1)
                        pg1_clip = jnp.clip(pg0 + 1, 0, max_swa_pages - 1)
                        pt_w0 = pt_ref[pt_b, pg0_clip]
                        pt_w1 = pt_ref[pt_b, pg1_clip]

                    @pl.when(sz0 > 0)
                    def _wr0():
                        _wr_segment(pt_w0, off0, sz0, r0)

                    @pl.when(sz1 > 0)
                    def _wr1():
                        _wr_segment(pt_w1, 0, sz1, r0 + sz0)

            lax.fori_loop(0, max_reqs, _scatter_req, None)

        @pl.when(total_wr_rows > 0)
        def _run_scatter():
            pltpu.make_async_copy(kv_new_ref.at[0], kv_buf.at[0], kv_sem.at[0]).start()
            lax.fori_loop(0, l_tot, _scatter_layer, None)
            if not interpret:
                last_s = (l_tot - 1) % 2
                pltpu.make_async_copy(
                    kv_buf.at[last_s, pl.ds(0, total_wr_rows)],
                    flat_out_dummy,
                    wr_sem.at[last_s],
                ).wait()

    in_specs_pallas = [pl.BlockSpec(memory_space=pltpu.SMEM)] * (
        1 + n_pt + pt_extra
    ) + [pl.BlockSpec(memory_space=pltpu.HBM)] * (len(_WT_KEYS) + n_kv)
    out_specs_pallas = [
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM if return_logits else pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.VMEM),
    ]
    out_shapes_pallas: list[Any] = [
        jax.ShapeDtypeStruct((mr,), I32),
        jax.ShapeDtypeStruct((l_tot, mr, 1, 4, hd), FP8),
        jax.ShapeDtypeStruct((n_aux_out, mr, h), F32),
        jax.ShapeDtypeStruct(logits_out_shape, F32),
        jax.ShapeDtypeStruct(hidden_out_shape, BF16),
    ]
    if return_expert_hits:
        out_specs_pallas.append(pl.BlockSpec(memory_space=pltpu.VMEM))
        out_shapes_pallas.append(jax.ShapeDtypeStruct((l_moe_pad, 128), I32))
    out_shape_tuple = tuple(out_shapes_pallas)
    scatter_in_specs = [pl.BlockSpec(memory_space=pltpu.SMEM)] * (
        1 + n_pt + pt_extra
    ) + [pl.BlockSpec(memory_space=pltpu.HBM)] * (1 + n_kv)
    scatter_out_specs: Any = (
        [pl.BlockSpec(memory_space=pltpu.HBM)] * n_kv
        if per_layer_kv
        else pl.BlockSpec(memory_space=pltpu.HBM)
    )
    scatter_scr_specs = [
        pltpu.VMEM((2, mr, 1, 4, hd), FP8),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]

    def _run_step_rank(
        ctrl: jax.Array,
        pt_swa: jax.Array,
        pt_gl: jax.Array,
        weights: Mapping[str, jax.Array],
        kv_caches: Any,
    ) -> tuple[Any, ...]:
        w_list = [weights[k][0] for k in _WT_KEYS]
        ctrl_l = ctrl[0] if ctrl.ndim == 3 else ctrl
        pt_swa_l = pt_swa[0] if pt_swa.ndim == 3 else pt_swa
        pt_gl_l = pt_gl[0] if pt_gl.ndim == 3 else pt_gl
        if two_page_tables:
            expected_swa_rows = n_swa_pt_groups * max_reqs
            expected_gl_rows = n_gl_pt_groups * max_reqs
            if pt_swa_l.ndim != 2 or pt_swa_l.shape[0] != expected_swa_rows:
                raise ValueError(
                    f"Expected SWA page_table shape ({expected_swa_rows}, swa_pages), "
                    f"got {pt_swa_l.shape}"
                )
            if pt_gl_l.ndim != 2 or pt_gl_l.shape[0] != expected_gl_rows:
                raise ValueError(
                    f"Expected global page_table shape ({expected_gl_rows}, gl_pages), "
                    f"got {pt_gl_l.shape}"
                )
            min_swa_w = _min_swa_page_table_width(swa, T, page_size)
            if pt_swa_l.shape[1] < min(pt_gl_l.shape[1], min_swa_w):
                raise ValueError(
                    f"SWA page_table width {pt_swa_l.shape[1]} < minimum "
                    f"{min(pt_gl_l.shape[1], min_swa_w)} for swa={swa}, T={T}, "
                    f"page_size={page_size}"
                )
            pt_args: tuple[jax.Array, ...] = (pt_swa_l, pt_gl_l)
        elif use_pt_groups:
            expected_rows = n_pt_groups * max_reqs
            if pt_swa_l.ndim != 2 or pt_swa_l.shape[0] != expected_rows:
                raise ValueError(
                    f"Expected layer_pt_group page_table shape "
                    f"({expected_rows}, max_pages), got {pt_swa_l.shape}"
                )
            pt_args = (pt_swa_l,)
        else:
            pt_args = (pt_swa_l,)
        pt_off_args: tuple[jax.Array, ...] = (
            (jnp.asarray(pt_row_offsets, I32),) if use_pt_groups else ()
        )
        pt_meta_main: tuple[jax.Array, ...] = pt_off_args + (
            (jnp.asarray(layer_kv_slots if l_tot > 0 else (0,), I32),)
            if per_layer_kv
            else ()
        )
        pt_meta_scatter: tuple[jax.Array, ...] = pt_off_args + (
            (jnp.asarray(layer_pool if l_tot > 0 else (0,), I32),)
            if per_layer_kv
            else ()
        )
        kv_tuple = tuple(kv_caches) if per_layer_kv else (kv_caches,)
        if len(kv_tuple) != n_kv:
            raise ValueError(f"Expected {n_kv} KV tensors, got {len(kv_tuple)}")

        call = pl.pallas_call(
            kernel_body,
            out_shape=out_shape_tuple,
            in_specs=in_specs_pallas,
            out_specs=out_specs_pallas,
            scratch_shapes=scr_specs,
            compiler_params=pltpu.CompilerParams(
                collective_id=0 if (ep > 1 and not skip_comm) else None,
                vmem_limit_bytes=vmem_limit_mib * 1024**2,
                disable_bounds_checks=True,
                shape_invariant_numerics=True,
            ),
            interpret=interpret,
            name="ergo_decode_megakernel",
        )
        call_res = call(ctrl_l, *pt_args, *pt_meta_main, *w_list, *kv_tuple)
        tok, kv_new_all, aux_out, lg, hid = call_res[:5]
        scatter_out_shape: Any = (
            tuple(jax.ShapeDtypeStruct(kv.shape, kv.dtype) for kv in kv_tuple)
            if per_layer_kv
            else jax.ShapeDtypeStruct(kv_caches.shape, kv_caches.dtype)
        )
        scatter_call = pl.pallas_call(
            _scatter_kv_body,
            out_shape=scatter_out_shape,
            in_specs=scatter_in_specs,
            out_specs=scatter_out_specs,
            input_output_aliases={2 + n_pt + pt_extra + li: li for li in range(n_kv)},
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
        kv_updated = scatter_call(
            ctrl_l, *pt_args, *pt_meta_scatter, kv_new_all, *kv_tuple
        )
        out_items: list[Any] = [tok[None], kv_updated, aux_out[None], lg[None]]
        if return_hidden:
            out_items.append(hid[None])
        if return_expert_hits:
            hits_vmem = call_res[5]
            out_items.append(hits_vmem[None, :l_moe, 0])
        return tuple(out_items)

    if is_dp_layout:
        kv_shard_spec: Any = (
            tuple([P("dp", None, "tp", None, None)] * n_kv)
            if per_layer_kv
            else P(("dp", "tp"))
        )
        ctrl_pt_spec: Any = P("dp")
        w_shard_spec = {
            k: P(("dp", "tp")) if k in _EXPERT_WT_KEYS else P("tp") for k in _WT_KEYS
        }
        scalar_out_spec: Any = P(("dp", "tp"))
    else:
        kv_shard_spec = (
            tuple([P(None, None, "tp", None, None)] * n_kv) if per_layer_kv else P("tp")
        )
        ctrl_pt_spec = P()
        w_shard_spec = {k: P("tp") for k in _WT_KEYS}
        scalar_out_spec = P("tp")

    out_shard_items: list[Any] = [
        scalar_out_spec,
        kv_shard_spec,
        scalar_out_spec,
        scalar_out_spec,
    ]
    if return_hidden:
        out_shard_items.append(scalar_out_spec)
    if return_expert_hits:
        out_shard_items.append(scalar_out_spec)
    out_shard_specs: tuple[Any, ...] = tuple(out_shard_items)

    if two_page_tables:

        def _run_per_rank(
            ctrl: jax.Array,
            pt_swa: jax.Array,
            pt_gl: jax.Array,
            weights: Mapping[str, jax.Array],
            kv_caches: Any,
        ) -> tuple[Any, ...]:
            return _run_step_rank(ctrl, pt_swa, pt_gl, weights, kv_caches)

        in_shard_specs: tuple[Any, ...] = (
            ctrl_pt_spec,
            ctrl_pt_spec,
            ctrl_pt_spec,
            w_shard_spec,
            kv_shard_spec,
        )
        donate_idx = 4
    else:

        def _run_per_rank(  # type: ignore[misc]
            ctrl: jax.Array,
            page_table: jax.Array,
            weights: Mapping[str, jax.Array],
            kv_caches: Any,
        ) -> tuple[Any, ...]:
            return _run_step_rank(ctrl, page_table, page_table, weights, kv_caches)

        in_shard_specs = (
            ctrl_pt_spec,
            ctrl_pt_spec,
            w_shard_spec,
            kv_shard_spec,
        )
        donate_idx = 3
    step_sharded = jax.shard_map(
        _run_per_rank,
        mesh=mesh,
        in_specs=in_shard_specs,
        out_specs=out_shard_specs,
        check_vma=False,
    )
    return jax.jit(step_sharded, donate_argnums=(donate_idx,))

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
"""vLLM MonoProgram adapter for the Ergo decode/verify megakernel."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from typing import Any

import jax
import numpy as np
import torch
import torch.nn.functional as F
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.ergo_megakernel import (
    ErgoMegakernelConfig,
    make_ergo_decode_step,
    swa_page_table_width,
)
from vllm_torchtpu.kernels.ergo_megakernel.kernel import _EXPERT_WT_KEYS, _WT_KEYS
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.megakernel.adapter.backbone import find_backbone
from vllm_torchtpu.megakernel.adapter.driver import MeshDecline
from vllm_torchtpu.megakernel.adapter.jax_bridge import build_jax_step_op
from vllm_torchtpu.megakernel.core.ops import round_up
from vllm_torchtpu.megakernel.core.runtime.contract import (
    Bucket,
    Decline,
    EligibilityResult,
    LayoutDecline,
    RunnerShape,
    StepDecision,
    StepFn,
    WarmupCase,
)

from .weights import (
    extract_ergo_torch_weights_from_model,
    load_ergo_rank_torch_weights,
)

logger = init_logger(__name__)

_DEFAULT_T = 4
_DEFAULT_MAX_REQS = (1, 4)
_DEFAULT_DP4_MAX_REQS = (1, 4, 8)
_DEFAULT_PAGE_SIZE = 128


def _default_dp4_max_reqs(t_tok: int) -> tuple[int, ...]:
    """Return DP4 `max_reqs` buckets keeping `mr = round_up(max_reqs * t_tok, 8)`
    in the `<= 62 MiB` VMEM-safe `{8, 16, 32, 40}` ladder for `t_tok > 4`
    (`mr=24` overflows 62 MiB scoped VMEM under `per_layer_kv=True`)."""
    if t_tok <= _DEFAULT_T:
        return _DEFAULT_DP4_MAX_REQS
    buckets = {1, max(1, 16 // t_tok), max(1, 40 // t_tok)}
    if t_tok == 6:
        # Preserve the mr=32 step (5 reqs/DP rank) between 2 (mr=16) and 6 (mr=40)
        # so c=16 with DP skew does not jump straight to mr=40.
        buckets.add(32 // t_tok)
    return tuple(sorted(buckets))


def _verify_dp4_mesh_topology(mesh: Any, dp_size: int, tp_size: int) -> None:
    """Assert v7x physical 2x2x4 torus invariants for rank-ordered `("dp", "tp")`:
    identical Z within each DP host, intra-chip `me^1` pairs, and matching `(x,y,core)`
    across all DP hosts for every `tp_rank`. Raises `MeshDecline` on mismatch."""
    try:
        from torch_tpu._internal.distributed import tpu_distributed

        attrs = tpu_distributed.global_device_attributes()
    except Exception as exc:
        raise MeshDecline(
            EligibilityResult(
                False,
                "pallas_mesh_unavailable",
                f"Ergo DP4 could not read TPU device attributes: {exc}",
            )
        ) from exc
    if not attrs:
        raise MeshDecline(
            EligibilityResult(
                False,
                "pallas_mesh_unavailable",
                "Ergo DP4 got empty TPU global_device_attributes()",
            )
        )
    by_id = {int(a.id): a for a in attrs}
    devs = np.asarray(mesh.devices)
    if devs.shape != (dp_size, tp_size):
        raise MeshDecline(
            EligibilityResult(
                False,
                "pallas_mesh_mismatch",
                f"Ergo DP4 mesh shape ({dp_size}, {tp_size}) != {devs.shape}",
            )
        )
    try:
        info = []
        for d_idx in range(dp_size):
            row = []
            for t_idx in range(tp_size):
                attr = by_id[int(devs[d_idx, t_idx].id)]
                coords = tuple(int(c) for c in (getattr(attr, "coords", None) or ()))
                core = (
                    int(attr.core_on_chip)
                    if getattr(attr, "core_on_chip", None) is not None
                    else 0
                )
                row.append((coords, core))
            info.append(row)
    except KeyError as exc:
        raise MeshDecline(
            EligibilityResult(
                False,
                "pallas_mesh_mismatch",
                f"Ergo DP4 device id {exc} missing from device attributes",
            )
        ) from exc

    for d_idx in range(dp_size):
        z_vals = {c[2] if len(c) > 2 else 0 for c, _ in info[d_idx]}
        if len(z_vals) != 1:
            raise MeshDecline(
                EligibilityResult(
                    False,
                    "pallas_mesh_mismatch",
                    f"Ergo DP4 dp_rank={d_idx} spans multiple z {sorted(z_vals)}",
                )
            )
        for t_idx in range(tp_size):
            c_a, core_a = info[d_idx][t_idx]
            c_b, core_b = info[d_idx][t_idx ^ 1]
            if c_a[:3] != c_b[:3] or core_a == core_b:
                raise MeshDecline(
                    EligibilityResult(
                        False,
                        "pallas_mesh_mismatch",
                        f"Ergo DP4 dp_rank={d_idx} tp_rank={t_idx} and {t_idx ^ 1} "
                        f"are not intra-chip pairs: {(c_a, core_a)} vs {(c_b, core_b)}",
                    )
                )
    for t_idx in range(tp_size):
        ref_xyc = (info[0][t_idx][0][:2], info[0][t_idx][1])
        for d_idx in range(1, dp_size):
            cur_xyc = (info[d_idx][t_idx][0][:2], info[d_idx][t_idx][1])
            if cur_xyc != ref_xyc:
                raise MeshDecline(
                    EligibilityResult(
                        False,
                        "pallas_mesh_mismatch",
                        f"Ergo DP4 tp_rank={t_idx} misaligned across dp_rank 0 vs "
                        f"{d_idx}: {ref_xyc} vs {cur_xyc}",
                    )
                )


def _normalize_device(dev: Any) -> tuple[str, int]:
    """Return `(type, index)` with `index=None` normalized to `0`."""
    dev_type = str(getattr(dev, "type", "") or dev)
    idx = getattr(dev, "index", None)
    return dev_type, 0 if idx is None else int(idx)


def _has_safetensors_dir(path: Any) -> bool:
    """Return True iff `path` has local single or indexed `.safetensors` shards."""
    if not isinstance(path, (str, os.PathLike)):
        return False
    p = os.fspath(path)
    if not os.path.isdir(p):
        return False
    idx_path = os.path.join(p, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        try:
            with open(idx_path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        weight_map = data.get("weight_map") if isinstance(data, Mapping) else None
        if not isinstance(weight_map, Mapping) or not weight_map:
            return False
        return all(
            isinstance(name, str)
            and bool(name)
            and os.path.isfile(os.path.join(p, name))
            for name in set(weight_map.values())
        )
    return os.path.isfile(os.path.join(p, "model.safetensors"))


def _has_backbone(model: Any) -> bool:
    if model is None:
        return False
    try:
        find_backbone(model)
        return True
    except ValueError:
        return False


def _aux_layers_of(model: Any) -> tuple[int, ...]:
    if model is None:
        return ()
    try:
        bb = find_backbone(model)
    except ValueError:
        return ()
    raw = getattr(bb, "aux_hidden_state_layers", ())
    return tuple(int(x) for x in raw) if raw else ()


def _parse_int_tuple(val: Any, default: tuple[int, ...]) -> tuple[int, ...]:
    if val is None:
        return default
    if isinstance(val, str):
        items = [int(x.strip()) for x in val.split(",") if x.strip()]
    elif isinstance(val, int):
        items = [int(val)]
    else:
        items = [int(x) for x in val]
    out = tuple(sorted(set(items)))
    if not out or any(x <= 0 for x in out):
        raise ValueError(
            f"Expected positive integers for buckets/max_reqs, got {val!r}"
        )
    return out


def _resolve_quantization(hf_cfg: Any, model_cfg: Any) -> str | None:
    quant = getattr(model_cfg, "quantization", None)
    if quant is not None:
        return str(quant)
    q_cfg = getattr(hf_cfg, "quantization_config", None)
    if isinstance(q_cfg, Mapping):
        qm = q_cfg.get("quant_method")
        return str(qm) if qm is not None else None
    if q_cfg is not None:
        qm = getattr(q_cfg, "quant_method", None)
        return str(qm) if qm is not None else None
    return None


def _build_ergo_config(
    hf_cfg: Any, model_cfg: Any, aux_layers: tuple[int, ...]
) -> ErgoMegakernelConfig | Decline:
    required = (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "local_attention_window",
        "global_attention_every_n_layers",
        "num_dense_blocks",
        "first_dense_intermediate_size",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_intermediate_size",
    )
    missing = [k for k in required if not hasattr(hf_cfg, k)]
    if missing:
        return Decline(
            "ergo_unsupported_config",
            f"Ergo megakernel: hf_config missing fields {missing}",
        )
    if getattr(hf_cfg, "tie_word_embeddings", False):
        return Decline(
            "ergo_unsupported_config",
            "Ergo megakernel requires untied word embeddings",
        )
    routing = getattr(hf_cfg, "moe_routing_method", "sigmoid_topk")
    if routing != "sigmoid_topk":
        return Decline(
            "ergo_unsupported_config",
            f"Ergo megakernel requires moe_routing_method='sigmoid_topk', "
            f"got {routing!r}",
        )
    if not getattr(hf_cfg, "moe_expert_output_rms_norm", True) or getattr(
        hf_cfg, "moe_latent_size", 0
    ):
        return Decline(
            "ergo_unsupported_config",
            "Ergo megakernel requires moe_expert_output_rms_norm=True "
            "and moe_latent_size=0",
        )
    quant = _resolve_quantization(hf_cfg, model_cfg)
    if quant not in (None, "mxfp4"):
        return Decline(
            "ergo_unsupported_config",
            f"Ergo megakernel supports MXFP4 or unquantized only, got {quant!r}",
        )
    num_layers = int(hf_cfg.num_hidden_layers)
    num_dense = int(hf_cfg.num_dense_blocks)
    if num_layers <= num_dense:
        return Decline(
            "ergo_unsupported_config",
            f"Ergo megakernel requires MoE layers "
            f"(layers={num_layers}, dense={num_dense})",
        )
    return ErgoMegakernelConfig(
        vocab_size=int(hf_cfg.vocab_size),
        hidden_size=int(hf_cfg.hidden_size),
        num_hidden_layers=num_layers,
        num_attention_heads=int(hf_cfg.num_attention_heads),
        num_key_value_heads=int(hf_cfg.num_key_value_heads),
        head_dim=int(hf_cfg.head_dim),
        global_attention_every_n_layers=int(hf_cfg.global_attention_every_n_layers),
        local_attention_window=int(hf_cfg.local_attention_window),
        global_attention_scale=getattr(hf_cfg, "global_attention_scale", None),
        rope_theta=float(getattr(hf_cfg, "rope_theta", 1_000_000.0)),
        rms_norm_eps=float(getattr(hf_cfg, "rms_norm_eps", 1e-12)),
        num_dense_blocks=num_dense,
        first_dense_intermediate_size=int(hf_cfg.first_dense_intermediate_size),
        num_experts=int(hf_cfg.num_experts),
        num_experts_per_tok=int(hf_cfg.num_experts_per_tok),
        moe_intermediate_size=int(hf_cfg.moe_intermediate_size),
        shared_intermediate_size=int(hf_cfg.shared_intermediate_size),
        moe_routed_scaling_factor=float(
            getattr(hf_cfg, "moe_routed_scaling_factor", math.sqrt(8.0))
        ),
        quantization=quant,
        aux_layers=aux_layers,
    )


def _unwrap_kv_tensor(kv_cache: Any) -> Any:
    if isinstance(kv_cache, (list, tuple)):
        return kv_cache[0] if len(kv_cache) == 1 else None
    return kv_cache


def _pad_or_slice_1d(t: torch.Tensor, target_len: int) -> torch.Tensor:
    n = int(t.shape[0])
    if n == target_len:
        return t
    if n > target_len:
        return t[:target_len]
    return F.pad(t, (0, target_len - n))


def _resolve_block_table_2d(md: Any, default_seqs: int) -> torch.Tensor | None:
    bt = getattr(md, "block_tables", None)
    if bt is None:
        return None
    if bt.ndim == 1:
        seq_lens = getattr(md, "seq_lens", None)
        num_seqs = int(seq_lens.shape[0]) if seq_lens is not None else default_seqs
        if num_seqs <= 0 or bt.numel() % num_seqs != 0:
            raise ValueError(
                f"Cannot reshape 1D block_tables of shape {tuple(bt.shape)} "
                f"by num_seqs={num_seqs}"
            )
        return bt.reshape(num_seqs, bt.numel() // num_seqs)
    return bt


def _format_group_block_tables(
    attn_md: Mapping[str, Any],
    rep_layers: Sequence[str],
    max_reqs: int,
    max_pages: int,
    device: torch.device,
    *,
    num_reqs: int,
) -> torch.Tensor:
    g_count = len(rep_layers)
    slices: list[torch.Tensor] = []
    widths: set[int] = set()
    rows_set: set[int] = set()
    for rep in rep_layers:
        bt_2d = _resolve_block_table_2d(attn_md[rep], max_reqs)
        if bt_2d is None:
            slices.append(
                torch.zeros((max_reqs, max_pages), dtype=torch.int32, device=device)
            )
            widths.add(max_pages)
            rows_set.add(max_reqs)
            continue
        r, c = int(bt_2d.shape[0]), int(bt_2d.shape[1])
        if r < num_reqs:
            raise ValueError(f"block_tables has {r} rows, need at least {num_reqs}")
        if c > max_pages:
            raise ValueError(
                f"block_tables width {c} exceeds max_pages_per_seq={max_pages}"
            )
        # Slice to the bucketed `r_use = min(r, max_reqs)` rather than dynamic
        # `num_reqs` so TPU eager mode compiles only per bucket shape; rows >= num_reqs
        # are masked by `valid_mask` -> `ctrl_pos = -1`.
        r_use = min(r, max_reqs)
        bt_slice = bt_2d if r == r_use else bt_2d[:r_use, :]
        if bt_slice.dtype != torch.int32:
            bt_slice = bt_slice.to(dtype=torch.int32)
        slices.append(bt_slice)
        widths.add(c)
        rows_set.add(r_use)

    if len(widths) == 1 and len(rows_set) == 1:
        w = next(iter(widths))
        r_u = next(iter(rows_set))
        stacked = torch.stack(slices, dim=0)
        if r_u < max_reqs or w < max_pages:
            stacked = F.pad(stacked, (0, max_pages - w, 0, max_reqs - r_u))
        return stacked.reshape(g_count * max_reqs, max_pages)

    padded = [
        F.pad(
            s,
            (0, max_pages - int(s.shape[1]), 0, max_reqs - int(s.shape[0])),
        )
        if (int(s.shape[0]) < max_reqs or int(s.shape[1]) < max_pages)
        else s
        for s in slices
    ]
    return torch.cat(padded, dim=0)


def _format_swa_group_block_tables(
    attn_md: Mapping[str, Any],
    rep_layers: Sequence[str],
    max_reqs: int,
    max_swa_pages: int,
    max_gl_pages: int,
    page_size: int,
    swa_window: int,
    p0_vec: torch.Tensor,
    device: torch.device,
    *,
    num_reqs: int,
) -> torch.Tensor:
    """Gather ring-modulo SWA windows of width `max_swa_pages` from
    wide `block_tables`."""
    start_pg = torch.clamp(p0_vec - (swa_window - 1), min=0) // page_size
    cols = torch.arange(max_swa_pages, dtype=torch.int32, device=device)
    offset = torch.remainder(cols[None, :] - start_pg[:, None], max_swa_pages)
    logical_pg_full = start_pg[:, None] + offset

    slices: list[torch.Tensor] = []
    for rep in rep_layers:
        bt_2d = _resolve_block_table_2d(attn_md[rep], max_reqs)
        if bt_2d is None:
            slices.append(
                torch.zeros((max_reqs, max_swa_pages), dtype=torch.int32, device=device)
            )
            continue
        r, c = int(bt_2d.shape[0]), int(bt_2d.shape[1])
        if r < num_reqs:
            raise ValueError(f"block_tables has {r} rows, need at least {num_reqs}")
        if c > max_gl_pages:
            raise ValueError(
                f"block_tables width {c} exceeds max_pages_per_seq={max_gl_pages}"
            )
        if c == 0:
            slices.append(
                torch.zeros((max_reqs, max_swa_pages), dtype=torch.int32, device=device)
            )
            continue
        r_use = min(r, max_reqs)
        bt_slice = bt_2d if r == r_use else bt_2d[:r_use, :]
        if bt_slice.dtype != torch.int32:
            bt_slice = bt_slice.to(dtype=torch.int32)
        gather_idx = torch.clamp(logical_pg_full[:r_use, :], min=0, max=c - 1).to(
            torch.int64
        )
        gathered = torch.gather(bt_slice, 1, gather_idx)
        if r_use < max_reqs:
            gathered = F.pad(gathered, (0, 0, 0, max_reqs - r_use))
        slices.append(gathered)
    return slices[0] if len(slices) == 1 else torch.cat(slices, dim=0)


def _resolve_target_pt_groups(
    runner: Any,
    layer_names: Sequence[str],
    swa_names: Sequence[str],
    gl_names: Sequence[str],
) -> tuple[tuple[int, ...], tuple[str, ...], tuple[tuple[str, ...], ...]]:
    """Map target layers to dense page-table groups `0..G-1`.

    Uses `kv_cache_config.kv_cache_groups` (or `attn_groups` fallback) when
    available so HMA splits get per-group page tables; declines fail-closed if
    any target layer is missing or assigned to multiple groups. Falls back to
    two groups (local SWA, global) when the runner exposes no group metadata.
    """
    groups: Any = getattr(
        getattr(runner, "kv_cache_config", None), "kv_cache_groups", None
    )
    flat_groups: list[Any] = []
    if isinstance(groups, Sequence) and groups:
        flat_groups = list(groups)
    else:
        attn_groups: Any = getattr(runner, "attn_groups", None)
        if isinstance(attn_groups, Sequence) and attn_groups:
            for g_entry in attn_groups:
                if isinstance(g_entry, Sequence):
                    flat_groups.extend(g_entry)
                else:
                    flat_groups.append(g_entry)

    if not flat_groups:
        rep_layers = (swa_names[0], gl_names[0])
        group_layers = (tuple(swa_names), tuple(gl_names))
        swa_set = set(swa_names)
        layer_pt_group = tuple(0 if name in swa_set else 1 for name in layer_names)
        return layer_pt_group, rep_layers, group_layers

    target_set = set(layer_names)
    kv_gid_by_layer: dict[str, int] = {}
    for gid, grp in enumerate(flat_groups):
        for g_layer in getattr(grp, "layer_names", ()) or ():
            if g_layer not in target_set:
                continue
            if g_layer in kv_gid_by_layer and kv_gid_by_layer[g_layer] != gid:
                raise LayoutDecline(
                    EligibilityResult(
                        False,
                        "cache_layout_incompatible",
                        f"Layer {g_layer!r} assigned to multiple KV cache groups "
                        f"({kv_gid_by_layer[g_layer]} and {gid})",
                    )
                )
            kv_gid_by_layer[g_layer] = gid

    missing = [name for name in layer_names if name not in kv_gid_by_layer]
    if missing:
        raise LayoutDecline(
            EligibilityResult(
                False,
                "cache_layout_incompatible",
                f"Target layer(s) {missing[:4]} missing from KV cache groups",
            )
        )

    dense_gid_by_kv_gid: dict[int, int] = {}
    layer_pt_group_list: list[int] = []
    rep_layers_list: list[str] = []
    group_layers_list: list[list[str]] = []
    for name in layer_names:
        kv_gid = kv_gid_by_layer[name]
        dense_gid = dense_gid_by_kv_gid.get(kv_gid)
        if dense_gid is None:
            dense_gid = len(rep_layers_list)
            dense_gid_by_kv_gid[kv_gid] = dense_gid
            rep_layers_list.append(name)
            group_layers_list.append([])
        layer_pt_group_list.append(dense_gid)
        group_layers_list[dense_gid].append(name)

    return (
        tuple(layer_pt_group_list),
        tuple(rep_layers_list),
        tuple(tuple(g) for g in group_layers_list),
    )


def _uniform_block_table_2d(
    attn_md: Mapping[str, Any],
    layer_names: Sequence[str],
    num_reqs: int,
) -> tuple[torch.Tensor | None, str | None]:
    """Return the shared 2D block table if every layer agrees, else a reason."""
    md0 = attn_md.get(layer_names[0])
    if md0 is None:
        return None, "stock_missing_layer_md"
    ref_raw: Any = getattr(md0, "block_tables", None)
    try:
        ref_2d = _resolve_block_table_2d(md0, num_reqs)
    except ValueError:
        return None, "stock_bad_bt"

    for name in layer_names[1:]:
        md = attn_md.get(name)
        if md is None:
            return None, "stock_missing_layer_md"
        if md is md0:
            continue
        bt_raw: Any = getattr(md, "block_tables", None)
        if bt_raw is ref_raw:
            continue
        if (bt_raw is None) != (ref_raw is None):
            return None, "stock_multi_kv_group"
        if bt_raw is None:
            continue
        try:
            bt_2d = _resolve_block_table_2d(md, num_reqs)
        except ValueError:
            return None, "stock_bad_bt"
        if (
            isinstance(bt_raw, torch.Tensor)
            and isinstance(ref_raw, torch.Tensor)
            and bt_2d is not None
            and ref_2d is not None
            and int(bt_raw.data_ptr()) == int(ref_raw.data_ptr())
            and tuple(bt_raw.shape) == tuple(ref_raw.shape)
            and bt_raw.stride() == ref_raw.stride()
            and bt_raw.dtype == ref_raw.dtype
            and int(bt_raw.storage_offset()) == int(ref_raw.storage_offset())
            and tuple(bt_2d.shape) == tuple(ref_2d.shape)
        ):
            continue
        if (
            bt_2d is not None
            and ref_2d is not None
            and bt_2d.device.type == "cpu"
            and ref_2d.device.type == "cpu"
            and tuple(bt_2d[:num_reqs].shape) == tuple(ref_2d[:num_reqs].shape)
            and torch.equal(bt_2d[:num_reqs], ref_2d[:num_reqs])
        ):
            continue
        return None, "stock_multi_kv_group"

    return ref_2d, None


class ErgoMonoProgram:
    """Stateless per-rank `MonoProgram` sharing KV cache tensors with stock vLLM."""

    display_name = "Ergo"

    def __init__(
        self,
        view: Any,
        cfg: ErgoMegakernelConfig,
        *,
        t_tok: int,
        max_reqs_buckets: tuple[int, ...],
        page_size: int,
        hier: int | None,
        rsag: bool,
        comm_mode: str,
        k_tile: int,
        n_tile: int,
        expert_n_tile: int | None,
        expert_buffer_count: int | None,
        weights_dir: str | None,
        from_model: bool,
        layout: str = "tp",
        dp_size: int = 1,
        dp_rank: int = 0,
        ep_rank: int | None = None,
    ) -> None:
        self._view = view
        self._runner = view._runner
        self._cfg = cfg
        self._tp_size = int(view.tp_size)
        self._tp_rank = int(view.tp_rank)
        self._layout = layout
        self._is_dp = layout == "dp4"
        self._dp_size = int(dp_size)
        self._dp_rank = int(dp_rank)
        self._ep_size = self._tp_size * self._dp_size
        self._ep_rank = (
            self._dp_rank * self._tp_size + self._tp_rank
            if ep_rank is None
            else int(ep_rank)
        )
        self._device = view.device
        self._device_type = str(getattr(self._device, "type", "cpu"))
        self._t_tok = t_tok
        self._max_reqs_buckets = max_reqs_buckets
        self._page_size = page_size
        self._hier = hier
        self._rsag = rsag
        self._comm_mode = comm_mode
        self._k_tile = k_tile
        self._n_tile = n_tile
        self._expert_n_tile = expert_n_tile
        self._expert_buffer_count = expert_buffer_count
        self._weights_dir = weights_dir
        self._from_model = from_model

        self._mesh: Any = None
        self._weights: dict[str, torch.Tensor] | None = None
        self._kv_caches: tuple[torch.Tensor, ...] = ()
        self._layer_kv_pool: tuple[int, ...] = ()
        self._layer_pt_group: tuple[int, ...] = ()
        self._group_rep_layers: tuple[str, ...] = ()
        self._group_layer_names: tuple[tuple[str, ...], ...] = ()
        self._swa_rep_layers: tuple[str, ...] = ()
        self._gl_rep_layers: tuple[str, ...] = ()
        self._num_pt_groups: int = 2
        self._num_swa_pt_groups: int = 1
        self._num_gl_pt_groups: int = 1
        self._use_split_pt: bool = True
        self._use_pt_groups: bool = True
        self._swa_layer_name: str = ""
        self._gl_layer_name: str = ""
        self._max_pages: int = 1
        self._max_swa_pages: int = 1
        self._warmed_buckets: set[tuple[int, int]] = set()
        self._last_q_lens: tuple[int, ...] = ()
        self._idle_step_cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}

    def build_mesh(self, view: Any, fallback_mesh: Any = None) -> Mesh:
        """Build the 2D `("dp", "tp")` mesh for `DOMAIN_KERNEL_MESH`."""
        del view
        ep_size = self._ep_size
        if jax.default_backend() == "tpu":
            try:
                from torch.tpu.pallas import get_pallas_mesh
            except Exception as exc:
                raise MeshDecline(
                    EligibilityResult(
                        False,
                        "pallas_mesh_unavailable",
                        f"Ergo DP4 get_pallas_mesh unavailable: {exc}",
                    )
                ) from exc
            ep_pg = None
            try:
                from vllm_torchtpu.distributed.ep_mesh import get_ep_group

                ep_group = get_ep_group()
                if ep_group is not None and ep_group.world_size == ep_size:
                    ep_pg = ep_group.device_group
            except Exception:
                ep_pg = None
            try:
                if ep_pg is not None:
                    mesh = get_pallas_mesh(
                        axis_names=("dp", "tp"),
                        mesh_shape=(self._dp_size, self._tp_size),
                        process_group=ep_pg,
                    )
                else:
                    base_mesh = get_pallas_mesh(axis_names=("tp",))
                    devs = np.asarray(base_mesh.devices).ravel()
                    if devs.size < ep_size:
                        raise MeshDecline(
                            EligibilityResult(
                                False,
                                "mesh_size_mismatch",
                                f"Ergo DP4 needs {ep_size} devices, got {devs.size}",
                            )
                        )
                    mesh = Mesh(
                        devs[:ep_size].reshape(self._dp_size, self._tp_size),
                        ("dp", "tp"),
                    )
            except MeshDecline:
                raise
            except Exception as exc:
                raise MeshDecline(
                    EligibilityResult(
                        False,
                        "pallas_mesh_unavailable",
                        f"Ergo DP4 failed to build 2D Pallas mesh: {exc}",
                    )
                ) from exc
            _verify_dp4_mesh_topology(mesh, self._dp_size, self._tp_size)
            return mesh

        devs_arr = (
            np.asarray(fallback_mesh.devices).ravel()
            if fallback_mesh is not None
            and getattr(fallback_mesh, "devices", None) is not None
            else np.asarray(jax.devices())
        )
        if devs_arr.size < ep_size:
            raise MeshDecline(
                EligibilityResult(
                    False,
                    "mesh_size_mismatch",
                    f"Ergo DP4 needs {ep_size} devices, got {devs_arr.size}",
                )
            )
        return Mesh(
            devs_arr[:ep_size].reshape(self._dp_size, self._tp_size), ("dp", "tp")
        )

    def buckets(self, token_paddings: tuple[int, ...]) -> Sequence[Bucket]:
        del token_paddings
        return [Bucket(self._t_tok, r * self._t_tok) for r in self._max_reqs_buckets]

    def load(self, mesh: Any) -> None:
        self._mesh = mesh
        if self._ep_rank == 0:
            devs = list(mesh.devices.flat)
            sample = [
                (
                    idx,
                    int(d.id),
                    tuple(int(c) for c in d.coords)
                    if getattr(d, "coords", None) is not None
                    else None,
                    int(getattr(d, "core_on_chip", 0)),
                )
                for idx, d in enumerate(devs[: min(16, len(devs))])
            ]
            logger.info(
                "Ergo megakernel loading weights "
                "(layout=%s, tp=%d, dp=%d, dev=%s, aux=%s, mesh[:%d]=%s)",
                self._layout,
                self._tp_size,
                self._dp_size,
                self._device,
                self._cfg.aux_layers,
                len(sample),
                sample,
            )
        if _has_safetensors_dir(self._weights_dir) and not self._from_model:
            assert self._weights_dir is not None
            self._weights = load_ergo_rank_torch_weights(
                self._weights_dir,
                self._cfg,
                tp_rank=self._tp_rank,
                tp_size=self._tp_size,
                ep_rank=self._ep_rank,
                ep_size=self._ep_size,
                device=self._device,
            )
        elif self._from_model or (
            self._device_type != "tpu"
            and getattr(
                getattr(self._view.vllm_config, "load_config", None),
                "load_format",
                None,
            )
            != "runai_streamer"
        ):
            self._weights = extract_ergo_torch_weights_from_model(
                self._view.model,
                self._cfg,
                tp_rank=self._tp_rank,
                tp_size=self._tp_size,
                device=self._device,
            )
        else:
            raise FileNotFoundError(
                f"Ergo megakernel found no local .safetensors shards in "
                f"{self._weights_dir!r}; pass options.weights_dir pointing to a "
                "local directory containing .safetensors shards"
            )

    def bind(self, view: Any) -> dict[str, Any]:
        self._view = view
        self._runner = view._runner
        self._device = view.device
        self._device_type = str(getattr(self._device, "type", "cpu"))
        if view.cache_block_size != self._page_size:
            raise LayoutDecline(
                EligibilityResult(
                    False,
                    "cache_layout_incompatible",
                    f"Ergo megakernel requires block_size={self._page_size}, "
                    f"got {view.cache_block_size}",
                )
            )
        aux_now = _aux_layers_of(view.model)
        if aux_now != self._cfg.aux_layers:
            raise LayoutDecline(
                EligibilityResult(
                    False,
                    "cache_layout_incompatible",
                    f"Ergo aux_hidden_state_layers changed from {self._cfg.aux_layers} "
                    f"to {aux_now}",
                )
            )
        backbone = find_backbone(view.model)
        layers = list(backbone.layers)
        if len(layers) != self._cfg.num_hidden_layers:
            raise LayoutDecline(
                EligibilityResult(
                    False,
                    "cache_layout_incompatible",
                    f"Expected {self._cfg.num_hidden_layers} layers, got {len(layers)}",
                )
            )
        if getattr(self._runner, "_kv_cache_bundle", None) is not None:
            raise LayoutDecline(
                EligibilityResult(
                    False,
                    "cache_layout_incompatible",
                    "Ergo megakernel does not support block-major KV cache bundles "
                    "(unset VLLM_TPU_BLOCK_MAJOR_KV)",
                )
            )
        fwd_ctx = getattr(
            getattr(view.vllm_config, "compilation_config", None),
            "static_forward_context",
            None,
        )
        expected_kv_heads = 1 if self._device_type == "tpu" else max(1, self._tp_size)
        unique_pools: list[torch.Tensor] = []
        layer_pool: list[int] = []
        layer_names: list[str] = []
        pool_by_key: dict[tuple[int, tuple[int, ...], torch.dtype], int] = {}
        seen_storage: dict[int, tuple[int, tuple[int, ...], torch.dtype]] = {}
        swa_names: list[str] = []
        gl_names: list[str] = []
        for li, layer in enumerate(layers):
            attn_wrap = getattr(layer, "attention", None)
            attn_mod = getattr(attn_wrap, "attn", None)
            if attn_mod is None:
                raise LayoutDecline(
                    EligibilityResult(
                        False,
                        "cache_layout_incompatible",
                        f"Layer {li} missing attention.attn module",
                    )
                )
            layer_name = str(
                getattr(attn_mod, "layer_name", None)
                or getattr(attn_mod, "prefix", None)
                or f"layers.{li}.attention.attn"
            )
            for attr in ("_k_scale_float", "_v_scale_float", "_q_scale_float"):
                scale_val = getattr(attn_mod, attr, None)
                if (
                    scale_val is not None
                    and float(scale_val) != 0.0
                    and abs(float(scale_val) - 1.0) > 1e-6
                ):
                    raise LayoutDecline(
                        EligibilityResult(
                            False,
                            "cache_layout_incompatible",
                            f"Layer {li} ({layer_name}) {attr}={scale_val} requires "
                            f"unit FP8 KV scales",
                        )
                    )
            raw_kv = getattr(attn_mod, "kv_cache", None)
            if (
                raw_kv is None
                and isinstance(fwd_ctx, Mapping)
                and layer_name in fwd_ctx
            ):
                raw_kv = getattr(fwd_ctx[layer_name], "kv_cache", None)
            kv = _unwrap_kv_tensor(raw_kv)
            if not isinstance(kv, torch.Tensor) or kv.dtype != torch.float8_e4m3fn:
                got = getattr(kv, "dtype", None)
                raise LayoutDecline(
                    EligibilityResult(
                        False,
                        "cache_layout_incompatible",
                        f"Layer {li} ({layer_name}) KV cache must be FP8 tensor, "
                        f"got {got}",
                    )
                )
            expected_tail = (
                self._page_size,
                expected_kv_heads,
                4,
                self._cfg.head_dim,
            )
            if kv.ndim != 5 or tuple(kv.shape[1:]) != expected_tail:
                raise LayoutDecline(
                    EligibilityResult(
                        False,
                        "cache_layout_incompatible",
                        f"Layer {li} KV shape {tuple(kv.shape)} does not match "
                        f"(_, {expected_tail})",
                    )
                )
            if _normalize_device(kv.device) != _normalize_device(self._device):
                raise LayoutDecline(
                    EligibilityResult(
                        False,
                        "cache_layout_incompatible",
                        f"Layer {li} KV device {kv.device} != "
                        f"runner device {self._device}",
                    )
                )
            if not kv.is_contiguous() or int(kv.storage_offset()) != 0:
                raise LayoutDecline(
                    EligibilityResult(
                        False,
                        "cache_layout_incompatible",
                        f"Layer {li} ({layer_name}) KV cache must be a contiguous "
                        f"unstrided tensor",
                    )
                )
            cache_key = (int(kv.data_ptr()), tuple(kv.shape), kv.dtype)
            stor_ptr = int(kv.untyped_storage().data_ptr())
            prev_key = seen_storage.get(stor_ptr)
            if prev_key is not None and prev_key != cache_key:
                raise LayoutDecline(
                    EligibilityResult(
                        False,
                        "cache_layout_incompatible",
                        f"Layer {li} ({layer_name}) KV cache aliases another layer's "
                        f"backing storage with a different view",
                    )
                )
            seen_storage[stor_ptr] = cache_key
            pool_idx = pool_by_key.get(cache_key)
            if pool_idx is None:
                pool_idx = len(unique_pools)
                pool_by_key[cache_key] = pool_idx
                unique_pools.append(kv)
            layer_pool.append(pool_idx)
            layer_names.append(layer_name)
            if self._cfg.is_local_layer(li):
                swa_names.append(layer_name)
            else:
                gl_names.append(layer_name)

        if not swa_names or not gl_names:
            raise LayoutDecline(
                EligibilityResult(
                    False,
                    "cache_layout_incompatible",
                    "Ergo megakernel requires both local SWA and global layers",
                )
            )
        layer_pt_group, rep_layers, group_layers = _resolve_target_pt_groups(
            self._runner, layer_names, swa_names, gl_names
        )
        swa_gids = sorted(
            {
                layer_pt_group[li]
                for li in range(len(layers))
                if self._cfg.is_local_layer(li)
            }
        )
        gl_gids = sorted(
            {
                layer_pt_group[li]
                for li in range(len(layers))
                if not self._cfg.is_local_layer(li)
            }
        )
        overlap_gids = set(swa_gids) & set(gl_gids)
        if not overlap_gids:
            self._use_split_pt = True
            self._use_pt_groups = True
            self._swa_rep_layers = tuple(rep_layers[g] for g in swa_gids)
            self._gl_rep_layers = tuple(rep_layers[g] for g in gl_gids)
        elif len(rep_layers) == 1:
            self._use_split_pt = True
            self._use_pt_groups = False
            self._swa_rep_layers = (rep_layers[0],)
            self._gl_rep_layers = (rep_layers[0],)
        else:
            self._use_split_pt = False
            self._use_pt_groups = True
            self._swa_rep_layers = rep_layers
            self._gl_rep_layers = rep_layers
        self._kv_caches = tuple(unique_pools)
        self._layer_kv_pool = tuple(layer_pool)
        self._layer_pt_group = layer_pt_group
        self._group_rep_layers = rep_layers
        self._group_layer_names = group_layers
        self._num_pt_groups = len(rep_layers)
        self._num_swa_pt_groups = len(self._swa_rep_layers)
        self._num_gl_pt_groups = len(self._gl_rep_layers)
        self._swa_layer_name = swa_names[0]
        self._gl_layer_name = gl_names[0]
        self._max_pages = max(1, int(view.max_pages_per_seq))
        self._max_swa_pages = swa_page_table_width(
            self._cfg.local_attention_window, self._t_tok, self._page_size
        )
        self._warmed_buckets.clear()
        self._idle_step_cache.clear()
        return {
            "num_layers": len(layer_pool),
            "num_kv_pools": len(unique_pools),
            "num_pt_groups": self._num_pt_groups,
            "layer_pt_group": self._layer_pt_group,
            "two_page_tables": self._use_split_pt,
            "max_swa_pages": self._max_swa_pages,
            "kv_pool_blocks": tuple(int(p.shape[0]) for p in unique_pools),
            "num_kv_blocks": int(unique_pools[0].shape[0]),
            "page_size": self._page_size,
            "max_pages_per_seq": self._max_pages,
            "buckets": [b.key for b in self.buckets(view.token_paddings)],
        }

    def build(self, bucket: Bucket) -> StepFn:
        if self._mesh is None or self._weights is None or not self._kv_caches:
            raise RuntimeError("ErgoMonoProgram must load and bind before build()")
        max_reqs = bucket.B // bucket.T
        n_kv = len(self._kv_caches)
        n_w = len(_WT_KEYS)
        use_split_pt = self._use_split_pt

        jax_step = make_ergo_decode_step(
            self._mesh,
            self._cfg,
            T=bucket.T,
            max_reqs=max_reqs,
            page_size=self._page_size,
            hier=self._hier,
            rsag=self._rsag,
            comm_mode=self._comm_mode,
            layout=self._layout,
            interpret=(
                pltpu.InterpretParams(detect_races=False)
                if self._device_type != "tpu"
                else False
            ),
            return_logits=False,
            return_hidden=True,
            per_layer_kv=True,
            layer_kv_pool=self._layer_kv_pool,
            two_page_tables=use_split_pt,
            layer_pt_group=self._layer_pt_group if self._use_pt_groups else None,
            k_tile=self._k_tile,
            n_tile=self._n_tile,
            expert_n_tile=self._expert_n_tile,
            expert_buffer_count=self._expert_buffer_count,
        )

        n_pt_args = 2 if use_split_pt else 1

        def _jax_fn(ctrl: Any, *rest: Any) -> tuple[Any, ...]:
            pt_args = rest[:n_pt_args]
            flat = rest[n_pt_args:]
            w_dict = dict(zip(_WT_KEYS, flat[:n_w], strict=True))
            kv_tuple = flat[n_w:]
            _tok, kv_updated, aux_out, _lg, hidden_out = jax_step(
                ctrl, *pt_args, w_dict, kv_tuple
            )
            return (hidden_out, aux_out, *kv_updated)

        if self._is_dp:
            kv_spec = P("dp", None, "tp", None, None)
            ctrl_pt_spec = P("dp")
            w_specs = tuple(
                P(("dp", "tp")) if k in _EXPERT_WT_KEYS else P("tp") for k in _WT_KEYS
            )
            scalar_out_spec = P(("dp", "tp"))
        else:
            kv_spec = P(None, None, "tp", None, None)
            ctrl_pt_spec = P()
            w_specs = (P("tp"),) * n_w
            scalar_out_spec = P("tp")
        in_specs = (
            ctrl_pt_spec,
            *(ctrl_pt_spec,) * n_pt_args,
            *w_specs,
            *(kv_spec,) * n_kv,
        )
        out_specs = (scalar_out_spec, scalar_out_spec, *(kv_spec,) * n_kv)
        donate = {2 + pi: 1 + n_pt_args + n_w + pi for pi in range(n_kv)}
        jax_op = build_jax_step_op(
            _jax_fn,
            mesh=self._mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            donate=donate,
            name=f"ergo_mk_{self._layout}_t{bucket.T}_b{bucket.B}",
        )

        weights_list = tuple(self._weights[k] for k in _WT_KEYS)
        kv_caches = self._kv_caches
        is_dp = self._is_dp
        is_cpu = self._device_type != "tpu"
        dp_size = self._dp_size
        dp_rank = self._dp_rank
        ep_rank = self._ep_rank

        def step(
            tok_in: torch.Tensor,
            pos_in: torch.Tensor,
            gather_idx: torch.Tensor,
            valid_mask: torch.Tensor,
            *pt_tensors: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            safe_idx = torch.where(valid_mask, gather_idx, 0)
            g_tok = torch.index_select(tok_in.to(torch.int32), 0, safe_idx)
            g_pos = torch.index_select(pos_in.to(torch.int32), 0, safe_idx)
            ctrl_tok = torch.where(valid_mask, g_tok, -1)
            ctrl_pos = torch.where(valid_mask, g_pos, -1)
            ctrl = torch.stack(
                (ctrl_tok, ctrl_pos, torch.zeros_like(ctrl_tok)), dim=0
            ).to(torch.int32)
            if is_dp:
                if is_cpu and dp_size > 1:
                    ctrl_in = torch.full(
                        (dp_size, *ctrl.shape), -1, dtype=ctrl.dtype, device=ctrl.device
                    )
                    ctrl_in[dp_rank].copy_(ctrl)
                    pt_ins = []
                    for pt_t in pt_tensors:
                        pt_in = torch.zeros(
                            (dp_size, *pt_t.shape),
                            dtype=pt_t.dtype,
                            device=pt_t.device,
                        )
                        pt_in[dp_rank].copy_(pt_t)
                        pt_ins.append(pt_in)
                    outs = jax_op(ctrl_in, *pt_ins, *weights_list, *kv_caches)
                    return outs[0][ep_rank], outs[1][ep_rank]
                outs = jax_op(
                    ctrl[None],
                    *(pt_t[None] for pt_t in pt_tensors),
                    *weights_list,
                    *kv_caches,
                )
                return outs[0][0], outs[1][0]
            outs = jax_op(ctrl, *pt_tensors, *weights_list, *kv_caches)
            return outs[0][0], outs[1][0]

        return step

    def warmup_inputs(self, bucket: Bucket, shape: RunnerShape) -> WarmupCase | None:
        del shape
        if bucket.key in self._warmed_buckets:
            return None
        self._warmed_buckets.add(bucket.key)
        max_reqs = bucket.B // bucket.T
        mr = round_up(bucket.B, 8)
        dev = self._kv_caches[0].device if self._kv_caches else self._device
        tok_in = torch.zeros((mr,), dtype=torch.int32, device=dev)
        pos_in = torch.full((mr,), -1, dtype=torch.int32, device=dev)
        gather_idx = torch.arange(mr, dtype=torch.int32, device=dev)
        valid_mask = torch.zeros((mr,), dtype=torch.bool, device=dev)
        if self._use_split_pt:
            pt_swa = torch.zeros(
                (self._num_swa_pt_groups * max_reqs, self._max_swa_pages),
                dtype=torch.int32,
                device=dev,
            )
            pt_gl = torch.zeros(
                (self._num_gl_pt_groups * max_reqs, self._max_pages),
                dtype=torch.int32,
                device=dev,
            )
            return WarmupCase((tok_in, pos_in, gather_idx, valid_mask, pt_swa, pt_gl))
        pt_groups = torch.zeros(
            (self._num_pt_groups * max_reqs, self._max_pages),
            dtype=torch.int32,
            device=dev,
        )
        return WarmupCase((tok_in, pos_in, gather_idx, valid_mask, pt_groups))

    def _host_batch_info(
        self, fwd: Any
    ) -> tuple[int, int, Sequence[int] | None, Any | None]:
        runner = self._runner
        bctx = getattr(runner, "_attn_metadata_builder_ctx", None)
        num_reqs = getattr(bctx, "num_reqs", None) if bctx is not None else None
        start_index = int(getattr(bctx, "start_index", 0) or 0) if bctx else 0
        qsl_host = getattr(runner, "query_start_loc_np", None)
        if qsl_host is None:
            qsl_host = getattr(runner, "query_start_loc_cpu", None)

        md_swa = (
            fwd.attn_metadata.get(self._swa_layer_name)
            if isinstance(fwd.attn_metadata, Mapping)
            else None
        )
        if num_reqs is None and md_swa is not None:
            ns: Any = getattr(md_swa, "num_seqs", None)
            if isinstance(ns, torch.Tensor) and ns.device.type == "cpu":
                num_reqs = int(ns.item())
            elif ns is not None and not isinstance(ns, torch.Tensor):
                num_reqs = int(ns)
        if qsl_host is None and md_swa is not None:
            qsl_cand = getattr(md_swa, "query_start_loc_cpu", None)
            if qsl_cand is None:
                qdev: Any = getattr(md_swa, "query_start_loc", None)
                if isinstance(qdev, torch.Tensor) and qdev.device.type == "cpu":
                    qsl_cand = qdev
            qsl_host = qsl_cand

        if num_reqs is None or int(num_reqs) <= 0:
            return 0, start_index, None, None
        n_r = int(num_reqs)
        if qsl_host is None or len(qsl_host) <= n_r:
            return n_r, start_index, None, None
        q_vals = [int(x) for x in qsl_host[: n_r + 1]]
        return n_r, start_index, q_vals, getattr(runner, "positions_np", None)

    def resolve_dp_bucket_t(self, runner: Any, local_num_reqs: int) -> int | None:
        """Choose the uniform DP-step `bucket_t` from `_dp_step_max_reqs`."""
        dp_max_reqs = (
            int(getattr(runner, "_dp_step_max_reqs", 0) or 0) if self._is_dp else 0
        )
        base = max(1, local_num_reqs) if local_num_reqs == 0 else local_num_reqs
        eff_reqs = max(base, dp_max_reqs) if self._is_dp else base
        chosen = next((r for r in self._max_reqs_buckets if r >= eff_reqs), None)
        return None if chosen is None else chosen * self._t_tok

    def pre_decide_dp(
        self,
        runner: Any,
        scheduler_output: Any,
        local_num_chunks: int,
        local_max_chunk_reqs: int,
    ) -> EligibilityResult | bool | None:
        """Check DP single-chunk megakernel eligibility prior to
        `_dp_coordinated_step`.

        Returns ``None`` when provably locally eligible, an ``EligibilityResult``
        when definitely declining, or ``False`` when pre-`_prepare_inputs` state is
        uncertain and callers should fall back to ``agree_on_decline``.
        """
        if (
            getattr(runner, "supports_mm_inputs", False)
            or not getattr(runner, "_pp_is_first", True)
            or not getattr(runner, "_pp_is_last", True)
            or getattr(runner, "_adaptive_verification", None) is not None
        ):
            return EligibilityResult(False, "stock_early", "")
        if getattr(runner, "mrope_positions", None) is not None:
            return False
        if scheduler_output is None:
            return None if getattr(runner, "_dp_dummy_active", False) else False
        if local_num_chunks != 1:
            code = "stock_over_batch" if local_num_chunks > 1 else "stock_n0"
            return EligibilityResult(False, code, "")
        if local_max_chunk_reqs <= 0:
            return EligibilityResult(False, "stock_n0", "")
        if local_max_chunk_reqs > max(self._max_reqs_buckets):
            return EligibilityResult(False, "stock_over_batch", "")

        batch = getattr(runner, "input_batch", None)
        req_ids = getattr(batch, "req_ids", None)
        num_comp = getattr(batch, "num_computed_tokens_cpu", None)
        num_prompt = getattr(batch, "num_prompt_tokens", None)
        num_reqs = int(getattr(batch, "num_reqs", 0) or 0)
        sched_map = getattr(scheduler_output, "num_scheduled_tokens", None)
        if (
            req_ids is None
            or num_comp is None
            or num_prompt is None
            or sched_map is None
            or num_reqs <= 0
        ):
            return EligibilityResult(False, "stock_no_qsl", "")
        if num_reqs != local_max_chunk_reqs:
            return False
        if getattr(runner, "most_model_len", None) is not None:
            return False

        bt_raw = getattr(batch, "block_table", None)
        bt_list = getattr(bt_raw, "block_tables", bt_raw)
        if not isinstance(bt_list, Sequence) or not bt_list:
            return False
        eff_pages = self._max_pages
        for bt_obj in bt_list:
            mnb = getattr(bt_obj, "max_num_blocks_per_req", None)
            if mnb is None:
                return False
            mnb_i = int(mnb)
            if mnb_i > self._max_pages:
                return EligibilityResult(False, "stock_over_ctx", "")
            eff_pages = min(eff_pages, mnb_i)
        max_ctx = eff_pages * self._page_size

        for i in range(num_reqs):
            rid = req_ids[i]
            if rid is None or rid not in sched_map:
                return EligibilityResult(False, "stock_bad_qsl", "")
            q_len = int(sched_map[rid])
            if q_len <= 0:
                return EligibilityResult(False, "stock_bad_qsl", "")
            if q_len > self._t_tok:
                return EligibilityResult(False, "stock_prefill", "")
            comp = int(num_comp[i])
            if comp < int(num_prompt[i]):
                return EligibilityResult(False, "stock_prefill", "")
            if comp + q_len - 1 >= max_ctx:
                return EligibilityResult(False, "stock_over_ctx", "")
        return None

    def decide(self, ctx: Any, fwd: Any) -> StepDecision | None:
        if (
            ctx.input_ids is None
            or ctx.inputs_embeds is not None
            or ctx.intermediate_tensors is not None
        ):
            return StepDecision(False, "stock_early", 0, 0)
        attn_md = fwd.attn_metadata
        if (
            not isinstance(attn_md, Mapping)
            or self._swa_layer_name not in attn_md
            or self._gl_layer_name not in attn_md
        ):
            return None

        runner = self._runner
        dp_max_reqs = (
            int(getattr(runner, "_dp_step_max_reqs", 0) or 0) if self._is_dp else 0
        )
        if self._is_dp and getattr(runner, "_dp_dummy_active", False):
            eff_reqs = max(1, dp_max_reqs)
            chosen_max_reqs = next(
                (r for r in self._max_reqs_buckets if r >= eff_reqs), None
            )
            if chosen_max_reqs is None:
                return StepDecision(False, "stock_over_batch", 0, 0)
            self._last_q_lens = ()
            bucket_rows = chosen_max_reqs * self._t_tok
            return StepDecision(True, f"mk_dp_idle_b{bucket_rows}", 0, 0, bucket_rows)

        num_reqs, start_idx, q_vals, pos_np = self._host_batch_info(fwd)
        if num_reqs <= 0:
            return StepDecision(False, "stock_n0", 0, 0)
        if q_vals is None:
            return StepDecision(False, "stock_no_qsl", num_reqs, 0)
        if q_vals[0] != 0:
            return StepDecision(False, "stock_bad_qsl", num_reqs, 0)

        q_lens = [q_vals[i + 1] - q_vals[i] for i in range(num_reqs)]
        if any(q <= 0 for q in q_lens):
            return StepDecision(False, "stock_bad_qsl", num_reqs, 0)

        bt_tables: list[torch.Tensor] = []
        eff_pages = self._max_pages
        for group_layers in self._group_layer_names:
            bt_2d, err_reason = _uniform_block_table_2d(attn_md, group_layers, num_reqs)
            if err_reason is not None:
                return StepDecision(False, err_reason, num_reqs, max(q_lens))
            if bt_2d is not None:
                bt_tables.append(bt_2d)
                eff_pages = min(eff_pages, int(bt_2d.shape[1]))

        max_ctx = eff_pages * self._page_size
        batch = getattr(runner, "input_batch", None)
        num_comp = getattr(batch, "num_computed_tokens_cpu", None) if batch else None
        num_prompt = getattr(batch, "num_prompt_tokens", None) if batch else None
        if num_comp is not None and num_prompt is not None:
            for i in range(num_reqs):
                idx = start_idx + i
                comp = int(num_comp[idx])
                if comp < int(num_prompt[idx]):
                    return StepDecision(False, "stock_prefill", num_reqs, max(q_lens))
                if comp + q_lens[i] - 1 >= max_ctx:
                    return StepDecision(False, "stock_over_ctx", num_reqs, max(q_lens))

        if any(q > self._t_tok for q in q_lens):
            return StepDecision(False, "stock_prefill", num_reqs, max(q_lens))

        if pos_np is not None and len(pos_np) >= q_vals[-1]:
            for i, q in enumerate(q_lens):
                off = q_vals[i]
                p0 = int(pos_np[off])
                if p0 < 0 or any(int(pos_np[off + t]) != p0 + t for t in range(1, q)):
                    return StepDecision(False, "stock_noncontig", num_reqs, max(q_lens))
                if p0 + q - 1 >= max_ctx:
                    return StepDecision(False, "stock_over_ctx", num_reqs, max(q_lens))

        eff_reqs = max(num_reqs, dp_max_reqs) if self._is_dp else num_reqs
        chosen_max_reqs = next(
            (r for r in self._max_reqs_buckets if r >= eff_reqs), None
        )
        if chosen_max_reqs is None:
            return StepDecision(False, "stock_over_batch", num_reqs, max(q_lens))

        for bt_2d in bt_tables:
            if int(bt_2d.shape[0]) < num_reqs or int(bt_2d.shape[1]) > self._max_pages:
                return StepDecision(False, "stock_over_ctx", num_reqs, max(q_lens))

        self._last_q_lens = tuple(q_lens)
        bucket_rows = chosen_max_reqs * self._t_tok
        return StepDecision(
            True,
            f"mk_t{self._t_tok}_b{bucket_rows}",
            num_reqs,
            max(q_lens),
            bucket_rows,
        )

    def _mask_outputs(
        self,
        hidden_mr: torch.Tensor,
        aux_mr: torch.Tensor,
        rev_idx: torch.Tensor,
        rev_mask: torch.Tensor,
    ) -> Any:
        hidden_out = torch.where(
            rev_mask[:, None], torch.index_select(hidden_mr, 0, rev_idx), 0
        )
        if not self._cfg.aux_layers:
            return hidden_out
        n_aux = len(self._cfg.aux_layers)
        a_out = torch.where(
            rev_mask[None, :, None],
            torch.index_select(aux_mr[:n_aux], 1, rev_idx),
            0,
        )
        return hidden_out, [a_out[i] for i in range(n_aux)]

    def forward(self, decision: StepDecision | None, ctx: Any, fwd: Any) -> Any:
        if decision is None or not decision.eligible:
            raise RuntimeError(
                "ErgoMonoProgram.forward called without eligible decision"
            )
        bucket_key = (self._t_tok, decision.bucket_t)
        step = fwd.steps[bucket_key]
        max_reqs = decision.bucket_t // self._t_tok
        mr = round_up(decision.bucket_t, 8)
        dev = ctx.input_ids.device
        if decision.num_reqs == 0:
            out_rows = (
                fwd.num_tokens
                if fwd.num_tokens is not None
                else int(ctx.input_ids.shape[0])
            )
            cache_key = (
                max_reqs,
                mr,
                out_rows,
                str(dev),
                self._max_swa_pages,
                self._max_pages,
                self._num_swa_pt_groups,
                self._num_gl_pt_groups,
                self._use_split_pt,
            )
            cached = self._idle_step_cache.get(cache_key)
            if cached is None:
                pt_idle: tuple[torch.Tensor, ...]
                if self._use_split_pt:
                    pt_idle = (
                        torch.zeros(
                            (self._num_swa_pt_groups * max_reqs, self._max_swa_pages),
                            dtype=torch.int32,
                        ).to(dev),
                        torch.zeros(
                            (self._num_gl_pt_groups * max_reqs, self._max_pages),
                            dtype=torch.int32,
                        ).to(dev),
                    )
                else:
                    pt_idle = (
                        torch.zeros(
                            (self._num_pt_groups * max_reqs, self._max_pages),
                            dtype=torch.int32,
                        ).to(dev),
                    )
                cached = (
                    torch.zeros((mr,), dtype=torch.int32).to(dev),
                    torch.full((mr,), -1, dtype=torch.int32).to(dev),
                    torch.zeros((mr,), dtype=torch.int32).to(dev),
                    torch.zeros((mr,), dtype=torch.bool).to(dev),
                    torch.zeros((out_rows,), dtype=torch.int64).to(dev),
                    torch.zeros((out_rows,), dtype=torch.bool).to(dev),
                    *pt_idle,
                )
                self._idle_step_cache[cache_key] = cached
            tok_in, pos_in, gather_idx, valid_mask, rev_idx, rev_mask, *pt_idle_dev = (
                cached
            )
            hidden_mr, aux_mr = step(
                tok_in, pos_in, gather_idx, valid_mask, *pt_idle_dev
            )
            return self._mask_outputs(hidden_mr, aux_mr, rev_idx, rev_mask)

        q_lens = self._last_q_lens
        if len(q_lens) != decision.num_reqs:
            _n, _s, q_vals, _p = self._host_batch_info(fwd)
            assert q_vals is not None
            q_lens = tuple(q_vals[i + 1] - q_vals[i] for i in range(decision.num_reqs))

        gather_list = [0] * mr
        valid_list = [False] * mr
        first_tok_list = [0] * max_reqs
        req_active_list = [False] * max_reqs
        active_slots: list[int] = []
        flat_off = 0
        for b_idx, q_len in enumerate(q_lens):
            first_tok_list[b_idx] = flat_off
            req_active_list[b_idx] = True
            r0 = b_idx * self._t_tok
            for t in range(q_len):
                slot = r0 + t
                gather_list[slot] = flat_off + t
                valid_list[slot] = True
                active_slots.append(slot)
            flat_off += q_len

        tok_in = _pad_or_slice_1d(ctx.input_ids, mr)
        pos_in = _pad_or_slice_1d(ctx.positions, mr)
        gather_idx = torch.tensor(gather_list, dtype=torch.int32, device=dev)
        valid_mask = torch.tensor(valid_list, dtype=torch.bool, device=dev)

        assert fwd.attn_metadata is not None
        if self._use_split_pt:
            first_tok_idx = torch.tensor(first_tok_list, dtype=torch.int32, device=dev)
            req_active_mask = torch.tensor(
                req_active_list, dtype=torch.bool, device=dev
            )
            p0_raw = torch.index_select(pos_in.to(torch.int32), 0, first_tok_idx)
            p0_vec = torch.where(req_active_mask, torch.clamp(p0_raw, min=0), 0)
            pt_swa = _format_swa_group_block_tables(
                fwd.attn_metadata,
                self._swa_rep_layers,
                max_reqs,
                self._max_swa_pages,
                self._max_pages,
                self._page_size,
                self._cfg.local_attention_window,
                p0_vec,
                dev,
                num_reqs=decision.num_reqs,
            )
            pt_gl = _format_group_block_tables(
                fwd.attn_metadata,
                self._gl_rep_layers,
                max_reqs,
                self._max_pages,
                dev,
                num_reqs=decision.num_reqs,
            )
            hidden_mr, aux_mr = step(
                tok_in, pos_in, gather_idx, valid_mask, pt_swa, pt_gl
            )
        else:
            pt_groups = _format_group_block_tables(
                fwd.attn_metadata,
                self._group_rep_layers,
                max_reqs,
                self._max_pages,
                dev,
                num_reqs=decision.num_reqs,
            )
            hidden_mr, aux_mr = step(tok_in, pos_in, gather_idx, valid_mask, pt_groups)

        total_tokens = flat_off
        out_rows = fwd.num_tokens if fwd.num_tokens is not None else total_tokens
        is_identity = active_slots == list(range(total_tokens))
        if is_identity and total_tokens == out_rows and out_rows <= mr:
            hidden_out = hidden_mr[:out_rows]
            if self._cfg.aux_layers:
                return hidden_out, [
                    aux_mr[i, :out_rows] for i in range(len(self._cfg.aux_layers))
                ]
            return hidden_out

        # Build reverse-scatter indices at fixed shape `(out_rows,)` so TPU eager
        # mode compiles at most once per `token_paddings` size, not per `total_tokens`.
        rev_list = [active_slots[k] if k < total_tokens else 0 for k in range(out_rows)]
        rev_valid_list = [k < total_tokens for k in range(out_rows)]
        rev_idx = torch.tensor(rev_list, dtype=torch.int64, device=dev)
        rev_mask = torch.tensor(rev_valid_list, dtype=torch.bool, device=dev)
        return self._mask_outputs(hidden_mr, aux_mr, rev_idx, rev_mask)


def _dp_and_ep_ranks(tp_rank: int, tp_size: int) -> tuple[int, int]:
    """Best-effort `(dp_rank, ep_rank)` from vLLM/EP groups."""
    dp_rank = 0
    try:
        from vllm.distributed import get_dp_group

        dp_group = get_dp_group()
        if dp_group is not None:
            dp_rank = int(dp_group.rank_in_group)
    except (AssertionError, AttributeError, ImportError, RuntimeError):
        dp_rank = 0
    ep_rank = dp_rank * tp_size + tp_rank
    try:
        from vllm_torchtpu.distributed.ep_mesh import get_ep_group

        ep_group = get_ep_group()
        if ep_group is not None:
            ep_rank = int(ep_group.rank_in_group)
    except (AssertionError, AttributeError, ImportError, RuntimeError):
        pass
    return dp_rank, ep_rank


def _create_impl(
    view: Any, options: Mapping[str, Any], *, layout: str
) -> ErgoMonoProgram | Decline:
    """Validate Ergo runner/checkpoint config and instantiate `ErgoMonoProgram`."""
    hf_cfg = view.hf_config
    if hf_cfg is None:
        return Decline("ergo_unsupported_config", "Ergo megakernel requires hf_config")
    model_cfg = view.vllm_config.model_config
    aux_layers = _aux_layers_of(view.model)
    built = _build_ergo_config(hf_cfg, model_cfg, aux_layers)
    if isinstance(built, Decline):
        return built
    cfg = built

    dev_type = getattr(view.device, "type", "cpu")
    allow_bf16 = bool(options.get("allow_bf16", False))
    if dev_type == "tpu" and cfg.quantization != "mxfp4" and not allow_bf16:
        return Decline(
            "ergo_unsupported_config",
            f"Ergo megakernel requires MXFP4 quantization on TPU, "
            f"got {cfg.quantization!r}",
        )

    is_dp = layout == "dp4"
    parallel_cfg = getattr(view._runner, "parallel_config", None) or getattr(
        view.vllm_config, "parallel_config", None
    )
    dp_size = int(getattr(parallel_cfg, "data_parallel_size", 1) or 1) if is_dp else 1
    if is_dp and dev_type == "tpu" and dp_size <= 1:
        return Decline(
            "ergo_unsupported_config",
            f"Ergo DP4 requires data_parallel_size > 1 on TPU, got {dp_size}",
        )
    ep_size = view.tp_size * dp_size

    try:
        spec_tok = int(getattr(view, "speculative_tokens", 0) or 0)
        default_t = spec_tok + 1 if 3 <= spec_tok <= 5 else _DEFAULT_T
        t_tok = int(options.get("T", default_t))
        if t_tok < 1:
            raise ValueError(f"T must be >= 1, got {t_tok}")
        cache_cfg = getattr(view.vllm_config, "cache_config", None)
        cache_bs = getattr(cache_cfg, "block_size", None)
        default_ps = int(cache_bs) if cache_bs else _DEFAULT_PAGE_SIZE
        page_size = int(options.get("page_size", default_ps))
        default_buckets = _default_dp4_max_reqs(t_tok) if is_dp else _DEFAULT_MAX_REQS
        max_reqs_buckets = _parse_int_tuple(
            options.get("max_reqs", options.get("buckets")), default_buckets
        )
        cfg.validate(view.tp_size, page_size, ep_size=ep_size)
    except (TypeError, ValueError) as exc:
        return Decline("ergo_unsupported_config", str(exc))

    weights_dir = options.get("weights_dir") or getattr(model_cfg, "model", None)
    load_cfg = getattr(view.vllm_config, "load_config", None)
    load_format = getattr(load_cfg, "load_format", None)
    from_model = bool(options.get("from_model", False)) or load_format == "dummy"
    has_shards = _has_safetensors_dir(weights_dir)
    if (
        not has_shards
        and not from_model
        and (load_format == "runai_streamer" or dev_type == "tpu")
    ):
        return Decline(
            "ergo_weights_unavailable",
            "Ergo megakernel requires local .safetensors shards "
            f"(none found in {weights_dir!r}; under load_format={load_format!r}, "
            "pass options.weights_dir pointing to a local safetensors directory)",
        )
    if not has_shards and not _has_backbone(view.model):
        return Decline(
            "ergo_weights_unavailable",
            "Ergo megakernel needs a local safetensors directory "
            "(pass options.weights_dir) or loaded model",
        )

    dp_rank, ep_rank = (
        _dp_and_ep_ranks(view.tp_rank, view.tp_size) if is_dp else (0, view.tp_rank)
    )
    k_default = 1024 if cfg.hidden_size >= 4096 else 128
    hier = options.get("hier")
    expert_n_tile = options.get("expert_n_tile")
    expert_buffer_count = options.get("expert_buffer_count")
    return ErgoMonoProgram(
        view,
        cfg,
        t_tok=t_tok,
        max_reqs_buckets=max_reqs_buckets,
        page_size=page_size,
        hier=int(hier) if hier is not None else None,
        rsag=bool(options.get("rsag", False)),
        comm_mode=str(options.get("comm_mode", "auto")),
        k_tile=int(options.get("k_tile", k_default)),
        n_tile=int(options.get("n_tile", k_default)),
        expert_n_tile=int(expert_n_tile) if expert_n_tile is not None else None,
        expert_buffer_count=(
            int(expert_buffer_count) if expert_buffer_count is not None else None
        ),
        weights_dir=os.fspath(weights_dir) if weights_dir is not None else None,
        from_model=from_model,
        layout=layout,
        dp_size=dp_size,
        dp_rank=dp_rank,
        ep_rank=ep_rank,
    )


def create(view: Any, options: Mapping[str, Any]) -> ErgoMonoProgram | Decline:
    """Create `ErgoMonoProgram` for `layout='tp'` (`TP=32, EP=32`)."""
    return _create_impl(view, options, layout="tp")


def create_dp4(view: Any, options: Mapping[str, Any]) -> ErgoMonoProgram | Decline:
    """Create `ErgoMonoProgram` for Layout D (`layout='dp4'`, `TP8 x DP4 + EP32`)."""
    return _create_impl(view, options, layout="dp4")


__all__ = ["ErgoMonoProgram", "create", "create_dp4"]

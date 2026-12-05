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
"""M1b standalone microbenchmark and real-weights sanity runner for Ergo megakernel.

Runs directly on TPU via JAX SPMD across all hosts (no vLLM serving engine,
no PyTorch weights co-resident in HBM). Compiles and benchmarks ``R=4``
(1 request, ``T=4``) and ``R=16`` (4 requests, ``T=4``) fused verify steps at
~1K and ~8K contexts after verifying greedy generation finiteness/sanity.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from contextlib import suppress
from dataclasses import asdict
from typing import Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from jax.experimental import multihost_utils
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.ergo_megakernel import (
    ErgoMegakernelConfig,
    load_ergo_config_from_dir,
    load_ergo_mxfp4_safetensors_sharded,
    make_ergo_decode_step,
    make_ergo_tp_mesh,
)
from vllm_torchtpu.kernels.ergo_megakernel.collectives import ErgoAllReduce

_BASELINE_R9_VERIFY_MS = 20.24
_BASELINE_R9_FULL_STEP_MS = 22.0
_ADVISOR_R4_MS = 4.3
_ADVISOR_R16_MS = 7.4

_FALLBACK_MMLU_PROMPTS: list[dict[str, str]] = [
    {
        "id": "mmlu_dev_abstract_algebra_4",
        "prompt": (
            "The following are multiple choice questions (with answers) about "
            "abstract algebra.\n\nFind the characteristic of the ring 2Z.\n"
            "A. 0\nB. 3\nC. 12\nD. 30\nAnswer:"
        ),
        "r9_greedy": (
            " A\nPage Ref: 143\nTopic: Rings\nSkill: Knowledge\n\n"
            "Find the characteristic of the ring Z_3 × Z_4."
        ),
    },
    {
        "id": "mmlu_dev_anatomy_4",
        "prompt": (
            "The following are multiple choice questions (with answers) about "
            "anatomy.\n\nWhich of the following is the body cavity that contains "
            "the pituitary gland?\n"
            "A. Abdominal\nB. Cranial\nC. Pleural\nD. Spinal\nAnswer:"
        ),
        "r9_greedy": (
            " B\n\nWhich of the following is the body cavity that contains "
            "the lungs?\nA. Abdominal\nB. Cranial\nC. Pleural\nD."
        ),
    },
    {
        "id": "mmlu_dev_astronomy_2",
        "prompt": (
            "The following are multiple choice questions (with answers) about "
            "astronomy.\n\nSay the pupil of your eye has a diameter of 5 mm and "
            "you have a telescope with an aperture of 50 cm. How much more light "
            "can the telescope gather than your eye?\n"
            "A. 10000 times more\nB. 100 times more\nC. 1000 times more\n"
            "D. 10 times more\nAnswer:"
        ),
        "r9_greedy": (
            " A\n\nWhat is the name of the galaxy that contains the Sun?\n"
            "A. The Milky Way\nB. The Andromeda Galaxy\nC. The Large Magellan"
        ),
    },
]


def _log(msg: str) -> None:
    if jax.process_index() == 0:
        print(msg, flush=True)


def _sync_all(tag: str) -> None:
    if jax.process_count() > 1:
        multihost_utils.sync_global_devices(tag)


def _gather_hbm_stats(mesh: Mesh) -> dict[str, Any]:
    """Gather HBM memory statistics across all devices in `mesh`."""
    local_devs = [
        d for d in mesh.devices.flat if d.process_index == jax.process_index()
    ]
    mib = float(1024**2)
    rows = np.zeros((max(1, len(local_devs)), 3), dtype=np.float32)
    for idx, dev in enumerate(local_devs):
        stats = dev.memory_stats() if hasattr(dev, "memory_stats") else None
        if stats:
            rows[idx, 0] = float(stats.get("bytes_in_use", 0)) / mib
            rows[idx, 1] = float(stats.get("peak_bytes_in_use", 0)) / mib
            rows[idx, 2] = float(stats.get("bytes_limit", 0)) / mib
    if jax.process_count() > 1:
        gathered = np.asarray(multihost_utils.process_allgather(rows))
        flat = gathered.reshape(-1, 3)[: mesh.size]
    else:
        flat = rows[: mesh.size]
    k_mib_per_gib = 1024.0
    return {
        "devices": int(flat.shape[0]),
        "in_use_gib_min": float(flat[:, 0].min()) / k_mib_per_gib,
        "in_use_gib_max": float(flat[:, 0].max()) / k_mib_per_gib,
        "peak_gib_max": float(flat[:, 1].max()) / k_mib_per_gib,
        "limit_gib_min": float(flat[:, 2].min()) / k_mib_per_gib,
    }


def _extract_compile_info(compiled: Any) -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        mem = compiled.memory_analysis()
        if mem is not None:
            info["memory_analysis"] = {
                k: int(getattr(mem, k))
                for k in (
                    "temp_size_in_bytes",
                    "argument_size_in_bytes",
                    "output_size_in_bytes",
                    "alias_size_in_bytes",
                    "host_temp_size_in_bytes",
                )
                if hasattr(mem, k)
            }
    except Exception as exc:  # noqa: BLE001
        info["memory_analysis_error"] = str(exc)
    try:
        cost = compiled.cost_analysis()
        if cost is not None:
            info["cost_analysis"] = (
                {str(k): float(v) for k, v in cost.items()}
                if isinstance(cost, dict)
                else str(cost)
            )
    except Exception as exc:  # noqa: BLE001
        info["cost_analysis_error"] = str(exc)
    return info


def _allocate_kv_caches(
    mesh: Mesh,
    cfg: ErgoMegakernelConfig,
    *,
    num_pages: int,
    page_size: int,
    seed_scale: float,
    seed: int,
) -> jax.Array:
    """Allocate sharded FP8 KV cache on TPU HBM without large host staging."""
    l_tot = cfg.num_hidden_layers
    hd = cfg.head_dim
    sharding = NamedSharding(mesh, P("tp"))

    if seed_scale == 0.0:

        def _zeros_fn() -> jax.Array:
            return jnp.zeros(
                (1, l_tot, num_pages, page_size, 1, 4, hd), dtype=jnp.float8_e4m3fn
            )

        return jax.jit(
            jax.shard_map(_zeros_fn, mesh=mesh, in_specs=(), out_specs=P("tp"))
        )()

    rng = np.random.default_rng(seed)
    base_tile = np.clip(
        rng.standard_normal((l_tot, page_size, 1, 4, hd), dtype=np.float32)
        * seed_scale,
        -4.0,
        4.0,
    ).astype(ml_dtypes.float8_e4m3fn)
    tile_d = jax.device_put(base_tile, NamedSharding(mesh, P()))

    def _fill_fn(tile: jax.Array) -> jax.Array:
        return jnp.broadcast_to(
            tile[None, :, None, :, :, :, :],
            (1, l_tot, num_pages, page_size, 1, 4, hd),
        ).astype(jnp.float8_e4m3fn)

    out = jax.jit(
        jax.shard_map(_fill_fn, mesh=mesh, in_specs=(P(),), out_specs=P("tp")),
        out_shardings=sharding,
    )(tile_d)
    jax.block_until_ready(out)
    tile_d.delete()
    return out


def _check_aux_finite_global(aux: jax.Array) -> bool:
    """Check finiteness of `aux_out` across all local shards and all hosts."""
    ok_local = True
    for shard in aux.addressable_shards:
        arr = np.asarray(shard.data)
        if not np.all(np.isfinite(arr)):
            ok_local = False
            break
    flag = np.array([1 if ok_local else 0], dtype=np.int32)
    if jax.process_count() > 1:
        gathered = np.asarray(multihost_utils.process_allgather(flag))
        return bool(np.all(gathered == 1))
    return ok_local


def _is_garbled_text(text: str, gen_ids: list[int]) -> bool:
    if not gen_ids or not text:
        return True
    if text.count("\ufffd") > max(2, len(text) // 10):
        return True
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
    return printable < len(text) * 0.7


def _load_prompts(prompt_file: str | None) -> list[dict[str, str]]:
    if not prompt_file or not os.path.exists(prompt_file):
        return _FALLBACK_MMLU_PROMPTS[:2]
    ref_by_id = {p["id"]: p["r9_greedy"] for p in _FALLBACK_MMLU_PROMPTS}
    loaded: list[dict[str, str]] = []
    with open(prompt_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pid = str(row.get("id", f"prompt_{len(loaded)}"))
            text = row.get("prompt") or row.get("text") or row.get("input") or ""
            if pid in ref_by_id and text:
                loaded.append({"id": pid, "prompt": text, "r9_greedy": ref_by_id[pid]})
    if loaded:
        return loaded[:2]
    return _FALLBACK_MMLU_PROMPTS[:2]


def _make_ctrl_pt_buffers(
    mesh: Mesh,
    *,
    mr: int,
    t_step: int,
    active_reqs: int,
    max_reqs: int,
    max_seq_pages: int,
    ctx_base: int,
    num_rotations: int = 32,
) -> tuple[list[jax.Array], jax.Array]:
    """Pre-stage replicated `ctrl` and `page_table` device buffers before timing."""
    rep_sharding = NamedSharding(mesh, P())
    pt_np = np.zeros((max_reqs, max_seq_pages), dtype=np.int32)
    for b in range(max_reqs):
        pt_np[b] = b * max_seq_pages + np.arange(max_seq_pages, dtype=np.int32)
    pt_dev = jax.device_put(pt_np, rep_sharding)

    ctrls: list[jax.Array] = []
    for k in range(num_rotations):
        ctrl_np = np.full((3, mr), -1, dtype=np.int32)
        ctrl_np[2, :] = 0
        pos_base = ctx_base + k * t_step
        for b in range(active_reqs):
            r0 = b * t_step
            for t in range(t_step):
                ctrl_np[0, r0 + t] = 100 + ((b * 37 + k * 7 + t) % 1000)
                ctrl_np[1, r0 + t] = pos_base + t
        ctrls.append(jax.device_put(ctrl_np, rep_sharding))
    jax.block_until_ready([pt_dev, *ctrls])
    return ctrls, pt_dev


def summarize_step_times_ms(times_ms: list[float]) -> dict[str, float]:
    """Compute min / percentiles / mean / max over a list of per-step latencies."""
    s = sorted(times_ms)
    n = len(s)
    if n == 0:
        raise ValueError("times_ms must be non-empty")

    def _pct(q: float) -> float:
        idx = min(n - 1, max(0, int(round(q * (n - 1)))))
        return float(s[idx])

    return {
        "steps": float(n),
        "min_ms": float(s[0]),
        "p10_ms": _pct(0.10),
        "p50_ms": float(statistics.median(s)),
        "mean_ms": float(statistics.fmean(s)),
        "p90_ms": _pct(0.90),
        "p99_ms": _pct(0.99),
        "max_ms": float(s[-1]),
    }


def _run_greedy_sanity(
    mesh: Mesh,
    cfg: ErgoMegakernelConfig,
    weights: dict[str, jax.Array],
    compiled_r4: Any,
    tokenizer_path: str,
    prompts: list[dict[str, str]],
    *,
    max_seq_pages: int,
    page_size: int,
    greedy_tokens: int,
) -> tuple[bool, list[dict[str, Any]], jax.Array]:
    """Verify greedy generation on real weights using `compiled_r4`."""
    from tokenizers import Tokenizer

    tok_obj = Tokenizer.from_file(tokenizer_path)
    rep_sharding = NamedSharding(mesh, P())
    mr = 8
    t_step = 4
    num_pages = 4 * max_seq_pages
    kv_caches = _allocate_kv_caches(
        mesh, cfg, num_pages=num_pages, page_size=page_size, seed_scale=0.0, seed=0
    )

    pt_np = np.arange(max_seq_pages, dtype=np.int32)[None, :]
    pt_dev = jax.device_put(pt_np, rep_sharding)

    results: list[dict[str, Any]] = []
    all_ok = True

    for p_item in prompts:
        kv_caches.delete()
        gc.collect()
        kv_caches = _allocate_kv_caches(
            mesh, cfg, num_pages=num_pages, page_size=page_size, seed_scale=0.0, seed=0
        )

        prompt_ids = tok_obj.encode(p_item["prompt"], add_special_tokens=False).ids
        if len(prompt_ids) + greedy_tokens + t_step >= max_seq_pages * page_size:
            raise ValueError(f"Prompt too long for max_seq_pages={max_seq_pages}")

        finite_ok = True
        next_id = 0
        for off in range(0, len(prompt_ids), t_step):
            chunk = prompt_ids[off : off + t_step]
            valid = len(chunk)
            ctrl_np = np.full((3, mr), -1, dtype=np.int32)
            ctrl_np[2, :] = 0
            ctrl_np[0, :valid] = chunk
            ctrl_np[1, :valid] = np.arange(off, off + valid, dtype=np.int32)
            ctrl_dev = jax.device_put(ctrl_np, rep_sharding)
            tok_arr, kv_caches, aux_arr, _lg = compiled_r4(
                ctrl_dev, pt_dev, weights, kv_caches
            )
            jax.block_until_ready((tok_arr, kv_caches, aux_arr))
            ctrl_dev.delete()
            if not _check_aux_finite_global(aux_arr):
                finite_ok = False
                break
            local_tok = np.asarray(tok_arr.addressable_shards[0].data)[0, :mr]
            next_id = int(local_tok[valid - 1])

        gen_ids: list[int] = []
        pos = len(prompt_ids)
        if finite_ok:
            if not (0 <= next_id < cfg.vocab_size):
                finite_ok = False
            else:
                gen_ids.append(next_id)
                for _ in range(greedy_tokens - 1):
                    ctrl_np = np.full((3, mr), -1, dtype=np.int32)
                    ctrl_np[2, :] = 0
                    ctrl_np[0, 0] = next_id
                    ctrl_np[1, 0] = pos
                    ctrl_dev = jax.device_put(ctrl_np, rep_sharding)
                    tok_arr, kv_caches, aux_arr, _lg = compiled_r4(
                        ctrl_dev, pt_dev, weights, kv_caches
                    )
                    jax.block_until_ready((tok_arr, kv_caches, aux_arr))
                    ctrl_dev.delete()
                    if not _check_aux_finite_global(aux_arr):
                        finite_ok = False
                        break
                    local_tok = np.asarray(tok_arr.addressable_shards[0].data)[0, :mr]
                    next_id = int(local_tok[0])
                    if not (0 <= next_id < cfg.vocab_size):
                        finite_ok = False
                        break
                    gen_ids.append(next_id)
                    pos += 1

        gen_text = tok_obj.decode(gen_ids, skip_special_tokens=False)
        garbled = (not finite_ok) or _is_garbled_text(gen_text, gen_ids)
        if garbled:
            all_ok = False

        ref_text = p_item.get("r9_greedy", "")
        r9_ids = (
            tok_obj.encode(ref_text, add_special_tokens=False).ids if ref_text else []
        )
        prefix_tok_match = 0
        for a, b in zip(gen_ids, r9_ids):
            if a != b:
                break
            prefix_tok_match += 1

        rec = {
            "id": p_item["id"],
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "finite_ok": finite_ok,
            "garbled": garbled,
            "first_token_match_r9": bool(
                gen_ids and r9_ids and gen_ids[0] == r9_ids[0]
            ),
            "prefix_token_match_r9": prefix_tok_match,
            "generated_text": gen_text,
            "r9_greedy_text": ref_text,
            "generated_ids": gen_ids,
        }
        results.append(rec)
        _log(
            f"[sanity] {p_item['id']}: finite={finite_ok} garbled={garbled} "
            f"first_tok_match={rec['first_token_match_r9']} "
            f"prefix_match={prefix_tok_match}/{len(gen_ids)}\n"
            f"  mk_text={gen_text!r}\n"
            f"  r9_text={ref_text!r}"
        )

    pt_dev.delete()
    return all_ok, results, kv_caches


def _run_bench_case(
    mesh: Mesh,
    cfg: ErgoMegakernelConfig,
    weights: dict[str, jax.Array],
    kv_caches: jax.Array,
    compiled: Any,
    *,
    tag: str,
    mr: int,
    t_step: int,
    active_reqs: int,
    max_reqs: int,
    max_seq_pages: int,
    page_size: int,
    ctx_base: int,
    warmup_steps: int,
    bench_steps: int,
    xprof_dir: str | None,
    xprof_steps: int,
) -> tuple[dict[str, Any], jax.Array]:
    """Time `bench_steps` discrete Python-dispatched kernel calls with sync."""
    if warmup_steps < 1 or bench_steps < 1:
        raise ValueError("warmup_steps and bench_steps must be >= 1")
    num_pages = 4 * max_seq_pages
    kv_caches.delete()
    gc.collect()
    kv_caches = _allocate_kv_caches(
        mesh, cfg, num_pages=num_pages, page_size=page_size, seed_scale=0.25, seed=17
    )

    ctrls, pt_dev = _make_ctrl_pt_buffers(
        mesh,
        mr=mr,
        t_step=t_step,
        active_reqs=active_reqs,
        max_reqs=max_reqs,
        max_seq_pages=max_seq_pages,
        ctx_base=ctx_base,
    )
    n_rot = len(ctrls)
    tok = None
    aux = None

    for w_idx in range(warmup_steps):
        tok, kv_caches, aux, _lg = compiled(
            ctrls[w_idx % n_rot], pt_dev, weights, kv_caches
        )
    assert tok is not None and aux is not None
    jax.block_until_ready((tok, kv_caches, aux))
    _sync_all(f"pre_{tag}")

    times_ms: list[float] = []
    for s_idx in range(bench_steps):
        ctrl_i = ctrls[s_idx % n_rot]
        t0 = time.perf_counter()
        tok, kv_caches, aux, _lg = compiled(ctrl_i, pt_dev, weights, kv_caches)
        jax.block_until_ready((tok, kv_caches, aux))
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    _sync_all(f"post_{tag}")
    finite_ok = _check_aux_finite_global(aux)
    stats = summarize_step_times_ms(times_ms)
    stats["ctx_base"] = float(ctx_base)
    stats["active_tokens"] = float(active_reqs * t_step)
    stats["mr"] = float(mr)
    stats["finite_ok"] = float(1.0 if finite_ok else 0.0)
    stats["speedup_vs_r9_verify_p50"] = _BASELINE_R9_VERIFY_MS / stats["p50_ms"]

    _log(
        f"[bench] {tag}: p50={stats['p50_ms']:.3f} ms "
        f"(min={stats['min_ms']:.3f}, p10={stats['p10_ms']:.3f}, "
        f"p90={stats['p90_ms']:.3f}, p99={stats['p99_ms']:.3f}, "
        f"max={stats['max_ms']:.3f}) | "
        f"vs_r9_verify(20.24ms)={stats['speedup_vs_r9_verify_p50']:.2f}x | "
        f"finite={finite_ok}"
    )

    if xprof_dir is not None:
        os.makedirs(xprof_dir, exist_ok=True)
        started = False
        try:
            _sync_all(f"pre_xprof_{tag}")
            if jax.process_index() == 0:
                jax.profiler.start_trace(xprof_dir)
                started = True
            _sync_all(f"xprof_started_{tag}")
            for x_idx in range(xprof_steps):
                with jax.profiler.StepTraceAnnotation("ergo_mk_step", step_num=x_idx):
                    tok, kv_caches, aux, _lg = compiled(
                        ctrls[x_idx % n_rot], pt_dev, weights, kv_caches
                    )
                    jax.block_until_ready((tok, kv_caches, aux))
            _sync_all(f"xprof_done_{tag}")
            if started:
                jax.profiler.stop_trace()
            _log(f"[xprof] captured {xprof_steps} steps for {tag} -> {xprof_dir}")
        except Exception as exc:  # noqa: BLE001
            if started:
                with suppress(Exception):
                    jax.profiler.stop_trace()
            _log(f"[xprof] capture failed for {tag}: {exc}")

    for c in ctrls:
        c.delete()
    pt_dev.delete()
    return stats, kv_caches


def _dry_run_cfg() -> ErgoMegakernelConfig:
    return ErgoMegakernelConfig(
        vocab_size=512,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        local_attention_window=128,
        global_attention_every_n_layers=2,
        global_attention_scale=None,
        num_dense_blocks=1,
        first_dense_intermediate_size=512,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        shared_intermediate_size=256,
        quantization="mxfp4",
        aux_layers=(4,),
    )


def _build_weight_and_kv_specs(
    mesh: Mesh,
    cfg: ErgoMegakernelConfig,
    *,
    num_pages: int,
    page_size: int,
) -> tuple[dict[str, jax.ShapeDtypeStruct], jax.ShapeDtypeStruct]:
    """Build `ShapeDtypeStruct` specs matching `load_ergo_mxfp4_safetensors_sharded`."""
    tp = mesh.size
    cfg.validate(tp, page_size)
    sp_tp = NamedSharding(mesh, P("tp"))
    h = cfg.hidden_size
    nh = cfg.num_attention_heads // tp
    qkv_w = (nh + 2) * cfg.head_dim
    l_tot = cfg.num_hidden_layers
    l_dense = cfg.num_dense_blocks
    l_moe = cfg.num_moe_layers
    er = cfg.num_experts // tp
    i_moe = cfg.moe_intermediate_size
    is_r = cfg.shared_intermediate_size // tp
    i_dense_r = cfg.first_dense_intermediate_size // tp if l_dense > 0 else 128
    v_r = cfg.vocab_size // tp
    is_mxfp4 = cfg.quantization == "mxfp4"

    w_specs = {
        "emb": jax.ShapeDtypeStruct((tp, v_r, h), jnp.float32, sharding=sp_tp),
        "lmw": jax.ShapeDtypeStruct((tp, h, v_r), jnp.bfloat16, sharding=sp_tp),
        "fnorm": jax.ShapeDtypeStruct((tp, h), jnp.float32, sharding=sp_tp),
        "wqkv": jax.ShapeDtypeStruct(
            (tp, l_tot, h, qkv_w), jnp.bfloat16, sharding=sp_tp
        ),
        "wo": jax.ShapeDtypeStruct(
            (tp, l_tot, nh * cfg.head_dim, h), jnp.bfloat16, sharding=sp_tp
        ),
        "smalls": jax.ShapeDtypeStruct((tp, l_tot, 9, h), jnp.float32, sharding=sp_tp),
        "qk_norms": jax.ShapeDtypeStruct(
            (tp, l_tot, 2, cfg.head_dim), jnp.float32, sharding=sp_tp
        ),
        "dense_up": jax.ShapeDtypeStruct(
            (tp, max(1, l_dense), h if l_dense > 0 else 8, i_dense_r),
            jnp.bfloat16,
            sharding=sp_tp,
        ),
        "dense_down": jax.ShapeDtypeStruct(
            (tp, max(1, l_dense), i_dense_r, h if l_dense > 0 else 128),
            jnp.bfloat16,
            sharding=sp_tp,
        ),
        "sh_up": jax.ShapeDtypeStruct(
            (tp, l_moe, h, is_r), jnp.bfloat16, sharding=sp_tp
        ),
        "sh_down": jax.ShapeDtypeStruct(
            (tp, l_moe, is_r, h), jnp.bfloat16, sharding=sp_tp
        ),
        "router_w": jax.ShapeDtypeStruct(
            (tp, l_moe, h, cfg.num_experts), jnp.float32, sharding=sp_tp
        ),
        "router_bias": jax.ShapeDtypeStruct(
            (tp, l_moe, cfg.num_experts), jnp.float32, sharding=sp_tp
        ),
        "expert_scale": jax.ShapeDtypeStruct(
            (tp, l_moe, er, h), jnp.float32, sharding=sp_tp
        ),
        "e_up": jax.ShapeDtypeStruct(
            (tp, l_moe, er, h // 2 if is_mxfp4 else h, i_moe),
            jnp.uint8 if is_mxfp4 else jnp.bfloat16,
            sharding=sp_tp,
        ),
        "e_down": jax.ShapeDtypeStruct(
            (tp, l_moe, er, i_moe // 2 if is_mxfp4 else i_moe, h),
            jnp.uint8 if is_mxfp4 else jnp.bfloat16,
            sharding=sp_tp,
        ),
        "e_up_s": jax.ShapeDtypeStruct(
            (tp, l_moe, er, h // 32, i_moe) if is_mxfp4 else (tp, 1, 1, 8, 128),
            jnp.uint8,
            sharding=sp_tp,
        ),
        "e_down_s": jax.ShapeDtypeStruct(
            (tp, l_moe, er, i_moe // 32, h) if is_mxfp4 else (tp, 1, 1, 8, 128),
            jnp.uint8,
            sharding=sp_tp,
        ),
    }
    kv_spec = jax.ShapeDtypeStruct(
        (tp, l_tot, num_pages, page_size, 1, 4, cfg.head_dim),
        jnp.float8_e4m3fn,
        sharding=sp_tp,
    )
    return w_specs, kv_spec


def _allocate_random_weights(
    mesh: Mesh, cfg: ErgoMegakernelConfig, *, seed: int = 123
) -> dict[str, jax.Array]:
    """Allocate synthetic MXFP4/BF16/F32 weights directly on TPU HBM via PRNG."""
    w_specs, _ = _build_weight_and_kv_specs(mesh, cfg, num_pages=4, page_size=128)
    sp_tp = NamedSharding(mesh, P("tp"))
    out_specs = {k: P("tp") for k in w_specs}
    out_shardings = {k: sp_tp for k in w_specs}

    def _init_shard() -> dict[str, jax.Array]:
        rank = jax.lax.axis_index("tp")
        key = jax.random.PRNGKey(seed)
        key = jax.random.fold_in(key, rank)
        res: dict[str, jax.Array] = {}
        for idx, (k, spec) in enumerate(w_specs.items()):
            subk = jax.random.fold_in(key, idx)
            loc_shape = (1, *spec.shape[1:])
            if k in ("fnorm", "qk_norms", "expert_scale"):
                arr = jnp.ones(loc_shape, dtype=jnp.float32)
            elif k == "router_bias":
                arr = jnp.zeros(loc_shape, dtype=jnp.float32)
            elif k == "smalls":
                # [1, L, 9, H]: norms=1.0, residual gate coeffs=0.5
                s_row = jnp.array(
                    [1.0, 1.0, 0.5, 0.5, 1.0, 1.0, 0.5, 0.5, 1.0], dtype=jnp.float32
                )
                arr = jnp.broadcast_to(s_row[None, None, :, None], loc_shape)
            elif k in ("e_up_s", "e_down_s"):
                arr = jnp.full(loc_shape, 124, dtype=jnp.uint8)
            elif spec.dtype == jnp.uint8:
                arr = jax.random.randint(subk, loc_shape, 0, 256, dtype=jnp.uint8)
            elif spec.dtype == jnp.bfloat16:
                arr = (jax.random.normal(subk, loc_shape, jnp.float32) * 0.02).astype(
                    jnp.bfloat16
                )
            else:
                arr = jax.random.normal(subk, loc_shape, jnp.float32) * 0.02
            res[k] = arr
        return res

    out = jax.jit(
        jax.shard_map(
            _init_shard,
            mesh=mesh,
            in_specs=(),
            out_specs=out_specs,
            check_vma=False,
        ),
        out_shardings=out_shardings,
    )()
    jax.block_until_ready(out)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights-dir", type=str, default="")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--coordinator-addr", type=str, default="")
    p.add_argument("--num-processes", type=int, default=1)
    p.add_argument("--process-id", type=int, default=0)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument(
        "--prompt-file",
        type=str,
        default="/gcs/tools/references/benchmark_prompts/mmlu_subset.jsonl",
    )
    p.add_argument("--greedy-tokens", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--hier", type=int, default=None)
    p.add_argument("--rsag", action="store_true")
    p.add_argument(
        "--comm-mode",
        type=str,
        default="auto",
        choices=("auto", "hier_group8", "hier6", "rsag", "flat"),
    )
    p.add_argument("--max-seq-pages", type=int, default=72)
    p.add_argument("--page-size", type=int, default=128)
    p.add_argument("--vmem-limit-mib", type=int, default=62)
    p.add_argument("--k-tile", type=int, default=1024)
    p.add_argument("--n-tile", type=int, default=1024)
    p.add_argument("--capture-xprof", action="store_true")
    p.add_argument("--xprof-steps", type=int, default=5)
    p.add_argument("--skip-greedy", action="store_true")
    p.add_argument("--random-weights", action="store_true")
    p.add_argument("--dry-run-cpu", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.num_processes > 1:
        if not args.coordinator_addr:
            raise ValueError("--coordinator-addr is required when --num-processes > 1")
        jax.distributed.initialize(
            coordinator_address=args.coordinator_addr,
            num_processes=args.num_processes,
            process_id=args.process_id,
        )

    backend = "cpu" if args.dry_run_cpu else "tpu"
    devs = jax.devices(backend)
    mesh = make_ergo_tp_mesh(devs)
    _log(
        f"[init] backend={backend} total_devices={mesh.size} "
        f"processes={jax.process_count()} random_weights={args.random_weights}"
    )
    if jax.process_index() == 0:
        for r, d in enumerate(mesh.devices.flat):
            _log(
                f"  rank={r:2d} id={d.id:2d} pid={d.process_index} "
                f"coords={getattr(d, 'coords', None)} "
                f"core={getattr(d, 'core_on_chip', None)}"
            )

    hbm_pre = _gather_hbm_stats(mesh)
    _log(f"[hbm] pre_compile: {json.dumps(hbm_pre)}")

    if args.dry_run_cpu:
        cfg = _dry_run_cfg()
    elif args.weights_dir:
        base_cfg = load_ergo_config_from_dir(args.weights_dir, aux_layers=())
        cfg = ErgoMegakernelConfig(
            **{**asdict(base_cfg), "aux_layers": (base_cfg.num_hidden_layers,)}
        )
    elif args.random_weights:
        cfg = ErgoMegakernelConfig(quantization="mxfp4", aux_layers=(64,))
    else:
        raise ValueError(
            "--weights-dir is required unless --random-weights or --dry-run-cpu"
        )

    num_pages = 4 * args.max_seq_pages
    w_s, kv_s = _build_weight_and_kv_specs(
        mesh, cfg, num_pages=num_pages, page_size=args.page_size
    )

    interpret: Any = (
        pltpu.InterpretParams(detect_races=False) if args.dry_run_cpu else False
    )
    hier = 0 if args.dry_run_cpu else args.hier
    rsag = False if args.dry_run_cpu else args.rsag
    comm_mode = "flat" if args.dry_run_cpu else args.comm_mode
    k_tile = min(args.k_tile, cfg.hidden_size, cfg.moe_intermediate_size)
    n_tile = min(args.n_tile, cfg.hidden_size, cfg.moe_intermediate_size)

    # Compile both buckets BEFORE loading weights so any compile failure exits fast.
    compiled_cases: dict[str, tuple[Any, float, dict[str, Any]]] = {}
    for label, max_reqs in (("r4_mr8", 1), ("r16_mr16", 4)):
        mr = max(8, max_reqs * 4)
        step_fn = make_ergo_decode_step(
            mesh,
            cfg,
            T=4,
            max_reqs=max_reqs,
            page_size=args.page_size,
            hier=hier,
            rsag=rsag,
            comm_mode=comm_mode,
            interpret=interpret,
            return_logits=False,
            k_tile=k_tile,
            n_tile=n_tile,
            vmem_limit_mib=args.vmem_limit_mib,
        )
        ctrl_s = jax.ShapeDtypeStruct(
            (3, mr), jnp.int32, sharding=NamedSharding(mesh, P())
        )
        pt_s = jax.ShapeDtypeStruct(
            (max_reqs, args.max_seq_pages), jnp.int32, sharding=NamedSharding(mesh, P())
        )
        t_c0 = time.perf_counter()
        compiled = step_fn.lower(ctrl_s, pt_s, w_s, kv_s).compile()
        compile_s = time.perf_counter() - t_c0
        c_info = _extract_compile_info(compiled)
        r_tok = max_reqs * 4
        ar_meta = ErgoAllReduce(
            tp=mesh.size,
            hier=hier,
            rsag=rsag,
            comm_mode=comm_mode,
            slot0_rows=2 * r_tok,
            slot1_rows=r_tok,
            h=cfg.hidden_size,
        )
        c_info["comm_slots"] = [
            {
                "slot": sp.slot,
                "mode": sp.mode,
                "rows": sp.rows,
                "cols": sp.cols,
                "n_rounds": sp.n_rounds,
                "fold_factor": sp.fold_factor,
            }
            for sp in ar_meta.slot_specs.values()
        ]
        compiled_cases[label] = (compiled, compile_s, c_info)
        _log(f"[compile] {label}: {compile_s:.2f}s | info={json.dumps(c_info)}")

    _sync_all("compiled")
    hbm_post_compile = _gather_hbm_stats(mesh)
    _log(f"[hbm] post_compile: {json.dumps(hbm_post_compile)}")

    t_load0 = time.perf_counter()
    if args.dry_run_cpu or args.random_weights:
        weights = _allocate_random_weights(mesh, cfg)
    else:
        weights = load_ergo_mxfp4_safetensors_sharded(
            args.weights_dir, mesh, cfg, num_workers=args.num_workers
        )
    jax.block_until_ready(weights)
    gc.collect()
    _sync_all("weights_loaded")
    load_s = time.perf_counter() - t_load0

    hbm_post_load = _gather_hbm_stats(mesh)
    _log(f"[load] {load_s:.2f}s | hbm_post_load: {json.dumps(hbm_post_load)}")

    kv_caches = _allocate_kv_caches(
        mesh,
        cfg,
        num_pages=num_pages,
        page_size=args.page_size,
        seed_scale=0.0,
        seed=0,
    )
    hbm_post_kv = _gather_hbm_stats(mesh)
    _log(f"[kv] allocated {num_pages} pages | hbm: {json.dumps(hbm_post_kv)}")

    sanity_ok = True
    sanity_results: list[dict[str, Any]] = []
    tokenizer_path = (
        os.path.join(args.weights_dir, "tokenizer.json") if args.weights_dir else ""
    )
    if (
        not args.skip_greedy
        and not args.random_weights
        and not args.dry_run_cpu
        and tokenizer_path
        and os.path.exists(tokenizer_path)
    ):
        prompts = _load_prompts(args.prompt_file)
        compiled_r4 = compiled_cases["r4_mr8"][0]
        sanity_ok, sanity_results, kv_caches = _run_greedy_sanity(
            mesh,
            cfg,
            weights,
            compiled_r4,
            tokenizer_path,
            prompts,
            max_seq_pages=args.max_seq_pages,
            page_size=args.page_size,
            greedy_tokens=args.greedy_tokens,
        )
        _sync_all("post_sanity")

    report: dict[str, Any] = {
        "status": "OK" if sanity_ok else "FAILED_SANITY",
        "backend": backend,
        "random_weights": bool(args.random_weights),
        "tp_size": mesh.size,
        "load_weights_s": load_s,
        "compile": {
            label: {"compile_s": c_s, **c_info}
            for label, (_, c_s, c_info) in compiled_cases.items()
        },
        "hbm": {
            "pre_load": hbm_pre,
            "post_compile": hbm_post_compile,
            "post_load": hbm_post_load,
            "post_kv": hbm_post_kv,
        },
        "sanity_ok": sanity_ok,
        "sanity": sanity_results,
        "baselines_ms": {
            "r9_verify_t16": _BASELINE_R9_VERIFY_MS,
            "r9_full_step_t16": _BASELINE_R9_FULL_STEP_MS,
            "advisor_r4": _ADVISOR_R4_MS,
            "advisor_r16": _ADVISOR_R16_MS,
        },
        "benchmarks": {},
    }

    if not sanity_ok:
        _log("[ABORT] Greedy sanity produced non-finite or garbled output!")
        if jax.process_index() == 0:
            with open(
                os.path.join(args.out_dir, "m1b_results.json"), "w", encoding="utf-8"
            ) as f:
                json.dump(report, f, indent=2)
        _sync_all("m1b_done")
        return 2

    if args.dry_run_cpu:
        bench_plan = (
            ("r4_mr8_ctx64", "r4_mr8", 8, 1, 1, 64, False),
            ("r16_mr16_ctx64", "r16_mr16", 16, 4, 4, 64, False),
        )
    else:
        bench_plan = (
            ("r4_mr8_ctx1k", "r4_mr8", 8, 1, 1, 1024, args.capture_xprof),
            ("r4_mr16_ctx1k", "r16_mr16", 16, 1, 4, 1024, False),
            ("r16_mr16_ctx1k", "r16_mr16", 16, 4, 4, 1024, args.capture_xprof),
            ("r4_mr8_ctx8k", "r4_mr8", 8, 1, 1, 8192, False),
            ("r16_mr16_ctx8k", "r16_mr16", 16, 4, 4, 8192, False),
        )

    for tag, ckey, mr, active_reqs, max_reqs, ctx_base, do_xprof in bench_plan:
        if (ctx_base + 32 * 4) >= args.max_seq_pages * args.page_size:
            raise ValueError(
                f"ctx_base={ctx_base} exceeds max_seq_pages={args.max_seq_pages}"
            )
        xprof_dir = os.path.join(args.out_dir, f"xprof_{tag}") if do_xprof else None
        stats, kv_caches = _run_bench_case(
            mesh,
            cfg,
            weights,
            kv_caches,
            compiled_cases[ckey][0],
            tag=tag,
            mr=mr,
            t_step=4,
            active_reqs=active_reqs,
            max_reqs=max_reqs,
            max_seq_pages=args.max_seq_pages,
            page_size=args.page_size,
            ctx_base=ctx_base,
            warmup_steps=args.warmup,
            bench_steps=args.steps,
            xprof_dir=xprof_dir,
            xprof_steps=args.xprof_steps,
        )
        report["benchmarks"][tag] = stats

    hbm_post_run = _gather_hbm_stats(mesh)
    report["hbm"]["post_run"] = hbm_post_run
    _log(f"[hbm] post_run: {json.dumps(hbm_post_run)}")

    if jax.process_index() == 0:
        out_json = os.path.join(args.out_dir, "m1b_results.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        _log(f"[done] wrote {out_json}")

    _sync_all("m1b_done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
    make_ergo_dp_tp_mesh,
    make_ergo_tp_mesh,
    swa_page_table_width,
)
from vllm_torchtpu.kernels.ergo_megakernel.collectives import ErgoAllReduce
from vllm_torchtpu.kernels.ergo_megakernel.kernel import (
    _EXPERT_WT_KEYS,
    _dequant_mxfp4_chunked_dot,
    _r5_mxfp4_chunked_dot,
    _relu2_bf16,
    _rmsnorm_f32,
)
from vllm_torchtpu.megakernel.core.dma import pool_alias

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

_R9_GREEDY_32: dict[str, str] = {
    "mmlu_dev_abstract_algebra_4": (
        " A\nPage Ref: 143\nTopic: Rings\nSkill: Knowledge\n\n"
        "Find the characteristic of the ring Z_3 × Z_4."
    ),
    "mmlu_dev_anatomy_4": (
        " B\n\nWhich of the following is the body cavity that contains the lungs?\n"
        "A. Abdominal\nB. Cranial\nC. Pleural\nD."
    ),
    "mmlu_dev_astronomy_2": (
        " A\n\nWhat is the name of the galaxy that contains the Sun?\n"
        "A. The Milky Way\nB. The Andromeda Galaxy\nC. The Large Magellan"
    ),
    "mmlu_dev_business_ethics_1": (
        " B\n\n_______ is the direct attempt to formally or informally manage "
        "ethical issues or problems, through specific policies, practices and "
        "programmes.\nA. Corporate social responsibility\n"
    ),
    "mmlu_dev_clinical_knowledge_0": (
        " A\n\nThe most important function of the sarcoplasmic reticulum in "
        "skeletal muscle is to:\nA. synthesize proteins.\nB. release Ca2+.\nC"
    ),
    "mmlu_dev_college_biology_4": (
        " B\n\nWhich of the following is a characteristic of a typical eukaryotic "
        "gene?\nA. It is transcribed by RNA polymerase II\nB. It is translated by"
    ),
    "mmlu_dev_college_chemistry_2": (
        " C\nStep 1: The methyl radical (CH3•) has three equivalent hydrogen "
        "atoms (protons) with nuclear spin I = 1/2"
    ),
    "mmlu_dev_college_computer_science_0": (
        " C\n\nWhich of the following is a regular expression for the set of all "
        "strings over the alphabet {a, b} that contain exactly one a?\nA"
    ),
    "mmlu_dev_college_mathematics_3": (
        " C\n\nIf f(x) = x^2 + 1 and g(x) = 2x - 3, then f(g("
    ),
    "mmlu_dev_college_physics_0": (
        " A\n\nA refracting telescope consists of two converging lenses separated "
        "by 100 cm. The eye-piece lens has a focal length of 20"
    ),
    "mmlu_dev_computer_security_0": (
        " A\n\nSHA-1 has a block size of\nA. 160 bits\nB. 512 bits\nC. 62"
    ),
    "mmlu_dev_conceptual_physics_4": (
        " B\n\nWhich of these three elements has the most mass per nucleon?\n"
        "A. Hydrogen\nB. Iron\nC. Uranium\nD. Same in"
    ),
    "mmlu_dev_econometrics_0": (
        " A\n\nThe following are multiple choice questions (with answers) about "
        "econometrics.\n\nFor a stationary autoregressive process, shocks will\n"
        "A. Eventually die away\n"
    ),
    "mmlu_dev_electrical_engineering_0": (
        " D\n\nIn an SR latch built from NOR gates, which condition is not "
        "allowed\nA. S=0, R=0\nB. S=0"
    ),
    "mmlu_dev_elementary_mathematics_4": (
        " B\n\nWhich expression is equivalent to 12 x 15?\nA. (12 x 10) + (12 x "
    ),
    "mmlu_dev_formal_logic_0": (
        " C\n\nSelect the best translation into predicate logic: Some people drive "
        "on Mars.\nA. (∃x)(Px & Dx)\nB. (∃"
    ),
    "mmlu_dev_global_facts_4": (
        " A\n\nIn the last 20 years, the proportion of the world population living "
        "in extreme poverty has... *\nA. almost doubled\nB. remained"
    ),
    "mmlu_dev_high_school_biology_0": (
        " A\n\nWhich of the following is not a way to form recombinant DNA?\n"
        "A. Translation\nB. Conjugation\nC. Specialized transduction\nD."
    ),
    "mmlu_dev_high_school_chemistry_0": (
        " C\n\nWhich of the following is considered a base anhydride?\n"
        "A. NaOH\nB. Na2O\nC. Na2SO4\nD."
    ),
    "mmlu_dev_high_school_computer_science_2": (
        ' C\n\nWhat is the output of "abc"[1:] in Python 3?\n'
        "A. Error\nB. abc\nC. bc\nD."
    ),
    "mmlu_dev_high_school_geography_4": (
        " C\n\nWhich one of the following is an example of a formal region?\n"
        "A. The South\nB. The Bible Belt\nC. The Sun Belt"
    ),
    "mmlu_dev_high_school_mathematics_3": (
        " D\n\nSimplify the expression: $$\\frac{1}{2} \\cdot \\frac{1}{3} \\cdot "
        "\\frac{1}{4}"
    ),
    "mmlu_dev_high_school_physics_3": (
        " D\n\nA 100 W light bulb is connected to a 120 V outlet. What is the "
        "resistance of the light bulb?\nA"
    ),
    "mmlu_dev_high_school_psychology_4": (
        " C\n\nWhich of the following is a characteristic of a good theory?\n"
        "A. It is not testable.\nB. It is not falsifiable.\n"
    ),
    "mmlu_dev_human_aging_3": (
        " B\n\nWhich of the following is not a risk factor for heart disease?\n"
        "A. Smoking\nB. High blood pressure\nC. High cholesterol\nD"
    ),
    "mmlu_dev_logical_fallacies_3": (
        " B\n\nArguing that what is true of the whole must be true of the parts is "
        "the fallacy of...\nA. Division\nB. Composition\n"
    ),
    "mmlu_dev_machine_learning_1": (
        " A\n\nWhich of the following is not a common activation function?\n"
        "A. ReLU\nB. tanh\nC. sigmoid\nD. cosine\nAnswer"
    ),
    "mmlu_dev_marketing_0": (
        " A\nDiff: 1\nSkill: Remember\nObjective: 02-01\nAACSB: Reflective "
        "Thinking\nLearning Outcome: 02"
    ),
    "mmlu_dev_nutrition_4": (
        " B\n\nWhat is the first-line drug for patients with type 2 diabetes and "
        "cardiovascular disease, as of 2020?\nA. Ac"
    ),
    "mmlu_dev_philosophy_2": (
        " C\n\nAccording to d'Holbach, the idea of free will is _____.\n"
        "A. a necessary illusion\nB. a useful fiction\nC."
    ),
    "mmlu_dev_virology_3": (
        " D\n\nWhich of the following is not a key element of a behavioral "
        "intervention?\nA. Behavior change\nB. Behavior change theory\nC. Behavior "
        "change"
    ),
    "mmlu_dev_world_religions_1": (
        " A\n\nWhat is the Third Gem in Buddhism?\nA. The Dharma\n"
        "B. The Sangha\nC. The Buddha\nD. The Bodhisatt"
    ),
}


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
    kv_p = P(("dp", "tp")) if mesh.axis_names == ("dp", "tp") else P("tp")
    sharding = NamedSharding(mesh, kv_p)

    if seed_scale == 0.0:

        def _zeros_fn() -> jax.Array:
            return jnp.zeros(
                (1, l_tot, num_pages, page_size, 1, 4, hd), dtype=jnp.float8_e4m3fn
            )

        return jax.jit(
            jax.shard_map(_zeros_fn, mesh=mesh, in_specs=(), out_specs=kv_p)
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
        jax.shard_map(_fill_fn, mesh=mesh, in_specs=(P(),), out_specs=kv_p),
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


def _load_prompts(
    prompt_file: str | None,
    *,
    r9_greedy_file: str = "",
    max_prompts: int = 32,
) -> list[dict[str, Any]]:
    ref_by_id: dict[str, str] = dict(_R9_GREEDY_32)
    ref_tokens_by_id: dict[str, list[str]] = {}
    if r9_greedy_file and os.path.exists(r9_greedy_file):
        with open(r9_greedy_file, encoding="utf-8") as rf:
            for line in rf:
                line = line.strip()
                if not line:
                    continue
                r_row = json.loads(line)
                rid = str(r_row.get("id", ""))
                if rid and "text" in r_row:
                    ref_by_id[rid] = str(r_row["text"])
                if rid and isinstance(r_row.get("tokens"), list):
                    ref_tokens_by_id[rid] = [str(t) for t in r_row["tokens"]]

    if not prompt_file or not os.path.exists(prompt_file):
        out = [dict(p) for p in _FALLBACK_MMLU_PROMPTS]
        return out[:max_prompts] if max_prompts > 0 else out

    loaded: list[dict[str, Any]] = []
    with open(prompt_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pid = str(row.get("id", f"prompt_{len(loaded)}"))
            text = row.get("prompt") or row.get("text") or row.get("input") or ""
            if text:
                loaded.append(
                    {
                        "id": pid,
                        "prompt": text,
                        "r9_greedy": str(
                            row.get("r9_greedy") or ref_by_id.get(pid, "")
                        ),
                        "r9_tokens": ref_tokens_by_id.get(pid, []),
                    }
                )
    if loaded:
        return loaded[:max_prompts] if max_prompts > 0 else loaded
    out = [dict(p) for p in _FALLBACK_MMLU_PROMPTS]
    return out[:max_prompts] if max_prompts > 0 else out


def _make_ctrl_pt_buffers(
    mesh: Mesh,
    *,
    mr: int,
    t_step: int,
    active_reqs: int,
    max_reqs: int,
    max_seq_pages: int,
    ctx_base: int,
    page_size: int = 128,
    swa_window: int | None = None,
    max_swa_pages: int = 0,
    num_rotations: int = 32,
) -> tuple[list[jax.Array], jax.Array | None, jax.Array]:
    """Pre-stage replicated or per-DP `ctrl` and `pt_swa`/`pt_gl` device buffers."""
    is_dp = mesh.axis_names == ("dp", "tp")
    dp_size = int(mesh.shape["dp"]) if is_dp else 1
    in_sharding = NamedSharding(mesh, P("dp") if is_dp else P())
    pt_base = np.zeros((max_reqs, max_seq_pages), dtype=np.int32)
    for b in range(max_reqs):
        pt_base[b] = b * max_seq_pages + np.arange(max_seq_pages, dtype=np.int32)
    pt_np = (
        np.broadcast_to(pt_base[None, :, :], (dp_size, max_reqs, max_seq_pages)).copy()
        if is_dp
        else pt_base
    )
    pt_gl_dev = jax.device_put(pt_np, in_sharding)

    pt_swa_dev: jax.Array | None = None
    if max_swa_pages > 0 and swa_window is not None:
        s_pg = max(0, ctx_base - (swa_window - 1)) // page_size
        cols = np.arange(max_swa_pages, dtype=np.int32)
        offset = (cols - s_pg) % max_swa_pages
        logical_pg = np.minimum(s_pg + offset, max_seq_pages - 1)
        pt_swa_base = np.zeros((max_reqs, max_swa_pages), dtype=np.int32)
        for b in range(max_reqs):
            pt_swa_base[b] = b * max_seq_pages + logical_pg
        pt_swa_np = (
            np.broadcast_to(
                pt_swa_base[None, :, :], (dp_size, max_reqs, max_swa_pages)
            ).copy()
            if is_dp
            else pt_swa_base
        )
        pt_swa_dev = jax.device_put(pt_swa_np, in_sharding)

    ctrls: list[jax.Array] = []
    for k in range(num_rotations):
        pos_base = ctx_base + k * t_step
        if is_dp:
            ctrl_np = np.full((dp_size, 3, mr), -1, dtype=np.int32)
            ctrl_np[:, 2, :] = 0
            for d_i in range(dp_size):
                for b in range(active_reqs):
                    r0 = b * t_step
                    for t in range(t_step):
                        ctrl_np[d_i, 0, r0 + t] = 100 + (
                            (d_i * 1009 + b * 37 + k * 7 + t) % 1000
                        )
                        ctrl_np[d_i, 1, r0 + t] = pos_base + t
        else:
            ctrl_np = np.full((3, mr), -1, dtype=np.int32)
            ctrl_np[2, :] = 0
            for b in range(active_reqs):
                r0 = b * t_step
                for t in range(t_step):
                    ctrl_np[0, r0 + t] = 100 + ((b * 37 + k * 7 + t) % 1000)
                    ctrl_np[1, r0 + t] = pos_base + t
        ctrls.append(jax.device_put(ctrl_np, in_sharding))
    wait_arrs: list[jax.Array] = [pt_gl_dev, *ctrls]
    if pt_swa_dev is not None:
        wait_arrs.append(pt_swa_dev)
    jax.block_until_ready(wait_arrs)
    return ctrls, pt_swa_dev, pt_gl_dev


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


def _summarize_expert_hits(hits_arr: jax.Array) -> dict[str, Any]:
    """Gather `(tp, S, l_moe)` or `(tp, l_moe)` local hits across hosts."""
    hits = (
        np.asarray(multihost_utils.process_allgather(hits_arr, tiled=True))
        if jax.process_count() > 1
        else np.asarray(hits_arr)
    )
    if hits.ndim == 2:
        hits = hits[:, None, :]
    # Shape: (n_steps, tp, l_moe).
    hits_s = np.transpose(hits, (1, 0, 2))
    step_busiest_sums = hits_s.max(axis=1).sum(axis=1)
    step_own_sums = hits_s.sum(axis=2)  # (n_steps, tp)
    layer_mean = hits_s.mean(axis=(0, 1))
    layer_max_mean = hits_s.max(axis=1).mean(axis=0)
    mean_sum = float(layer_mean.sum())
    max_sum = float(layer_max_mean.sum())
    return {
        "tp": int(hits_s.shape[1]),
        "l_moe": int(hits_s.shape[2]),
        "num_sampled_steps": int(hits_s.shape[0]),
        "own_sum_min": float(step_own_sums.min()),
        "own_sum_mean": float(step_own_sums.mean()),
        "own_sum_max": float(step_own_sums.max()),
        "per_layer_own_mean_sum": mean_sum,
        "per_layer_busiest_max_sum": max_sum,
        "per_step_busiest_sum_p50": float(np.median(step_busiest_sums)),
        "per_step_busiest_sum_max": float(step_busiest_sums.max()),
        "per_layer_own_mean": float(layer_mean.mean()),
        "per_layer_busiest_mean": float(layer_max_mean.mean()),
        "skew_ratio": float(max_sum / max(mean_sum, 1e-9)),
        "per_layer_busiest_max": [int(x) for x in hits_s.max(axis=(0, 1))],
        "per_layer_own_mean_by_layer": [round(float(x), 3) for x in layer_mean],
    }


def _inspect_logit_divergence(
    logits_1d: np.ndarray, r9_id: int, tok_obj: Any
) -> dict[str, Any]:
    """Return top-1 vs top-2 margin and stock token rank on a 1D vocab vector."""
    n_vocab = int(logits_1d.shape[0])
    top2_cand = np.argpartition(logits_1d, -2)[-2:]
    sorted_2 = sorted(
        (int(idx) for idx in top2_cand),
        key=lambda i: (-float(logits_1d[i]), i),
    )
    top1_id, top2_id = sorted_2[0], sorted_2[1]
    top1_val = float(logits_1d[top1_id])
    top2_val = float(logits_1d[top2_id])
    r9_val = float(logits_1d[r9_id])
    r9_rank = (
        int(
            np.sum(
                (logits_1d > r9_val)
                | ((logits_1d == r9_val) & (np.arange(n_vocab) < r9_id))
            )
        )
        + 1
    )
    return {
        "mk_top1_id": top1_id,
        "mk_top1_token": tok_obj.decode([top1_id], skip_special_tokens=False),
        "mk_top1_logit": top1_val,
        "mk_top2_id": top2_id,
        "mk_top2_token": tok_obj.decode([top2_id], skip_special_tokens=False),
        "mk_top2_logit": top2_val,
        "top1_top2_margin": top1_val - top2_val,
        "r9_token_id": r9_id,
        "r9_token": tok_obj.decode([r9_id], skip_special_tokens=False),
        "r9_logit": r9_val,
        "r9_rank_in_mk": r9_rank,
        "r9_is_mk_top2": r9_id == top2_id,
    }


def _resolve_r9_ids(p_item: dict[str, Any], tok_obj: Any) -> list[int]:
    ref_tokens = p_item.get("r9_tokens") or []
    if ref_tokens:
        mapped = [tok_obj.token_to_id(t) for t in ref_tokens]
        if all(tid is not None for tid in mapped):
            return [int(tid) for tid in mapped]
    ref_text = str(p_item.get("r9_greedy", ""))
    return (
        list(tok_obj.encode(ref_text, add_special_tokens=False).ids) if ref_text else []
    )


def _compare_aux_states(
    mk_aux_layers: tuple[int, ...],
    mk_aux: np.ndarray,
    stock_aux_file: str,
    prompt_id: str,
) -> dict[str, Any]:
    """Compare captured `(n_aux, n_tok, h)` against a saved stock `.npz` dump."""
    if not stock_aux_file or not os.path.exists(stock_aux_file):
        return {"status": "not_provided"}
    data = np.load(stock_aux_file)
    if "aux" not in data:
        return {"status": "missing_aux_key", "path": stock_aux_file}
    ref_aux = np.asarray(data["aux"], dtype=np.float32)
    ref_layers = (
        [int(x) for x in data["aux_layers"].tolist()]
        if "aux_layers" in data
        else list(mk_aux_layers)
    )
    mk_by_layer = {layer_i: mk_aux[idx] for idx, layer_i in enumerate(mk_aux_layers)}
    n_tok = int(min(mk_aux.shape[1], ref_aux.shape[1]))
    per_layer: list[dict[str, Any]] = []
    for ref_idx, layer_i in enumerate(ref_layers):
        if layer_i not in mk_by_layer or n_tok <= 0:
            continue
        got = mk_by_layer[layer_i][:n_tok].astype(np.float32)
        ref = ref_aux[ref_idx, :n_tok]
        diff = got - ref
        ref_norm = float(np.linalg.norm(ref))
        rel_l2 = float(np.linalg.norm(diff) / (ref_norm + 1e-8))
        max_abs = float(np.max(np.abs(diff)))
        cos = float(
            np.sum(got * ref) / ((float(np.linalg.norm(got)) * ref_norm) + 1e-12)
        )
        per_layer.append(
            {
                "layer": int(layer_i),
                "rel_l2": rel_l2,
                "max_abs": max_abs,
                "cosine": cos,
            }
        )
    return {
        "status": "ok" if per_layer else "layer_mismatch",
        "prompt_id": prompt_id,
        "compared_tokens": n_tok,
        "layers": per_layer,
    }


def _run_greedy_sanity(
    mesh: Mesh,
    cfg: ErgoMegakernelConfig,
    weights: dict[str, jax.Array],
    compiled_r4: Any,
    tokenizer_path: str,
    prompts: list[dict[str, Any]],
    *,
    num_pages: int,
    max_seq_pages: int,
    page_size: int,
    greedy_tokens: int,
    stock_aux_file: str = "",
) -> tuple[bool, list[dict[str, Any]], dict[str, Any], dict[str, Any], jax.Array]:
    """Verify greedy generation on real weights and log top-2 divergence margins."""
    from tokenizers import Tokenizer

    tok_obj = Tokenizer.from_file(tokenizer_path)
    is_dp = mesh.axis_names == ("dp", "tp")
    dp_size = int(mesh.shape["dp"]) if is_dp else 1
    in_sharding = NamedSharding(mesh, P("dp") if is_dp else P())
    tp_sharding = NamedSharding(mesh, P(("dp", "tp")) if is_dp else P("tp"))
    mr = 8
    t_step = 4
    kv_caches = _allocate_kv_caches(
        mesh, cfg, num_pages=num_pages, page_size=page_size, seed_scale=0.0, seed=0
    )

    slice_logits_row = jax.jit(
        lambda lg, idx: jax.lax.dynamic_index_in_dim(lg, idx, axis=1, keepdims=False),
        out_shardings=tp_sharding,
    )

    def _gather_logits_1d(lg_arr: jax.Array, row_idx: int) -> np.ndarray:
        row_sh = slice_logits_row(lg_arr, jnp.int32(row_idx))
        gathered = (
            np.asarray(multihost_utils.process_allgather(row_sh, tiled=True))
            if jax.process_count() > 1
            else np.asarray(row_sh)
        )
        if is_dp:
            tp_a = int(mesh.shape["tp"])
            gathered = gathered[:tp_a]
        return gathered.reshape(-1).astype(np.float32)[: cfg.vocab_size]

    def _check_divergence(
        pos_idx: int,
        chosen_id: int,
        r9_seq: list[int],
        lg_tensor: jax.Array,
        row_idx: int,
    ) -> dict[str, Any] | None:
        if pos_idx >= len(r9_seq):
            return None
        r9_id = int(r9_seq[pos_idx])
        if chosen_id == r9_id:
            return None
        tp_rank_cnt = int(lg_tensor.shape[0]) // dp_size
        has_full = tp_rank_cnt * int(lg_tensor.shape[2]) >= cfg.vocab_size
        info: dict[str, Any] = {
            "pos": pos_idx,
            "mk_token_id": chosen_id,
            "r9_token_id": r9_id,
        }
        if has_full:
            logits_1d = _gather_logits_1d(lg_tensor, row_idx)
            info.update(_inspect_logit_divergence(logits_1d, r9_id, tok_obj))
        return info

    pt_base = np.arange(max_seq_pages, dtype=np.int32)[None, :]
    pt_np = (
        np.broadcast_to(pt_base[None, :, :], (dp_size, 1, max_seq_pages)).copy()
        if is_dp
        else pt_base
    )
    pt_dev = jax.device_put(pt_np, in_sharding)

    results: list[dict[str, Any]] = []
    all_ok = True
    capture_aux = bool(stock_aux_file and os.path.exists(stock_aux_file))
    p0_aux_chunks: list[np.ndarray] = []

    for p_idx, p_item in enumerate(prompts):
        kv_caches.delete()
        gc.collect()
        kv_caches = _allocate_kv_caches(
            mesh, cfg, num_pages=num_pages, page_size=page_size, seed_scale=0.0, seed=0
        )

        prompt_ids = tok_obj.encode(p_item["prompt"], add_special_tokens=False).ids
        if len(prompt_ids) + greedy_tokens + t_step >= max_seq_pages * page_size:
            raise ValueError(f"Prompt too long for max_seq_pages={max_seq_pages}")

        r9_ids = _resolve_r9_ids(p_item, tok_obj)
        ref_text = str(p_item.get("r9_greedy", ""))
        first_div: dict[str, Any] | None = None

        finite_ok = True
        next_id = 0
        last_lg: jax.Array | None = None
        last_valid = 0
        for off in range(0, len(prompt_ids), t_step):
            chunk = prompt_ids[off : off + t_step]
            valid = len(chunk)
            ctrl_np = np.full((3, mr), -1, dtype=np.int32)
            ctrl_np[2, :] = 0
            ctrl_np[0, :valid] = chunk
            ctrl_np[1, :valid] = np.arange(off, off + valid, dtype=np.int32)
            ctrl_in = (
                np.broadcast_to(ctrl_np[None, :, :], (dp_size, 3, mr)).copy()
                if is_dp
                else ctrl_np
            )
            ctrl_dev = jax.device_put(ctrl_in, in_sharding)
            res = compiled_r4(ctrl_dev, pt_dev, weights, kv_caches)
            tok_arr, kv_caches, aux_arr, lg_arr = res[0], res[1], res[2], res[3]
            jax.block_until_ready((tok_arr, kv_caches, aux_arr, lg_arr))
            ctrl_dev.delete()
            if not _check_aux_finite_global(aux_arr):
                finite_ok = False
                break
            if capture_aux and p_idx == 0 and jax.process_index() == 0:
                p0_aux_chunks.append(
                    np.asarray(aux_arr.addressable_shards[0].data)[0, :, :valid]
                )
            local_tok = np.asarray(tok_arr.addressable_shards[0].data)[0, :mr]
            next_id = int(local_tok[valid - 1])
            last_lg = lg_arr
            last_valid = valid

        gen_ids: list[int] = []
        pos = len(prompt_ids)
        if finite_ok:
            if not (0 <= next_id < cfg.vocab_size):
                finite_ok = False
            else:
                if last_lg is not None:
                    first_div = _check_divergence(
                        0, next_id, r9_ids, last_lg, last_valid - 1
                    )
                gen_ids.append(next_id)
                for _ in range(greedy_tokens - 1):
                    ctrl_np = np.full((3, mr), -1, dtype=np.int32)
                    ctrl_np[2, :] = 0
                    ctrl_np[0, 0] = next_id
                    ctrl_np[1, 0] = pos
                    ctrl_in = (
                        np.broadcast_to(ctrl_np[None, :, :], (dp_size, 3, mr)).copy()
                        if is_dp
                        else ctrl_np
                    )
                    ctrl_dev = jax.device_put(ctrl_in, in_sharding)
                    res = compiled_r4(ctrl_dev, pt_dev, weights, kv_caches)
                    tok_arr, kv_caches, aux_arr, lg_arr = res[0], res[1], res[2], res[3]
                    jax.block_until_ready((tok_arr, kv_caches, aux_arr, lg_arr))
                    ctrl_dev.delete()
                    if not _check_aux_finite_global(aux_arr):
                        finite_ok = False
                        break
                    if capture_aux and p_idx == 0 and jax.process_index() == 0:
                        p0_aux_chunks.append(
                            np.asarray(aux_arr.addressable_shards[0].data)[0, :, :1]
                        )
                    local_tok = np.asarray(tok_arr.addressable_shards[0].data)[0, :mr]
                    next_id = int(local_tok[0])
                    if not (0 <= next_id < cfg.vocab_size):
                        finite_ok = False
                        break
                    if first_div is None:
                        first_div = _check_divergence(
                            len(gen_ids), next_id, r9_ids, lg_arr, 0
                        )
                    gen_ids.append(next_id)
                    pos += 1

        gen_text = tok_obj.decode(gen_ids, skip_special_tokens=False)
        garbled = (not finite_ok) or _is_garbled_text(gen_text, gen_ids)
        if garbled:
            all_ok = False

        prefix_tok_match = 0
        for a, b in zip(gen_ids, r9_ids):
            if a != b:
                break
            prefix_tok_match += 1

        rec: dict[str, Any] = {
            "id": p_item["id"],
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "r9_tokens_len": len(r9_ids),
            "finite_ok": finite_ok,
            "garbled": garbled,
            "first_token_match_r9": bool(
                gen_ids and r9_ids and gen_ids[0] == r9_ids[0]
            ),
            "prefix_token_match_r9": prefix_tok_match,
            "first_divergence": first_div,
            "generated_text": gen_text,
            "r9_greedy_text": ref_text,
            "generated_ids": gen_ids,
        }
        results.append(rec)
        div_str = ""
        if first_div and "top1_top2_margin" in first_div:
            div_str = (
                f" div@{first_div['pos']}(margin={first_div['top1_top2_margin']:.4f},"
                f"r9_rank={first_div['r9_rank_in_mk']},"
                f"r9_top2={first_div['r9_is_mk_top2']})"
            )
        _log(
            f"[sanity] {p_item['id']}: finite={finite_ok} garbled={garbled} "
            f"first_tok_match={rec['first_token_match_r9']} "
            f"prefix_match={prefix_tok_match}/{len(gen_ids)}{div_str}"
        )

    margins = [
        float(r["first_divergence"]["top1_top2_margin"])
        for r in results
        if r["first_divergence"] and "top1_top2_margin" in r["first_divergence"]
    ]
    r9_refs = [r for r in results if r["r9_greedy_text"]]
    sanity_summary = {
        "num_prompts": len(results),
        "finite_ok_count": sum(1 for r in results if r["finite_ok"]),
        "coherent_count": sum(1 for r in results if not r["garbled"]),
        "r9_ref_count": len(r9_refs),
        "first_token_agree_r9": sum(1 for r in r9_refs if r["first_token_match_r9"]),
        "exact_full_match_r9": sum(
            1
            for r in r9_refs
            if r["generated_tokens"] > 0
            and r["r9_tokens_len"] > 0
            and r["prefix_token_match_r9"]
            >= min(greedy_tokens, r["generated_tokens"], r["r9_tokens_len"])
            and r["first_divergence"] is None
        ),
        "diverged_count": sum(1 for r in r9_refs if r["first_divergence"] is not None),
        "div_r9_is_top2_count": sum(
            1
            for r in results
            if r["first_divergence"] and r["first_divergence"].get("r9_is_mk_top2")
        ),
        "div_max_margin": max(margins) if margins else 0.0,
        "div_median_margin": float(statistics.median(margins)) if margins else 0.0,
    }
    _log(f"[sanity-summary] {json.dumps(sanity_summary)}")

    aux_compare: dict[str, Any] = {"status": "not_provided"}
    if capture_aux and jax.process_index() == 0 and p0_aux_chunks:
        mk_aux_cat = np.concatenate(p0_aux_chunks, axis=1)
        aux_compare = _compare_aux_states(
            cfg.aux_layers, mk_aux_cat, stock_aux_file, prompts[0]["id"]
        )
        _log(f"[sanity-aux] {json.dumps(aux_compare)}")

    pt_dev.delete()
    return all_ok, results, sanity_summary, aux_compare, kv_caches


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
    num_pages = int(kv_caches.shape[2])
    kv_caches.delete()
    gc.collect()
    kv_caches = _allocate_kv_caches(
        mesh, cfg, num_pages=num_pages, page_size=page_size, seed_scale=0.25, seed=17
    )

    max_swa_pages = swa_page_table_width(cfg.local_attention_window, t_step, page_size)
    ctrls, pt_swa_dev, pt_gl_dev = _make_ctrl_pt_buffers(
        mesh,
        mr=mr,
        t_step=t_step,
        active_reqs=active_reqs,
        max_reqs=max_reqs,
        max_seq_pages=max_seq_pages,
        ctx_base=ctx_base,
        page_size=page_size,
        swa_window=cfg.local_attention_window,
        max_swa_pages=max_swa_pages,
    )
    assert pt_swa_dev is not None
    n_rot = len(ctrls)
    tok = None
    aux = None
    hits_steps: list[jax.Array] = []

    for w_idx in range(warmup_steps):
        res = compiled(ctrls[w_idx % n_rot], pt_swa_dev, pt_gl_dev, weights, kv_caches)
        tok, kv_caches, aux = res[0], res[1], res[2]
    assert tok is not None and aux is not None
    jax.block_until_ready((tok, kv_caches, aux))
    _sync_all(f"pre_{tag}")

    times_ms: list[float] = []
    for s_idx in range(bench_steps):
        ctrl_i = ctrls[s_idx % n_rot]
        t0 = time.perf_counter()
        res = compiled(ctrl_i, pt_swa_dev, pt_gl_dev, weights, kv_caches)
        tok, kv_caches, aux = res[0], res[1], res[2]
        if len(res) >= 5 and len(hits_steps) < n_rot:
            hits_steps.append(res[4])
        jax.block_until_ready((tok, kv_caches, aux))
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    _sync_all(f"post_{tag}")
    finite_ok = _check_aux_finite_global(aux)
    stats: dict[str, Any] = summarize_step_times_ms(times_ms)
    is_dp = mesh.axis_names == ("dp", "tp")
    dp_size = int(mesh.shape["dp"]) if is_dp else 1
    stats["ctx_base"] = float(ctx_base)
    stats["active_tokens"] = float(active_reqs * t_step)
    stats["active_tokens_e"] = float(active_reqs * t_step * dp_size)
    stats["mr"] = float(mr)
    stats["mr_e"] = float(mr * dp_size)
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
    if hits_steps:
        hits_p = P(("dp", "tp")) if is_dp else P("tp")
        stacked_hits = jax.jit(
            lambda xs: jnp.stack(xs, axis=1),
            out_shardings=NamedSharding(mesh, hits_p),
        )(hits_steps)
        eh = _summarize_expert_hits(stacked_hits)
        stats["expert_hits"] = eh
        _log(
            f"[hits] {tag} ({eh['num_sampled_steps']} steps): own_sum(min/mean/max)="
            f"{eh['own_sum_min']:.0f}/{eh['own_sum_mean']:.1f}/{eh['own_sum_max']:.0f} "
            f"| busiest_sum(mean/p50/max)={eh['per_layer_busiest_max_sum']:.1f}/"
            f"{eh['per_step_busiest_sum_p50']:.0f}/"
            f"{eh['per_step_busiest_sum_max']:.0f} "
            f"| skew={eh['skew_ratio']:.2f}x"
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
                    res_x = compiled(
                        ctrls[x_idx % n_rot], pt_swa_dev, pt_gl_dev, weights, kv_caches
                    )
                    tok, kv_caches, aux = res_x[0], res_x[1], res_x[2]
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
    pt_swa_dev.delete()
    pt_gl_dev.delete()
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
    is_dp = mesh.axis_names == ("dp", "tp")
    tp = int(mesh.shape["tp"]) if is_dp else mesh.size
    ep = mesh.size
    cfg.validate(tp, page_size, ep_size=ep)
    sp_nr = NamedSharding(mesh, P("tp"))
    sp_ep = NamedSharding(mesh, P(("dp", "tp"))) if is_dp else sp_nr
    h = cfg.hidden_size
    nh = cfg.num_attention_heads // tp
    qkv_w = (nh + 2) * cfg.head_dim
    l_tot = cfg.num_hidden_layers
    l_dense = cfg.num_dense_blocks
    l_moe = cfg.num_moe_layers
    er = cfg.num_experts // ep
    i_moe = cfg.moe_intermediate_size
    is_r = cfg.shared_intermediate_size // tp
    i_dense_r = cfg.first_dense_intermediate_size // tp if l_dense > 0 else 128
    v_r = cfg.vocab_size // tp
    is_mxfp4 = cfg.quantization == "mxfp4"

    w_specs = {
        "emb": jax.ShapeDtypeStruct((tp, v_r, h), jnp.float32, sharding=sp_nr),
        "lmw": jax.ShapeDtypeStruct((tp, h, v_r), jnp.bfloat16, sharding=sp_nr),
        "fnorm": jax.ShapeDtypeStruct((tp, h), jnp.float32, sharding=sp_nr),
        "wqkv": jax.ShapeDtypeStruct(
            (tp, l_tot, h, qkv_w), jnp.bfloat16, sharding=sp_nr
        ),
        "wo": jax.ShapeDtypeStruct(
            (tp, l_tot, nh * cfg.head_dim, h), jnp.bfloat16, sharding=sp_nr
        ),
        "smalls": jax.ShapeDtypeStruct((tp, l_tot, 9, h), jnp.float32, sharding=sp_nr),
        "qk_norms": jax.ShapeDtypeStruct(
            (tp, l_tot, 2, cfg.head_dim), jnp.float32, sharding=sp_nr
        ),
        "dense_up": jax.ShapeDtypeStruct(
            (tp, max(1, l_dense), h if l_dense > 0 else 8, i_dense_r),
            jnp.bfloat16,
            sharding=sp_nr,
        ),
        "dense_down": jax.ShapeDtypeStruct(
            (tp, max(1, l_dense), i_dense_r, h if l_dense > 0 else 128),
            jnp.bfloat16,
            sharding=sp_nr,
        ),
        "sh_up": jax.ShapeDtypeStruct(
            (tp, l_moe, h, is_r), jnp.bfloat16, sharding=sp_nr
        ),
        "sh_down": jax.ShapeDtypeStruct(
            (tp, l_moe, is_r, h), jnp.bfloat16, sharding=sp_nr
        ),
        "router_w": jax.ShapeDtypeStruct(
            (tp, l_moe, h, cfg.num_experts), jnp.float32, sharding=sp_nr
        ),
        "router_bias": jax.ShapeDtypeStruct(
            (tp, l_moe, cfg.num_experts), jnp.float32, sharding=sp_nr
        ),
        "expert_scale": jax.ShapeDtypeStruct(
            (ep, l_moe, er, h), jnp.float32, sharding=sp_ep
        ),
        "e_up": jax.ShapeDtypeStruct(
            (ep, l_moe, er, h, i_moe),
            jnp.float4_e2m1fn if is_mxfp4 else jnp.bfloat16,
            sharding=sp_ep,
        ),
        "e_down": jax.ShapeDtypeStruct(
            (ep, l_moe, er, i_moe, h),
            jnp.float4_e2m1fn if is_mxfp4 else jnp.bfloat16,
            sharding=sp_ep,
        ),
        "e_up_s": jax.ShapeDtypeStruct(
            (ep, l_moe, er, h // 32, 1, i_moe) if is_mxfp4 else (ep, 1, 1, 8, 1, 128),
            jnp.float32,
            sharding=sp_ep,
        ),
        "e_down_s": jax.ShapeDtypeStruct(
            (ep, l_moe, er, i_moe // 32, 1, h) if is_mxfp4 else (ep, 1, 1, 8, 1, 128),
            jnp.float32,
            sharding=sp_ep,
        ),
    }
    kv_spec = jax.ShapeDtypeStruct(
        (ep, l_tot, num_pages, page_size, 1, 4, cfg.head_dim),
        jnp.float8_e4m3fn,
        sharding=sp_ep,
    )
    return w_specs, kv_spec


def _allocate_random_weights(
    mesh: Mesh, cfg: ErgoMegakernelConfig, *, seed: int = 123
) -> dict[str, jax.Array]:
    """Allocate synthetic MXFP4/BF16/F32 weights directly on TPU HBM via PRNG."""
    is_dp = mesh.axis_names == ("dp", "tp")
    tp_a = int(mesh.shape["tp"]) if is_dp else mesh.size
    w_specs, _ = _build_weight_and_kv_specs(mesh, cfg, num_pages=4, page_size=128)
    sp_nr = NamedSharding(mesh, P("tp"))
    sp_ep = NamedSharding(mesh, P(("dp", "tp"))) if is_dp else sp_nr
    out_specs = {
        k: (P(("dp", "tp")) if (is_dp and k in _EXPERT_WT_KEYS) else P("tp"))
        for k in w_specs
    }
    out_shardings = {k: (sp_ep if k in _EXPERT_WT_KEYS else sp_nr) for k in w_specs}

    def _init_shard() -> dict[str, jax.Array]:
        tp_rank = jax.lax.axis_index("tp")
        ep_rank = jax.lax.axis_index("dp") * tp_a + tp_rank if is_dp else tp_rank
        key_nr = jax.random.fold_in(jax.random.PRNGKey(seed), tp_rank)
        key_ep = jax.random.fold_in(jax.random.PRNGKey(seed + 10_000), ep_rank)
        res: dict[str, jax.Array] = {}
        for idx, (k, spec) in enumerate(w_specs.items()):
            base_key = key_ep if k in _EXPERT_WT_KEYS else key_nr
            subk = jax.random.fold_in(base_key, idx)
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
                arr = jnp.full(loc_shape, 0.125, dtype=jnp.float32)
            elif spec.dtype == jnp.float4_e2m1fn:
                u8_shape = (1, *spec.shape[1:-1], spec.shape[-1] // 2)
                u8_arr = jax.random.randint(subk, u8_shape, 0, 256, dtype=jnp.uint8)
                arr = jax.lax.bitcast_convert_type(u8_arr, jnp.float4_e2m1fn).reshape(
                    loc_shape
                )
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
    p.add_argument("--r9-greedy-file", type=str, default="")
    p.add_argument("--max-sanity-prompts", type=int, default=32)
    p.add_argument("--stock-aux-file", type=str, default="")
    p.add_argument("--aux-layers", type=str, default="")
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
    p.add_argument("--skip-comm", action="store_true")
    p.add_argument("--uniform-routing", action="store_true")
    p.add_argument("--comm-ablation", action="store_true")
    p.add_argument("--row-buckets", type=str, default="")
    p.add_argument("--max-seq-pages", type=int, default=72)
    p.add_argument("--ctx-len", type=int, default=None)
    p.add_argument("--page-size", type=int, default=128)
    p.add_argument("--vmem-limit-mib", type=int, default=62)
    p.add_argument("--k-tile", type=int, default=1024)
    p.add_argument("--n-tile", type=int, default=1024)
    p.add_argument("--expert-k-tile", type=int, default=None)
    p.add_argument("--expert-n-tile", type=int, default=None)
    p.add_argument("--expert-buffer-count", type=int, default=3)
    p.add_argument(
        "--expert-body",
        type=str,
        default="r5",
        choices=("r1", "r5"),
    )
    p.add_argument("--expert-only", action="store_true")
    p.add_argument(
        "--expert-only-body",
        type=str,
        default="all",
        choices=("all", "r1", "r5", "baseline"),
    )
    p.add_argument("--expert-only-iters", type=int, default=200)
    p.add_argument("--expert-only-rows", type=str, default="1,2,4,8,16")
    p.add_argument("--expert-only-occupancy", type=str, default="1,4,8")
    p.add_argument("--capture-xprof", action="store_true")
    p.add_argument("--xprof-steps", type=int, default=5)
    p.add_argument(
        "--layout",
        type=str,
        default="tp",
        choices=("tp", "dp4"),
    )
    p.add_argument("--skip-greedy", action="store_true")
    p.add_argument("--random-weights", action="store_true")
    p.add_argument("--dry-run-cpu", action="store_true")
    return p.parse_args(argv)


def _compile_expert_only_case(
    cfg: ErgoMegakernelConfig,
    *,
    body: str,
    rows: int,
    mr: int,
    n_act: int,
    n_pool_exp: int,
    n_iters: int,
    ek_u: int,
    en_u: int,
    ek_d: int,
    en_d: int,
    nbe: int,
    use_alias: bool,
    interpret: Any,
    vmem_limit_mib: int,
    tag: str,
) -> Any:
    """Compile one isolated `(body, rows, mr, n_act)` expert GEMM-pair loop."""
    from jax import lax
    from jax.experimental import pallas as pl

    from vllm_torchtpu.megakernel.core.ops import BF16, F32, I32, round_bf16

    h = cfg.hidden_size
    i_moe = cfg.moe_intermediate_size
    is_baseline = body == "baseline"
    is_r5 = body == "r5"
    compact_vreg = is_r5 and rows <= 4
    eff_rows = rows if is_r5 else mr
    wu_bytes = pool_alias.storage_size((ek_u // 2, en_u), jnp.uint8) if use_alias else 0
    wd_bytes = pool_alias.storage_size((ek_d // 2, en_d), jnp.uint8) if use_alias else 0
    su_bytes = pool_alias.storage_size((ek_u // 32, 8, en_u), F32) if use_alias else 0
    sd_bytes = pool_alias.storage_size((ek_d // 32, 8, en_d), F32) if use_alias else 0
    slot_w_bytes = max(wu_bytes, wd_bytes)
    slot_s_bytes = max(su_bytes, sd_bytes)
    slot_s_chunks = slot_s_bytes // 4096

    scr_shapes: list[Any] = [
        pltpu.VMEM((mr, h), BF16),
        pltpu.VMEM((mr, i_moe), BF16),
        pltpu.VMEM((mr, h), F32),
        pltpu.VMEM((mr, h), F32),
        pltpu.VMEM((h,), F32),
        pltpu.SemaphoreType.DMA((nbe,)),
        pltpu.SemaphoreType.DMA((nbe,)),
        pltpu.SemaphoreType.DMA((1,)),
    ]
    if is_baseline:
        scr_shapes.extend(
            [
                pltpu.VMEM((nbe, ek_u // 2, en_u), jnp.uint8),
                pltpu.VMEM((nbe, ek_u // 32, en_u), jnp.uint8),
                pltpu.VMEM((nbe, ek_d // 2, en_d), jnp.uint8),
                pltpu.VMEM((nbe, ek_d // 32, en_d), jnp.uint8),
            ]
        )
    elif use_alias:
        scr_shapes.extend(
            [
                pltpu.VMEM((nbe, slot_w_bytes // 4096, 32, 128), jnp.uint8),
                pltpu.VMEM((nbe * slot_s_chunks, 8, 128), F32),
            ]
        )
    else:
        scr_shapes.extend(
            [
                pltpu.VMEM((nbe, ek_u, en_u), jnp.float4_e2m1fn),
                pltpu.VMEM((nbe, ek_u // 32, 1, en_u), F32),
                pltpu.VMEM((nbe, ek_d, en_d), jnp.float4_e2m1fn),
                pltpu.VMEM((nbe, ek_d // 32, 1, en_d), F32),
            ]
        )

    def _bench_kernel(
        xr: Any,
        up_r: Any,
        ups_r: Any,
        dn_r: Any,
        dns_r: Any,
        es_r: Any,
        or_: Any,
        *scrs: Any,
    ) -> None:
        x_v, mid_v, y_v, acc_v, es_v, ew_sem, es_sem, exps_sem = scrs[:8]
        x_v[...] = xr[...]

        def _gemm(
            mat_x: jax.Array,
            wh: Any,
            sh: Any,
            wb: Any,
            sb: Any,
            e_idx: Any,
            k_tot: int,
            n_tot: int,
            ek: int,
            en: int,
            wm_b: int,
            sm_b: int,
            out_r: Any | None,
            do_relu2: bool,
        ) -> jax.Array | None:
            out_rows = mat_x.shape[0]
            nc_tot = n_tot // en
            kc_tot = k_tot // ek
            n_t = nc_tot * kc_tot
            wh_u8 = wh.bitcast(jnp.uint8) if (use_alias and not is_baseline) else wh
            wc = wm_b // 4096
            sc = sm_b // 4096

            def _refs(sl_i: int) -> tuple[Any, Any]:
                if (not is_baseline) and use_alias:
                    s0 = sl_i * slot_s_chunks
                    w_v = pool_alias.view(
                        scrs[8].at[sl_i, :wc], (ek // 2, en), jnp.uint8
                    )
                    s_v = pool_alias.view(
                        scrs[9].at[s0 : s0 + sc], (ek // 32, 8, en), F32
                    )
                    return w_v, s_v
                return wb.at[sl_i], sb.at[sl_i]

            def _cp(t_i: int, sl_i: int, *, wait: bool) -> None:
                t_nc = t_i // kc_tot
                t_kc = t_i % kc_tot
                wsl, ssl = _refs(sl_i)
                packed_k = is_baseline or use_alias
                k0 = t_kc * (ek // 2) if packed_k else t_kc * ek
                kl = ek // 2 if packed_k else ek
                cpw = pltpu.make_async_copy(
                    wh_u8.at[e_idx, pl.ds(k0, kl), pl.ds(t_nc * en, en)],
                    wsl,
                    ew_sem.at[sl_i],
                )
                if is_baseline:
                    cps = pltpu.make_async_copy(
                        sh.at[
                            e_idx,
                            pl.ds(t_kc * (ek // 32), ek // 32),
                            pl.ds(t_nc * en, en),
                        ],
                        ssl,
                        es_sem.at[sl_i],
                    )
                else:
                    s_hbm_sl = sh.at[
                        e_idx,
                        pl.ds(t_kc * (ek // 32), ek // 32),
                        :1,
                        pl.ds(t_nc * en, en),
                    ]
                    cps = pltpu.make_async_copy(
                        s_hbm_sl,
                        ssl.at[:, :1, :] if use_alias else ssl,
                        es_sem.at[sl_i],
                    )
                if wait:
                    cpw.wait()
                    cps.wait()
                else:
                    cpw.start()
                    cps.start()

            for it in range(min(nbe, n_t)):
                _cp(it, it, wait=False)
            out_chunks: list[jax.Array] = []
            si = 0
            for nc in range(nc_tot):
                acc: Any = (
                    jnp.zeros((out_rows, en), F32)
                    if (is_baseline or kc_tot > 1)
                    else None
                )
                for kc in range(kc_tot):
                    sl = si % nbe
                    _cp(si, sl, wait=True)
                    wsl, ssl = _refs(sl)
                    x_sl = mat_x[:, kc * ek : (kc + 1) * ek]
                    if is_baseline:
                        w_bf = pltpu.bitcast(wb[sl], jnp.float4_e2m1fn).astype(BF16)
                        u = sb[sl].astype(I32)
                        bits = jnp.where(u == 0, jnp.int32(1 << 22), u << 23)
                        sc_b = lax.bitcast_convert_type(bits, F32).astype(BF16)
                        w_tile = (
                            w_bf.reshape(ek // 32, 32, en) * sc_b[:, None, :]
                        ).reshape(ek, en)
                        t_acc = jnp.dot(x_sl, w_tile, preferred_element_type=F32)
                    else:
                        if is_r5:
                            wfp4_src = (
                                wsl.bitcast(jnp.float4_e2m1fn)
                                if use_alias
                                else wb.at[sl]
                            )
                            sc_src = ssl if use_alias else sb.at[sl]
                            t_acc = _r5_mxfp4_chunked_dot(
                                x_sl, wfp4_src, sc_src, ek, en
                            )
                        else:
                            wfp4 = (
                                wsl.bitcast(jnp.float4_e2m1fn)[...]
                                if use_alias
                                else wb[sl]
                            )
                            sc_bf = (
                                ssl[:, pl.ds(0, 32, 0), :].astype(BF16)
                                if use_alias
                                else jnp.broadcast_to(
                                    sb[sl].astype(BF16), (ek // 32, 32, en)
                                )
                            )
                            t_acc = _dequant_mxfp4_chunked_dot(
                                x_sl, wfp4, sc_bf, ek, en
                            )
                    acc = t_acc if acc is None else (acc + t_acc)
                    if si + nbe < n_t:
                        _cp(si + nbe, sl, wait=False)
                    si += 1
                val = _relu2_bf16(acc) if do_relu2 else round_bf16(acc)
                if out_r is not None:
                    out_r[:, nc * en : (nc + 1) * en] = val
                else:
                    out_chunks.append(val)
            if out_r is None:
                return (
                    out_chunks[0]
                    if len(out_chunks) == 1
                    else jnp.concatenate(out_chunks, axis=1)
                )
            return None

        def _iter_fn(it_i: Any, _: Any) -> None:
            acc_v[...] = jnp.zeros((mr, h), F32)
            x_cur = x_v[...]
            x_act = x_cur[:eff_rows] if compact_vreg else x_cur

            def _one_exp(e_i: Any, _e: Any) -> None:
                e_idx = jax.lax.rem(it_i * n_act + e_i, n_pool_exp)
                pltpu.make_async_copy(es_r.at[e_idx], es_v, exps_sem.at[0]).start()
                use_sep_buf = is_baseline or not use_alias
                mid_act = _gemm(
                    x_act,
                    up_r,
                    ups_r,
                    scrs[8] if use_sep_buf else None,
                    scrs[9] if use_sep_buf else None,
                    e_idx,
                    h,
                    i_moe,
                    ek_u,
                    en_u,
                    wu_bytes,
                    su_bytes,
                    None if compact_vreg else mid_v,
                    True,
                )
                mid_in = (
                    mid_act if (compact_vreg and mid_act is not None) else mid_v[...]
                )
                y_act = _gemm(
                    mid_in,
                    dn_r,
                    dns_r,
                    scrs[10] if use_sep_buf else None,
                    scrs[11] if use_sep_buf else None,
                    e_idx,
                    i_moe,
                    h,
                    ek_d,
                    en_d,
                    wd_bytes,
                    sd_bytes,
                    None if compact_vreg else y_v,
                    False,
                )
                pltpu.make_async_copy(es_r.at[e_idx], es_v, exps_sem.at[0]).wait()
                y_in = y_act if (compact_vreg and y_act is not None) else y_v[...]
                yn = _rmsnorm_f32(y_in, es_v[...], cfg.rms_norm_eps)
                if compact_vreg and mr > eff_rows:
                    yn = jnp.pad(yn, ((0, mr - eff_rows), (0, 0)))
                acc_v[...] = acc_v[...] + yn

            jax.lax.fori_loop(0, n_act, _one_exp, None)
            x_v[...] = (x_cur.astype(F32) + acc_v[...] * 1e-4).astype(BF16)

        jax.lax.fori_loop(0, n_iters, _iter_fn, None)
        or_[...] = x_v[...]

    return jax.jit(
        lambda x_, u_, us_, d_, ds_, es_: pl.pallas_call(
            _bench_kernel,
            out_shape=jax.ShapeDtypeStruct((mr, h), BF16),
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)]
            + [pl.BlockSpec(memory_space=pltpu.HBM)] * 5,
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=scr_shapes,
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=vmem_limit_mib * 1024**2,
                disable_bounds_checks=True,
                shape_invariant_numerics=True,
            ),
            interpret=interpret,
            name=f"ergo_expert_only_{tag}",
        )(x_, u_, us_, d_, ds_, es_),
    )


def _expert_tile_params(
    cfg: ErgoMegakernelConfig,
    *,
    body: str,
    expert_k_tile: int | None,
    expert_n_tile: int | None,
    expert_buffer_count: int,
    interpret: Any,
) -> tuple[int, int, int, int, int, bool, int]:
    """Return `(ek_u, en_u, ek_d, en_d, nbe, use_alias, bytes_per_expert)`."""
    h = cfg.hidden_size
    i_moe = cfg.moe_intermediate_size
    if body == "baseline":
        ek_u = min(h, 1024)
        en_u = min(i_moe, 1024)
        ek_d = min(i_moe, 1024)
        en_d = min(h, 1024)
        bytes_per_exp = (
            h * i_moe // 2
            + i_moe * h // 2
            + (h // 32) * i_moe
            + (i_moe // 32) * h
            + h * 4
        )
        return ek_u, en_u, ek_d, en_d, 2, False, bytes_per_exp
    ek_u = h if (expert_k_tile is None and h >= 4096) else min(h, expert_k_tile or 128)
    en_u = (
        (1024 if i_moe % 1024 == 0 else i_moe)
        if expert_n_tile is None and h >= 4096
        else min(i_moe, expert_n_tile or 128)
    )
    ek_d = (
        i_moe
        if (expert_k_tile is None and i_moe >= 4096)
        else min(i_moe, expert_k_tile or 128)
    )
    en_d = (
        (2048 if h % 2048 == 0 else h)
        if expert_n_tile is None and h >= 4096
        else min(h, expert_n_tile or 128)
    )
    n_t_max = max((h // ek_u) * (i_moe // en_u), (i_moe // ek_d) * (h // en_d))
    nbe = min(expert_buffer_count, n_t_max)
    use_alias = (
        not interpret
        and (ek_u // 2) % 32 == 0
        and en_u % 128 == 0
        and (ek_d // 2) % 32 == 0
        and en_d % 128 == 0
    )
    bytes_per_exp = (
        h * i_moe // 2
        + i_moe * h // 2
        + (h // 32) * i_moe * 4
        + (i_moe // 32) * h * 4
        + h * 4
    )
    return ek_u, en_u, ek_d, en_d, nbe, use_alias, bytes_per_exp


def _diff_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    diff = np.abs(af - bf)
    denom = float(np.linalg.norm(bf)) + 1e-8
    return {
        "max_abs_diff": float(np.max(diff)),
        "rel_l2_diff": float(np.linalg.norm(af - bf) / denom),
    }


def _run_expert_only_bench(
    cfg: ErgoMegakernelConfig,
    dev: Any,
    *,
    interpret: Any,
    body_mode: str,
    n_iters: int,
    row_counts: tuple[int, ...],
    occupancies: tuple[int, ...],
    expert_k_tile: int | None,
    expert_n_tile: int | None,
    expert_buffer_count: int,
    vmem_limit_mib: int,
) -> dict[str, Any]:
    """Run one-core isolated MXFP4 expert pair microbenchmark at known occupancy."""
    from vllm_torchtpu.megakernel.core.ops import BF16, F32

    h = cfg.hidden_size
    i_moe = cfg.moe_intermediate_size
    l_moe = min(cfg.num_moe_layers, 16)
    er = 8
    n_pool_exp = l_moe * er
    bodies = ("baseline", "r1", "r5") if body_mode == "all" else (body_mode,)

    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    exp_s = jax.device_put(jnp.ones((n_pool_exp, h), F32), dev)
    jax.block_until_ready(exp_s)

    results: dict[str, Any] = {
        "bodies": list(bodies),
        "n_iters": int(n_iters),
        "cases": {},
        "parity": {},
    }

    fp4_weights: tuple[Any, Any, Any, Any] | None = None

    def _get_fp4_weights() -> tuple[Any, Any, Any, Any]:
        nonlocal fp4_weights
        if fp4_weights is None:
            wu = jax.device_put(
                jax.lax.bitcast_convert_type(
                    jax.random.randint(
                        k1, (n_pool_exp, h, i_moe // 2), 0, 256, jnp.uint8
                    ),
                    jnp.float4_e2m1fn,
                ).reshape(n_pool_exp, h, i_moe),
                dev,
            )
            wd = jax.device_put(
                jax.lax.bitcast_convert_type(
                    jax.random.randint(
                        k2, (n_pool_exp, i_moe, h // 2), 0, 256, jnp.uint8
                    ),
                    jnp.float4_e2m1fn,
                ).reshape(n_pool_exp, i_moe, h),
                dev,
            )
            su = jax.device_put(
                jnp.full((n_pool_exp, h // 32, 1, i_moe), 0.125, F32), dev
            )
            sd = jax.device_put(
                jnp.full((n_pool_exp, i_moe // 32, 1, h), 0.125, F32), dev
            )
            jax.block_until_ready((wu, wd, su, sd))
            fp4_weights = (wu, wd, su, sd)
        return fp4_weights

    parity_rows = tuple(
        dict.fromkeys([row_counts[0], *[r for r in row_counts if r >= 2][:1]])
    )
    parity_outputs: dict[tuple[str, int], np.ndarray] = {}

    for body in bodies:
        ek_u, en_u, ek_d, en_d, nbe, use_alias, bytes_per_expert = _expert_tile_params(
            cfg,
            body=body,
            expert_k_tile=expert_k_tile,
            expert_n_tile=expert_n_tile,
            expert_buffer_count=expert_buffer_count,
            interpret=interpret,
        )
        if body == "baseline":
            w_up = jax.device_put(
                jax.random.randint(k1, (n_pool_exp, h // 2, i_moe), 0, 256, jnp.uint8),
                dev,
            )
            w_dn = jax.device_put(
                jax.random.randint(k2, (n_pool_exp, i_moe // 2, h), 0, 256, jnp.uint8),
                dev,
            )
            s_up = jax.device_put(
                jnp.full((n_pool_exp, h // 32, i_moe), 124, jnp.uint8), dev
            )
            s_dn = jax.device_put(
                jnp.full((n_pool_exp, i_moe // 32, h), 124, jnp.uint8), dev
            )
            jax.block_until_ready((w_up, w_dn, s_up, s_dn))
        else:
            w_up, w_dn, s_up, s_dn = _get_fp4_weights()

        compiled_by_shape: dict[tuple[int, int], tuple[Any, float]] = {}
        for rows in row_counts:
            mr = max(8, ((rows + 7) // 8) * 8)
            x_raw = (jax.random.normal(k3, (mr, h), F32) * 0.02).astype(BF16)
            row_mask = jnp.arange(mr)[:, None] < rows
            x_in = jax.device_put(jnp.where(row_mask, x_raw, jnp.bfloat16(0.0)), dev)
            for n_act in occupancies:
                tag = f"{body}_r{rows}_occ{n_act}"
                shape_key = (rows if body == "r5" else mr, n_act)
                if shape_key not in compiled_by_shape:
                    fn = _compile_expert_only_case(
                        cfg,
                        body=body,
                        rows=rows,
                        mr=mr,
                        n_act=n_act,
                        n_pool_exp=n_pool_exp,
                        n_iters=n_iters,
                        ek_u=ek_u,
                        en_u=en_u,
                        ek_d=ek_d,
                        en_d=en_d,
                        nbe=nbe,
                        use_alias=use_alias,
                        interpret=interpret,
                        vmem_limit_mib=vmem_limit_mib,
                        tag=tag,
                    )
                    t0 = time.perf_counter()
                    compiled = fn.lower(x_in, w_up, s_up, w_dn, s_dn, exp_s).compile()
                    compile_s = time.perf_counter() - t0
                    compiled_by_shape[shape_key] = (compiled, compile_s)
                else:
                    compiled, compile_s = compiled_by_shape[shape_key]
                out = compiled(x_in, w_up, s_up, w_dn, s_dn, exp_s)
                jax.block_until_ready(out)
                if (
                    body in ("r1", "r5")
                    and rows in parity_rows
                    and n_act == occupancies[0]
                ):
                    parity_outputs[(body, rows)] = np.asarray(out[:rows])
                times_ms = []
                for _ in range(5):
                    t_a = time.perf_counter()
                    out = compiled(x_in, w_up, s_up, w_dn, s_dn, exp_s)
                    jax.block_until_ready(out)
                    times_ms.append((time.perf_counter() - t_a) * 1000.0)
                p50_ms = float(statistics.median(times_ms))
                us_per_exp = (p50_ms * 1000.0) / float(n_iters * n_act)
                eff_gbs = (
                    (bytes_per_expert / (us_per_exp * 1e-6)) / 1e9
                    if us_per_exp > 0
                    else 0.0
                )
                rec = {
                    "body": body,
                    "rows": rows,
                    "mr": mr,
                    "occupancy": n_act,
                    "tile_up": [ek_u, en_u],
                    "tile_down": [ek_d, en_d],
                    "buffer_count": nbe,
                    "bytes_per_expert": int(bytes_per_expert),
                    "compile_s": compile_s,
                    "p50_loop_ms": p50_ms,
                    "us_per_expert": us_per_exp,
                    "eff_hbm_gbs": eff_gbs,
                }
                results["cases"][tag] = rec
                _log(
                    f"[expert-only] {tag} (mr={mr}): {us_per_exp:.2f} us/expert | "
                    f"{eff_gbs:.1f} GB/s | loop_p50={p50_ms:.3f} ms"
                )
                out.delete()
            x_in.delete()

        if body == "baseline":
            for arr in (w_up, w_dn, s_up, s_dn):
                arr.delete()

    if fp4_weights is not None:
        w_up, w_dn, s_up, s_dn = fp4_weights
        p_rows = row_counts[0]
        p_mr = max(8, ((p_rows + 7) // 8) * 8)
        p_occ = occupancies[0]
        x_p_raw = (jax.random.normal(k3, (p_mr, h), F32) * 0.02).astype(BF16)
        x_p = jax.device_put(
            jnp.where(jnp.arange(p_mr)[:, None] < p_rows, x_p_raw, jnp.bfloat16(0.0)),
            dev,
        )
        ek_u, en_u, ek_d, en_d, nbe, use_alias, _ = _expert_tile_params(
            cfg,
            body="r1",
            expert_k_tile=expert_k_tile,
            expert_n_tile=expert_n_tile,
            expert_buffer_count=expert_buffer_count,
            interpret=interpret,
        )
        if use_alias and ("r1", p_rows) in parity_outputs:
            noalias_fn = _compile_expert_only_case(
                cfg,
                body="r1",
                rows=p_rows,
                mr=p_mr,
                n_act=p_occ,
                n_pool_exp=n_pool_exp,
                n_iters=n_iters,
                ek_u=ek_u,
                en_u=en_u,
                ek_d=ek_d,
                en_d=en_d,
                nbe=nbe,
                use_alias=False,
                interpret=interpret,
                vmem_limit_mib=vmem_limit_mib,
                tag="r1_noalias_parity",
            )
            noalias_c = noalias_fn.lower(x_p, w_up, s_up, w_dn, s_dn, exp_s).compile()
            out_noalias = noalias_c(x_p, w_up, s_up, w_dn, s_dn, exp_s)
            jax.block_until_ready(out_noalias)
            m_alias = _diff_metrics(
                parity_outputs[("r1", p_rows)], np.asarray(out_noalias[:p_rows])
            )
            results["parity"]["r1_alias_vs_noalias"] = m_alias
            _log(
                "[expert-only-parity] r1_alias_vs_noalias "
                f"(rows={p_rows}, occ={p_occ}): {json.dumps(m_alias)}"
            )
            out_noalias.delete()
        for pr in parity_rows:
            if ("r1", pr) in parity_outputs and ("r5", pr) in parity_outputs:
                m_r5 = _diff_metrics(
                    parity_outputs[("r5", pr)], parity_outputs[("r1", pr)]
                )
                if pr == p_rows:
                    results["parity"]["r5_vs_r1"] = m_r5
                results["parity"][f"r5_vs_r1_r{pr}"] = m_r5
                _log(
                    f"[expert-only-parity] r5_vs_r1 (rows={pr}, occ={p_occ}): "
                    f"{json.dumps(m_r5)}"
                )
        x_p.delete()
        for arr in fp4_weights:
            arr.delete()

    exp_s.delete()
    return results


def _format_ctx_tag(ctx_len: int) -> str:
    if ctx_len >= 1024 and ctx_len % 1024 == 0:
        return f"ctx{ctx_len // 1024}k"
    if ctx_len >= 1000 and ctx_len % 1000 == 0:
        return f"ctx{ctx_len // 1000}k"
    return f"ctx{ctx_len}"


def _parse_row_buckets(
    spec: str, *, layout: str = "tp"
) -> tuple[tuple[str, int, int], ...]:
    """Parse `--row-buckets` into `(label, max_reqs, rows)` tuples."""
    if not spec.strip():
        if layout == "dp4":
            return (("r4_mr8", 1, 4), ("r16_mr16", 4, 16), ("r32_mr32", 8, 32))
        return (("r4_mr8", 1, 4), ("r16_mr16", 4, 16))
    buckets: list[tuple[str, int, int]] = []
    for raw in spec.split(","):
        s = raw.strip()
        if not s:
            continue
        rows = int(s)
        if rows <= 0 or rows % 4 != 0:
            raise ValueError(
                f"--row-buckets {rows} must be positive and divisible by 4"
            )
        max_reqs = rows // 4
        mr = max(8, rows)
        buckets.append((f"r{rows}_mr{mr}", max_reqs, rows))
    if not buckets:
        raise ValueError("--row-buckets produced no valid buckets")
    return tuple(buckets)


def _tiles_for_mr(
    cfg: ErgoMegakernelConfig,
    mr: int,
    args: argparse.Namespace,
    *,
    dp_size: int = 1,
) -> dict[str, int | None]:
    """Select minimal VMEM tile parameters that fit `mr` within 62 MiB."""
    base_k = min(args.k_tile, cfg.hidden_size, cfg.moe_intermediate_size)
    base_n = min(args.n_tile, cfg.hidden_size, cfg.moe_intermediate_size)
    tiles: dict[str, int | None] = {
        "k_tile": base_k,
        "n_tile": base_n,
        "expert_k_tile": args.expert_k_tile,
        "expert_n_tile": args.expert_n_tile,
        "expert_buffer_count": args.expert_buffer_count,
    }
    if (
        cfg.quantization == "mxfp4"
        and cfg.hidden_size >= 4096
        and cfg.moe_intermediate_size >= 4096
        and args.expert_k_tile is None
        and args.expert_n_tile is None
    ):
        if dp_size > 1:
            # Layout D scales non-expert buffers by host mr (not dp_size * mr),
            # delegating per-mr en_u/en_d defaults (512/1024 at mr>=32) to kernel.py.
            if mr * dp_size >= 32:
                tiles["expert_buffer_count"] = min(args.expert_buffer_count, 2)
        elif mr >= 64:
            tiles["expert_k_tile"] = 4096
            tiles["expert_n_tile"] = 512
            tiles["expert_buffer_count"] = min(args.expert_buffer_count, 2)
        elif mr >= 32:
            tiles["expert_buffer_count"] = min(args.expert_buffer_count, 2)
    return tiles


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
    is_dp_layout = args.layout == "dp4"
    dp_size = (
        (min(4, max(2, len(devs) // 2)) if args.dry_run_cpu else 4)
        if is_dp_layout
        else 1
    )
    mesh = (
        make_ergo_dp_tp_mesh(devs, dp_size=dp_size)
        if is_dp_layout
        else make_ergo_tp_mesh(devs)
    )
    tp_a = int(mesh.shape["tp"]) if is_dp_layout else mesh.size
    _log(
        f"[init] backend={backend} layout={args.layout} dp={dp_size} tp_a={tp_a} "
        f"ep={mesh.size} processes={jax.process_count()} "
        f"random_weights={args.random_weights}"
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
        aux_layers: tuple[int, ...] = (base_cfg.num_hidden_layers,)
        if args.aux_layers.strip():
            aux_layers = tuple(int(x) for x in args.aux_layers.split(",") if x.strip())
        elif args.stock_aux_file and os.path.exists(args.stock_aux_file):
            with np.load(args.stock_aux_file) as aux_npz:
                if "aux_layers" in aux_npz:
                    aux_layers = tuple(int(x) for x in aux_npz["aux_layers"].tolist())
        cfg = ErgoMegakernelConfig(**{**asdict(base_cfg), "aux_layers": aux_layers})
    elif args.random_weights or args.expert_only:
        cfg = ErgoMegakernelConfig(quantization="mxfp4", aux_layers=(64,))
    else:
        raise ValueError(
            "--weights-dir is required unless --random-weights, --expert-only, "
            "or --dry-run-cpu"
        )

    interpret: Any = (
        pltpu.InterpretParams(detect_races=False) if args.dry_run_cpu else False
    )
    if args.expert_only:
        row_counts = tuple(int(x) for x in args.expert_only_rows.split(",") if x)
        occupancies = tuple(int(x) for x in args.expert_only_occupancy.split(",") if x)
        exp_res: dict[str, Any] = {}
        if jax.process_index() == 0:
            local_dev = jax.local_devices(backend=backend)[0]
            exp_res = _run_expert_only_bench(
                cfg,
                local_dev,
                interpret=interpret,
                body_mode=args.expert_only_body,
                n_iters=2 if args.dry_run_cpu else args.expert_only_iters,
                row_counts=row_counts,
                occupancies=occupancies,
                expert_k_tile=args.expert_k_tile,
                expert_n_tile=args.expert_n_tile,
                expert_buffer_count=args.expert_buffer_count,
                vmem_limit_mib=args.vmem_limit_mib,
            )
            out_json = os.path.join(args.out_dir, "m1b_results.json")
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump({"status": "OK", "expert_only": exp_res}, f, indent=2)
            _log(f"[done] wrote {out_json}")
        _sync_all("expert_only_done")
        return 0

    if args.ctx_len is not None and args.ctx_len < 0:
        raise ValueError(f"--ctx-len must be >= 0, got {args.ctx_len}")
    row_buckets = _parse_row_buckets(args.row_buckets, layout=args.layout)
    max_req_bucket = max(mq for _, mq, _ in row_buckets)
    eff_max_seq_pages = args.max_seq_pages
    if args.ctx_len is not None:
        needed_seq_pages = (args.ctx_len + 32 * 4) // args.page_size + 1
        eff_max_seq_pages = max(eff_max_seq_pages, needed_seq_pages)
    num_pages = max(4, max_req_bucket * eff_max_seq_pages)
    w_s, kv_s = _build_weight_and_kv_specs(
        mesh, cfg, num_pages=num_pages, page_size=args.page_size
    )

    hier = 0 if args.dry_run_cpu else args.hier
    rsag = False if args.dry_run_cpu else args.rsag
    comm_mode = "flat" if args.dry_run_cpu else args.comm_mode
    in_spec_p = P("dp") if is_dp_layout else P()

    # Compile requested buckets BEFORE loading weights to fail fast.
    compile_skipped: dict[str, str] = {}

    def _compile_buckets(
        *,
        use_skip_comm: bool,
        use_uniform_routing: bool,
        buckets: tuple[tuple[str, int, int], ...] = row_buckets,
        tag_prefix: str = "",
    ) -> dict[str, tuple[Any, float, dict[str, Any]]]:
        out: dict[str, tuple[Any, float, dict[str, Any]]] = {}
        pfx = f"{tag_prefix} " if tag_prefix else ""
        max_swa_pages = swa_page_table_width(
            cfg.local_attention_window, 4, args.page_size
        )
        for label, max_reqs, rows in buckets:
            mr = max(8, max_reqs * 4)
            tiles = _tiles_for_mr(cfg, mr, args, dp_size=dp_size)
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
                return_expert_hits=True,
                two_page_tables=True,
                k_tile=int(tiles["k_tile"] or 1024),
                n_tile=int(tiles["n_tile"] or 1024),
                expert_k_tile=tiles["expert_k_tile"],
                expert_n_tile=tiles["expert_n_tile"],
                expert_buffer_count=int(tiles["expert_buffer_count"] or 3),
                expert_body=args.expert_body,
                layout=args.layout,
                skip_comm=use_skip_comm,
                uniform_routing=use_uniform_routing,
                vmem_limit_mib=args.vmem_limit_mib,
            )
            ctrl_shape = (dp_size, 3, mr) if is_dp_layout else (3, mr)
            pt_swa_shape = (
                (dp_size, max_reqs, max_swa_pages)
                if is_dp_layout
                else (max_reqs, max_swa_pages)
            )
            pt_gl_shape = (
                (dp_size, max_reqs, eff_max_seq_pages)
                if is_dp_layout
                else (max_reqs, eff_max_seq_pages)
            )
            ctrl_s = jax.ShapeDtypeStruct(
                ctrl_shape, jnp.int32, sharding=NamedSharding(mesh, in_spec_p)
            )
            pt_swa_s = jax.ShapeDtypeStruct(
                pt_swa_shape, jnp.int32, sharding=NamedSharding(mesh, in_spec_p)
            )
            pt_gl_s = jax.ShapeDtypeStruct(
                pt_gl_shape, jnp.int32, sharding=NamedSharding(mesh, in_spec_p)
            )
            t_c0 = time.perf_counter()
            try:
                compiled = step_fn.lower(ctrl_s, pt_swa_s, pt_gl_s, w_s, kv_s).compile()
            except Exception as exc:
                msg = str(exc)
                if rows * dp_size >= 128 and (
                    "vmem" in msg.lower() or "resource_exhausted" in msg.lower()
                ):
                    key = f"{tag_prefix + '_' if tag_prefix else ''}{label}"
                    compile_skipped[key] = msg[:500]
                    _log(f"[compile] SKIP {pfx}{label} (vmem_oom): {msg[:300]}")
                    continue
                raise
            compile_s = time.perf_counter() - t_c0
            c_info = _extract_compile_info(compiled)
            c_info["tiles"] = tiles
            r_tok = max_reqs * 4
            ar_meta = ErgoAllReduce(
                tp=tp_a,
                hier=hier,
                rsag=rsag,
                comm_mode=comm_mode,
                skip_comm=use_skip_comm,
                slot0_rows=2 * r_tok,
                slot1_rows=r_tok,
                h=cfg.hidden_size,
                chunk_rows=ErgoAllReduce.default_chunk_rows(
                    tp=tp_a,
                    h=cfg.hidden_size,
                    r_tok=r_tok,
                    comm_mode=comm_mode,
                    hier=hier,
                    rsag=rsag,
                    skip_comm=use_skip_comm,
                ),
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
            out[label] = (compiled, compile_s, c_info)
            _log(
                f"[compile] {pfx}{label}: {compile_s:.2f}s | info={json.dumps(c_info)}"
            )
        return out

    base_skip_comm = False if args.comm_ablation else bool(args.skip_comm)
    base_uniform_routing = False if args.comm_ablation else bool(args.uniform_routing)
    compiled_cases = _compile_buckets(
        use_skip_comm=base_skip_comm,
        use_uniform_routing=base_uniform_routing,
        tag_prefix="baseline" if args.comm_ablation else "",
    )
    tokenizer_path = (
        os.path.join(args.weights_dir, "tokenizer.json") if args.weights_dir else ""
    )
    need_sanity = bool(
        not args.skip_greedy
        and not args.random_weights
        and not args.dry_run_cpu
        and tokenizer_path
        and os.path.exists(tokenizer_path)
    )
    compiled_r4_sanity: Any = None
    if need_sanity:
        tiles_r4 = _tiles_for_mr(cfg, 8, args, dp_size=dp_size)
        sanity_step_fn = make_ergo_decode_step(
            mesh,
            cfg,
            T=4,
            max_reqs=1,
            page_size=args.page_size,
            hier=hier,
            rsag=rsag,
            comm_mode=comm_mode,
            interpret=interpret,
            return_logits=True,
            return_expert_hits=False,
            k_tile=int(tiles_r4["k_tile"] or 1024),
            n_tile=int(tiles_r4["n_tile"] or 1024),
            expert_k_tile=tiles_r4["expert_k_tile"],
            expert_n_tile=tiles_r4["expert_n_tile"],
            expert_buffer_count=int(tiles_r4["expert_buffer_count"] or 3),
            expert_body=args.expert_body,
            layout=args.layout,
            skip_comm=False,
            uniform_routing=False,
            vmem_limit_mib=args.vmem_limit_mib,
        )
        ctrl_r4 = jax.ShapeDtypeStruct(
            (dp_size, 3, 8) if is_dp_layout else (3, 8),
            jnp.int32,
            sharding=NamedSharding(mesh, in_spec_p),
        )
        pt_r4 = jax.ShapeDtypeStruct(
            (dp_size, 1, args.max_seq_pages)
            if is_dp_layout
            else (1, args.max_seq_pages),
            jnp.int32,
            sharding=NamedSharding(mesh, in_spec_p),
        )
        t_cs0 = time.perf_counter()
        compiled_r4_sanity = sanity_step_fn.lower(ctrl_r4, pt_r4, w_s, kv_s).compile()
        _log(f"[compile] sanity_r4_logits: {time.perf_counter() - t_cs0:.2f}s")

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
    sanity_summary: dict[str, Any] = {}
    sanity_aux_compare: dict[str, Any] = {"status": "not_run"}
    if need_sanity:
        prompts = _load_prompts(
            args.prompt_file,
            r9_greedy_file=args.r9_greedy_file,
            max_prompts=args.max_sanity_prompts,
        )
        (
            sanity_ok,
            sanity_results,
            sanity_summary,
            sanity_aux_compare,
            kv_caches,
        ) = _run_greedy_sanity(
            mesh,
            cfg,
            weights,
            compiled_r4_sanity,
            tokenizer_path,
            prompts,
            num_pages=num_pages,
            max_seq_pages=args.max_seq_pages,
            page_size=args.page_size,
            greedy_tokens=args.greedy_tokens,
            stock_aux_file=args.stock_aux_file,
        )
        del compiled_r4_sanity
        gc.collect()
        _sync_all("post_sanity")

    report: dict[str, Any] = {
        "status": "OK" if sanity_ok else "FAILED_SANITY",
        "backend": backend,
        "layout": args.layout,
        "dp_size": dp_size,
        "tp_a": tp_a,
        "ep_size": mesh.size,
        "expert_body": args.expert_body,
        "random_weights": bool(args.random_weights),
        "tp_size": mesh.size,
        "skip_comm": base_skip_comm,
        "uniform_routing": base_uniform_routing,
        "comm_ablation": bool(args.comm_ablation),
        "load_weights_s": load_s,
        "compile": {
            label: {"compile_s": c_s, **c_info}
            for label, (_, c_s, c_info) in compiled_cases.items()
        },
        "compile_skipped": compile_skipped,
        "hbm": {
            "pre_load": hbm_pre,
            "post_compile": hbm_post_compile,
            "post_load": hbm_post_load,
            "post_kv": hbm_post_kv,
        },
        "sanity_ok": sanity_ok,
        "sanity_summary": sanity_summary,
        "sanity_aux_compare": sanity_aux_compare,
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
        dry_ctx = 64 if args.ctx_len is None else args.ctx_len
        dry_tag = _format_ctx_tag(dry_ctx)
        bench_plan = tuple(
            (
                f"{label}_{dry_tag}",
                label,
                max(8, rows),
                max_reqs,
                max_reqs,
                dry_ctx,
                False,
            )
            for label, max_reqs, rows in row_buckets
        )
    elif args.row_buckets.strip() or is_dp_layout or args.ctx_len is not None:
        xprof_rows = (4, 16, 32) if is_dp_layout else (4, 16, 64)
        ctx_val = 1024 if args.ctx_len is None else args.ctx_len
        ctx_tag = _format_ctx_tag(ctx_val)
        bench_plan = tuple(
            (
                f"{label}_{ctx_tag}",
                label,
                max(8, rows),
                max_reqs,
                max_reqs,
                ctx_val,
                args.capture_xprof and rows in xprof_rows,
            )
            for label, max_reqs, rows in row_buckets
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
        if ckey not in compiled_cases:
            _log(f"[bench] SKIP {tag}: compile skipped")
            continue
        if (ctx_base + 32 * 4) >= eff_max_seq_pages * args.page_size:
            raise ValueError(
                f"ctx_base={ctx_base} exceeds max_seq_pages={eff_max_seq_pages}"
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
            max_seq_pages=eff_max_seq_pages,
            page_size=args.page_size,
            ctx_base=ctx_base,
            warmup_steps=args.warmup,
            bench_steps=args.steps,
            xprof_dir=xprof_dir,
            xprof_steps=args.xprof_steps,
        )
        report["benchmarks"][tag] = stats

    if args.comm_ablation:
        ablation_out: dict[str, Any] = {"baseline": report["benchmarks"]}
        ablation_compile: dict[str, Any] = {}
        ctx_ablation = (
            args.ctx_len
            if args.ctx_len is not None
            else (64 if args.dry_run_cpu else 1024)
        )
        ctx_ablation_tag = _format_ctx_tag(ctx_ablation)
        small_buckets = tuple(b for b in row_buckets if b[2] <= 16) or row_buckets
        ablation_variants = (
            ("skip_comm", True, False, row_buckets),
            ("uniform_routing", False, True, small_buckets),
            ("skip_comm_uniform", True, True, small_buckets),
        )
        for v_name, v_skip, v_uni, v_buckets in ablation_variants:
            del compiled_cases
            gc.collect()
            compiled_cases = _compile_buckets(
                use_skip_comm=v_skip,
                use_uniform_routing=v_uni,
                buckets=v_buckets,
                tag_prefix=v_name,
            )
            ablation_compile[v_name] = {
                label: {"compile_s": c_s, **c_info}
                for label, (_, c_s, c_info) in compiled_cases.items()
            }
            v_bench: dict[str, Any] = {}
            for label, max_reqs, rows in v_buckets:
                if label not in compiled_cases:
                    _log(f"[bench] SKIP {v_name}_{label}: compile skipped")
                    continue
                mr = max(8, rows)
                tag = f"{label}_{ctx_ablation_tag}"
                stats, kv_caches = _run_bench_case(
                    mesh,
                    cfg,
                    weights,
                    kv_caches,
                    compiled_cases[label][0],
                    tag=f"{v_name}_{tag}",
                    mr=mr,
                    t_step=4,
                    active_reqs=max_reqs,
                    max_reqs=max_reqs,
                    max_seq_pages=eff_max_seq_pages,
                    page_size=args.page_size,
                    ctx_base=ctx_ablation,
                    warmup_steps=args.warmup,
                    bench_steps=args.steps,
                    xprof_dir=None,
                    xprof_steps=args.xprof_steps,
                )
                v_bench[tag] = stats
            ablation_out[v_name] = v_bench
        report["ablation"] = ablation_out
        report["ablation_compile"] = ablation_compile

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

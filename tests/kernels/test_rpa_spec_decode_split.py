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
"""Tests for speculative-decode small-q splitting inside RPA v3."""

import io
import re
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax._src.state import indexing
from jax._src.state import types as state_types
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.skip(f"Requires TPU backend, found {backend!r}.")


def _make_batch(
    rng: np.random.Generator,
    *,
    q_lens: list[int],
    kv_lens_list: list[int],
    max_seqs: int = 8,
    pages_per_seq: int = 12,
    page_size: int = 128,
    num_q_heads: int = 8,
    num_kv_heads: int = 1,
    head_dim: int = 128,
    kv_dtype=jnp.float8_e4m3fn,
    total_tok: int | None = None,
):
    toks = max(sum(q_lens), total_tok or 0)
    total_blocks = max_seqs * pages_per_seq
    q = jnp.asarray(
        rng.standard_normal((toks, num_q_heads, head_dim)) * 0.25, dtype=jnp.bfloat16
    )
    k = jnp.asarray(
        rng.standard_normal((toks, num_kv_heads, head_dim)) * 0.25, dtype=kv_dtype
    )
    v = jnp.asarray(
        rng.standard_normal((toks, num_kv_heads, head_dim)) * 0.25, dtype=kv_dtype
    )
    cache_shape = K.get_kv_cache_shape(
        total_blocks, page_size, num_kv_heads, head_dim, kv_dtype
    )
    kv_cache = jnp.asarray(rng.standard_normal(cache_shape) * 0.1, dtype=kv_dtype)
    kv_lens = jnp.array(
        kv_lens_list + [0] * (max_seqs - len(kv_lens_list)), dtype=jnp.int32
    )
    page_indices = jnp.arange(total_blocks, dtype=jnp.int32)
    cu = np.cumsum([0] + q_lens, dtype=np.int32)
    cu_q_lens = jnp.asarray(np.pad(cu, (0, max_seqs + 1 - len(cu)), mode="edge"))
    return q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, int(cu[-1])


def _run_interpret_debug(
    monkeypatch,
    *,
    q_lens: list[int],
    kv_lens_list: list[int],
    distribution: list[int],
    sliding_window: int | None,
    small_q_block_sizes: tuple[int, int, int, int] | None,
    small_q_max_len: int | None = None,
):
    monkeypatch.setattr(K, "get_tpu_version", lambda: 7)
    monkeypatch.setattr(
        K.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(vmem_capacity_bytes=64 * 1024 * 1024),
    )

    page_size = 128
    rng = np.random.default_rng(13)
    q, k, v, cache, kv_lens, page_indices, cu_q_lens, _ = _make_batch(
        rng,
        q_lens=q_lens,
        kv_lens_list=kv_lens_list,
        total_tok=max(64, sum(q_lens)),
    )
    dist = jnp.array(distribution, dtype=jnp.int32)
    m_block_sizes = (
        (512, 512, 128, 512) if sliding_window is not None else (256, 2048, 128, 512)
    )

    mosaic_interpret = sys.modules[pltpu.reset_tpu_interpret_mode_state.__module__]
    interpret_utils = mosaic_interpret.interpret_utils
    shared_memory = sys.modules[f"{mosaic_interpret.__package__}.shared_memory"]
    orig_to_range = interpret_utils.to_range
    orig_store = shared_memory.SharedMemory.store_buffer_content
    orig_swap = shared_memory.SharedMemory.swap_buffer_content

    def _resolve_to_range(transforms):
        if not any(
            isinstance(t, (state_types.ReshapeTransform, state_types.BitcastTransform))
            for t in transforms
        ):
            return orig_to_range(transforms)
        if (
            len(transforms) == 2
            and isinstance(transforms[0], state_types.ReshapeTransform)
            and isinstance(transforms[1], indexing.NDIndexer)
        ):
            idx = tuple(
                interpret_utils._transform_slice_or_index(i)
                for i in transforms[1].indices
            )
            start, stop = idx[0].start, idx[0].stop
            if stop <= start:
                return (
                    start // page_size,
                    slice(start % page_size, start % page_size, 1),
                    *idx[1:],
                )
            return (
                start // page_size,
                slice(start % page_size, (stop - 1) % page_size + 1, 1),
                *idx[1:],
            )
        ret = ()
        for t in transforms:
            if isinstance(t, indexing.NDIndexer):
                idx = tuple(
                    interpret_utils._transform_slice_or_index(x) for x in t.indices
                )
                ret = interpret_utils._compose_slice_or_index(ret, idx)
            elif isinstance(
                t, (state_types.BitcastTransform, state_types.ReshapeTransform)
            ):
                return ret
        return ret

    def _store_buffer_content(buf_self, key, rnge, value, *args, **kwargs):
        bd = buf_self.mem[key].dtype
        if value.dtype != bd:
            value = value.reshape(-1).view(bd).reshape(buf_self.mem[key][rnge].shape)
        return orig_store(buf_self, key, rnge, value, *args, **kwargs)

    def _swap_buffer_content(buf_self, key, rnge, val, mask, *args, **kwargs):
        target = buf_self.mem[key][rnge]
        in_shape, in_dtype = val.shape, val.dtype
        if val.shape != target.shape or val.dtype != target.dtype:
            val = val.reshape(-1).view(target.dtype).reshape(target.shape)
            if mask is not None:
                mask = np.broadcast_to(
                    mask.reshape(-1).view(target.dtype).reshape(target.shape),
                    target.shape,
                )
        ret, sad, clock = orig_swap(buf_self, key, rnge, val, mask, *args, **kwargs)
        if ret is not None and (ret.shape != in_shape or ret.dtype != in_dtype):
            ret = ret.reshape(-1).view(in_dtype).reshape(in_shape)
        return ret, sad, clock

    stdout_buf = io.StringIO()
    pltpu.reset_tpu_interpret_mode_state()
    try:
        with (
            mock.patch.object(interpret_utils, "to_range", _resolve_to_range),
            mock.patch.object(
                shared_memory.SharedMemory,
                "store_buffer_content",
                _store_buffer_content,
            ),
            mock.patch.object(
                shared_memory.SharedMemory, "swap_buffer_content", _swap_buffer_content
            ),
            pltpu.force_tpu_interpret_mode(
                pltpu.InterpretParams(detect_races=True, dma_execution_mode="eager")
            ),
            redirect_stdout(stdout_buf),
        ):
            K.ragged_paged_attention(
                q,
                k,
                v,
                cache,
                kv_lens,
                page_indices,
                cu_q_lens,
                dist,
                sliding_window=sliding_window,
                use_causal_mask=True,
                sm_scale=128**-0.5,
                m_block_sizes=m_block_sizes,
                small_q_block_sizes=small_q_block_sizes,
                small_q_max_len=small_q_max_len,
                debug_mode=True,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    txt = stdout_buf.getvalue()
    seq_headers = []
    cur: dict[str, int] = {}
    for line in txt.splitlines():
        if "[RPA debug] bq_sz=" in line:
            cur["bq_sz"] = int(line.rsplit("=", 1)[1])
        elif "[RPA debug] ======= In loop seq_idx=" in line:
            cur["seq_idx"] = int(line.rsplit("=", 1)[1])
        elif "[RPA debug] q_len=" in line:
            cur["q_len"] = int(line.rsplit("=", 1)[1])
        if {"bq_sz", "seq_idx", "q_len"} <= cur.keys():
            seq_headers.append((cur["seq_idx"], cur["bq_sz"], cur["q_len"]))
            cur = {}

    kv_updates = [
        (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        for m in re.finditer(
            r"start_update_kv_cache.*?seq_idx=(\d+)\n"
            r"\[RPA debug\] offset=(\d+)\n"
            r"\[RPA debug\] update_sz=(\d+)\n",
            txt,
            re.S,
        )
    ]
    return seq_headers, kv_updates


def test_small_q_validation_rejects_invalid_params(monkeypatch):
    monkeypatch.setattr(K, "get_tpu_version", lambda: 7)
    rng = np.random.default_rng(1)
    q, k, v, cache, kv_lens, page_indices, cu_q_lens, _ = _make_batch(
        rng, q_lens=[4], kv_lens_list=[16], max_seqs=2, pages_per_seq=2, total_tok=16
    )
    dist = jnp.array([0, 0, 1], dtype=jnp.int32)
    with pytest.raises(ValueError, match="small_q"):
        K.static_validate_inputs(
            q,
            k,
            v,
            cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            dist,
            small_q_block_sizes=(8, 128, 16, 128),
        )
    with pytest.raises(ValueError, match="small_q_max_len"):
        K.static_validate_inputs(
            q,
            k,
            v,
            cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            dist,
            small_q_block_sizes=(8, 512, 8, 512),
            small_q_max_len=0,
        )


@pytest.mark.parametrize(
    "q_lens, kv_lens_list, distribution, sw, small_q_max_len, expected_bq",
    [
        # [decode(q=1)] + [spec verify q=2,4,8] + [prefill q=32,64]
        (
            [1, 2, 4, 8, 32, 64],
            [50, 140, 300, 600, 600, 100],
            [1, 1, 6],
            512,
            None,
            [1, 8, 8, 8, 512, 512],
        ),
        # Global NoPE mixed
        (
            [1, 2, 4, 8, 32],
            [50, 140, 300, 600, 600],
            [1, 1, 5],
            None,
            None,
            [1, 8, 8, 8, 256],
        ),
        # Explicit small_q_max_len=4 routes q=8 to large block size
        (
            [1, 2, 4, 8, 32],
            [50, 140, 300, 600, 600],
            [1, 1, 5],
            512,
            4,
            [1, 8, 8, 512, 512],
        ),
        # Spec-verify only (empty large pass)
        ([1, 2, 8], [50, 140, 600], [1, 1, 3], 512, None, [1, 8, 8]),
        # Prefill only (empty small pass)
        ([1, 32, 64], [50, 100, 200], [1, 1, 3], 512, None, [1, 512, 512]),
        # Non-contiguous [large, small] falls back safely to large pass without dropping
        ([32, 4], [100, 200], [0, 0, 2], 512, None, [512, 512]),
        # Pure 1-token decode (both mixed passes empty)
        ([1, 1], [50, 140], [2, 2, 2], 512, None, [1, 1]),
    ],
)
def test_rpa_v3_split_spec_decode_schedule_and_kv_updates_cpu(
    monkeypatch, q_lens, kv_lens_list, distribution, sw, small_q_max_len, expected_bq
):
    """Verify per-seq bq_sz dispatch, causal preservation, and KV write schedule."""
    small_bs = (8, 512, 8, 512) if sw is not None else (8, 4096, 8, 512)
    headers_split, updates_split = _run_interpret_debug(
        monkeypatch,
        q_lens=q_lens,
        kv_lens_list=kv_lens_list,
        distribution=distribution,
        sliding_window=sw,
        small_q_block_sizes=small_bs,
        small_q_max_len=small_q_max_len,
    )
    headers_base, updates_base = _run_interpret_debug(
        monkeypatch,
        q_lens=q_lens,
        kv_lens_list=kv_lens_list,
        distribution=distribution,
        sliding_window=sw,
        small_q_block_sizes=None,
    )

    assert [s for s, _, _ in headers_split] == list(range(len(q_lens)))
    assert [q for _, _, q in headers_split] == q_lens
    assert [b for _, b, _ in headers_split] == expected_bq
    assert [s for s, _, _ in headers_base] == list(range(len(q_lens)))
    assert updates_split == updates_base


def test_rpa_v3_split_causal_reference_invariant_cpu():
    """Verify causal mask is needed for q_len>1 and per-seq splits match ref."""
    rng = np.random.default_rng(19)
    q_lens = [1, 2, 4, 8, 32]
    kv_lens_list = [45, 140, 280, 600, 180]
    q, k, v, cache, kv_lens, page_indices, cu_q_lens, live_tok = _make_batch(
        rng, q_lens=q_lens, kv_lens_list=kv_lens_list, kv_dtype=jnp.bfloat16
    )

    out_full, kv_full = K.ref_ragged_paged_attention(
        q,
        k,
        v,
        cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        jnp.array([1, 1, 5], dtype=jnp.int32),
        sliding_window=512,
        use_causal_mask=True,
        sm_scale=128**-0.5,
    )
    out_small, kv_mid = K.ref_ragged_paged_attention(
        q,
        k,
        v,
        cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        jnp.array([1, 1, 4], dtype=jnp.int32),
        sliding_window=512,
        use_causal_mask=True,
        sm_scale=128**-0.5,
    )
    small_tok = sum(q_lens[:4])
    # Pass original queries/keys/values for seq 4 alone using kv_mid.
    out_large, kv_split = K.ref_ragged_paged_attention(
        q[small_tok:],
        k[small_tok:],
        v[small_tok:],
        kv_mid,
        kv_lens[4:],
        page_indices[4 * 12 :],
        cu_q_lens[4:] - small_tok,
        jnp.array([0, 0, 1], dtype=jnp.int32),
        sliding_window=512,
        use_causal_mask=True,
        sm_scale=128**-0.5,
    )
    out_split = jnp.concatenate([out_small[:small_tok], out_large[: q_lens[4]]], axis=0)
    np.testing.assert_allclose(
        np.asarray(out_split.astype(jnp.float32)),
        np.asarray(out_full[:live_tok].astype(jnp.float32)),
        rtol=0,
        atol=0,
    )
    assert jnp.array_equal(kv_split, kv_full)

    # Disabling causal mask on q_len>1 (RpaCase.DECODE) corrupts tokens 0..K-1.
    out_noncausal, _ = K.ref_ragged_paged_attention(
        q,
        k,
        v,
        cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        jnp.array([1, 1, 4], dtype=jnp.int32),
        sliding_window=512,
        use_causal_mask=False,
        sm_scale=128**-0.5,
    )
    assert not np.allclose(
        np.asarray(out_noncausal[1:small_tok].astype(jnp.float32)),
        np.asarray(out_full[1:small_tok].astype(jnp.float32)),
        atol=1e-3,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("sliding_window", [512, None])
@pytest.mark.parametrize("kv_dtype", [jnp.float8_e4m3fn, jnp.bfloat16])
@pytest.mark.parametrize(
    "q_lens,kv_lens_list,dist_vals",
    [
        ([1, 2, 4, 8, 32, 64], [50, 140, 300, 600, 600, 100], [1, 1, 6]),
        ([1, 2, 8], [50, 140, 600], [1, 1, 3]),
        ([32, 4], [100, 200], [0, 0, 2]),
    ],
)
def test_rpa_v3_split_spec_decode_matches_reference_tpu(
    sliding_window, kv_dtype, q_lens, kv_lens_list, dist_vals
):
    """On TPU, small_q_block_sizes split matches both reference and unsplit kernel."""
    _require_tpu()
    rng = np.random.default_rng(29)
    q, k, v, cache, kv_lens, page_indices, cu_q_lens, live_tok = _make_batch(
        rng,
        q_lens=q_lens,
        kv_lens_list=kv_lens_list,
        kv_dtype=kv_dtype,
        total_tok=max(256, sum(q_lens)),
    )
    dist = jnp.array(dist_vals, dtype=jnp.int32)
    m_bs = (512, 512, 128, 512) if sliding_window is not None else (256, 2048, 128, 512)
    s_bs = (
        (8, 512, 8, 512)
        if sliding_window is not None
        else (8, 2048 if kv_dtype == jnp.bfloat16 else 4096, 8, 512)
    )
    if s_bs[1] > 12 * 128:
        s_bs = (s_bs[0], 12 * 128, s_bs[2], s_bs[3])
    if m_bs[1] > 12 * 128:
        m_bs = (m_bs[0], 12 * 128, m_bs[2], m_bs[3])

    out_ref, kv_ref = K.ref_ragged_paged_attention(
        q,
        k,
        v,
        cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        dist,
        sliding_window=sliding_window,
        use_causal_mask=True,
        sm_scale=128**-0.5,
    )
    out_split, kv_split = jax.jit(
        lambda q_, k_, v_, c_, kl_, pi_, cql_, d_: K.ragged_paged_attention(
            q_,
            k_,
            v_,
            c_,
            kl_,
            pi_,
            cql_,
            d_,
            sliding_window=sliding_window,
            use_causal_mask=True,
            sm_scale=128**-0.5,
            m_block_sizes=m_bs,
            small_q_block_sizes=s_bs,
        )
    )(
        q.copy(),
        k.copy(),
        v.copy(),
        cache.copy(),
        kv_lens,
        page_indices,
        cu_q_lens,
        dist,
    )

    np.testing.assert_allclose(
        np.asarray(out_split[:live_tok].astype(jnp.float32)),
        np.asarray(out_ref[:live_tok].astype(jnp.float32)),
        rtol=2e-2,
        atol=2e-2,
    )
    np.testing.assert_array_equal(
        np.asarray(kv_split.astype(jnp.float32)),
        np.asarray(kv_ref.astype(jnp.float32)),
    )

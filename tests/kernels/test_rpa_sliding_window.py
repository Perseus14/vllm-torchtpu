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
"""Tests for sliding-window mask dtype selection and KV writes in RPA v3."""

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
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.skip(f"Requires TPU backend, found {backend!r}.")


@pytest.mark.parametrize(
    "tpu_version,max_kv_len,bq_csz,bkv_csz,sliding_window,expected",
    [
        # Target Ergo SWA-512 & global layers still stay in int16 on TPU v6+.
        (7, 9472, 8, 512, 512, jnp.int16),
        (7, 9472, 8, 512, None, jnp.int16),
        # Ergo-dspark uses sliding_window=32768 (== int16.max + 1): k_span + 32768
        # wraps negative in signed int16, so spans must promote to int32.
        (7, 9472, 8, 512, 32768, jnp.int32),
        # Smaller windows whose upper k_span + sliding_window crosses 32767.
        (7, 20480, 8, 512, 16384, jnp.int32),
        # Padding q_span crossing 32767 near the max_kv_len int16 ceiling.
        (7, 32752, 64, 128, None, jnp.int32),
        # Pre-v6 TPUs and CPU always use int32.
        (5, 9472, 8, 512, 512, jnp.int32),
        (-1, 9472, 8, 512, 512, jnp.int32),
    ],
)
def test_select_mask_int_dtype(
    tpu_version, max_kv_len, bq_csz, bkv_csz, sliding_window, expected
):
    assert (
        K._select_mask_int_dtype(
            q_dtype=jnp.bfloat16,
            tpu_version=tpu_version,
            max_kv_len=max_kv_len,
            actual_bq_csz=bq_csz,
            bkv_csz=bkv_csz,
            sliding_window=sliding_window,
        )
        == expected
    )


def test_rpa_v3_sliding_window_32768_avoids_int16_wraparound(monkeypatch):
    """Lower RPA v3 for TPU7x on CPU and assert no int16 -32768 wraparound."""
    monkeypatch.setattr(K, "get_tpu_version", lambda: 7)
    monkeypatch.setattr(
        K.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(vmem_capacity_bytes=64 * 1024 * 1024),
    )

    dev = AbstractDevice("TPU7x", 2, "tpu")
    mesh = AbstractMesh((1,), ("x",), abstract_device=dev)

    q = jax.ShapeDtypeStruct((16, 8, 128), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((16, 1, 128), jnp.float8_e4m3fn)
    v = jax.ShapeDtypeStruct((16, 1, 128), jnp.float8_e4m3fn)
    kv_cache = jax.ShapeDtypeStruct((200, 128, 1, 4, 128), jnp.float8_e4m3fn)
    kv_lens = jax.ShapeDtypeStruct((2,), jnp.int32)
    # 74 * 128 = 9472 <= int16.max (Ergo-dspark max_model_len=9472).
    page_indices = jax.ShapeDtypeStruct((2 * 74,), jnp.int32)
    cu_q_lens = jax.ShapeDtypeStruct((3,), jnp.int32)
    distribution = jax.ShapeDtypeStruct((3,), jnp.int32)

    def trace_subjaxpr(sliding_window: int) -> str:
        with use_abstract_mesh(mesh):
            fn = jax.jit(
                lambda q_, k_, v_, kv_, kl_, pi_, cql_, d_: K.ragged_paged_attention(
                    q_,
                    k_,
                    v_,
                    kv_,
                    kl_,
                    pi_,
                    cql_,
                    d_,
                    sliding_window=sliding_window,
                    use_causal_mask=True,
                    sm_scale=128**-0.5,
                )
            )
            traced = fn.trace(
                q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution
            )
        return str(traced.jaxpr.eqns[0].params["jaxpr"])

    draft_subjaxpr = trace_subjaxpr(32768)
    assert "-32768:i16[]" not in draft_subjaxpr
    assert "32768:i32[]" in draft_subjaxpr or "32768" in draft_subjaxpr

    # Target SWA-512 layers should still use int16 spans.
    target_subjaxpr = trace_subjaxpr(512)
    assert ":i16[" in target_subjaxpr


@pytest.mark.tpu_test
@pytest.mark.parametrize("sliding_window", [512, 32768])
def test_rpa_v3_sliding_window_tpu_matches_reference(sliding_window):
    """On TPU, RPA v3 with sliding_window=32768 and max_kv_len=9472 matches ref."""
    _require_tpu()
    rng = np.random.default_rng(7)
    num_seqs = 2
    pages_per_seq = 74  # max_kv_len = 9472 <= int16.max
    page_size = 128
    num_blocks = num_seqs * pages_per_seq
    num_kv_heads = 1
    num_q_heads = 8
    head_dim = 128

    q_len = 8
    kv_len = 108
    total_tokens = num_seqs * q_len
    q = jnp.asarray(
        rng.standard_normal((total_tokens, num_q_heads, head_dim)) * 0.25,
        dtype=jnp.bfloat16,
    )
    k_bf16 = rng.standard_normal((total_tokens, num_kv_heads, head_dim)) * 0.25
    v_bf16 = rng.standard_normal((total_tokens, num_kv_heads, head_dim)) * 0.25
    k = jnp.asarray(k_bf16, dtype=jnp.float8_e4m3fn)
    v = jnp.asarray(v_bf16, dtype=jnp.float8_e4m3fn)

    cache_shape = K.get_kv_cache_shape(
        num_blocks, page_size, num_kv_heads, head_dim, jnp.float8_e4m3fn
    )
    kv_cache_init = jnp.asarray(
        rng.standard_normal(cache_shape) * 0.1, dtype=jnp.float8_e4m3fn
    )
    kv_lens = jnp.array([kv_len, kv_len], dtype=jnp.int32)
    page_indices = jnp.arange(num_blocks, dtype=jnp.int32)
    cu_q_lens = jnp.array([0, q_len, 2 * q_len], dtype=jnp.int32)
    distribution = jnp.array([0, 0, num_seqs], dtype=jnp.int32)

    out_ref, _ = K.ref_ragged_paged_attention(
        q,
        k,
        v,
        kv_cache_init,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        sliding_window=sliding_window,
        use_causal_mask=True,
        sm_scale=head_dim**-0.5,
    )
    out_pallas, _ = jax.jit(
        lambda q_, k_, v_, kv_, kl_, pi_, cql_, d_: K.ragged_paged_attention(
            q_,
            k_,
            v_,
            kv_,
            kl_,
            pi_,
            cql_,
            d_,
            sliding_window=sliding_window,
            use_causal_mask=True,
            sm_scale=head_dim**-0.5,
        )
    )(q, k, v, kv_cache_init, kv_lens, page_indices, cu_q_lens, distribution)

    np.testing.assert_allclose(
        np.asarray(out_pallas.astype(jnp.float32)),
        np.asarray(out_ref.astype(jnp.float32)),
        rtol=2e-2,
        atol=2e-2,
    )


def _capture_interpret_kv_updates(
    monkeypatch, *, kv_q_gap: int, q_len: int, sliding_window: int | None
) -> list[tuple[int, int]]:
    """Run RPA v3 DMA schedule in CPU interpret mode and collect KV write ranges."""
    monkeypatch.setattr(K, "get_tpu_version", lambda: 7)
    monkeypatch.setattr(
        K.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(vmem_capacity_bytes=64 * 1024 * 1024),
    )

    page_size = 128
    pages_per_seq = 24
    kv_len = kv_q_gap + q_len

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
            assert start // page_size == (stop - 1) // page_size, (start, stop)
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
        buff_dtype = buf_self.mem[key].dtype
        if value.dtype != buff_dtype:
            value = (
                value.reshape(-1)
                .view(buff_dtype)
                .reshape(buf_self.mem[key][rnge].shape)
            )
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
                jnp.zeros((q_len, 8, 128), jnp.bfloat16),
                jnp.zeros((q_len, 1, 128), jnp.float8_e4m3fn),
                jnp.zeros((q_len, 1, 128), jnp.float8_e4m3fn),
                jnp.zeros(
                    K.get_kv_cache_shape(
                        pages_per_seq, page_size, 1, 128, jnp.float8_e4m3fn
                    ),
                    jnp.float8_e4m3fn,
                ),
                jnp.array([kv_len], jnp.int32),
                jnp.arange(pages_per_seq, dtype=jnp.int32),
                jnp.array([0, q_len], jnp.int32),
                jnp.array([0, 0, 1], jnp.int32),
                sliding_window=sliding_window,
                use_causal_mask=True,
                sm_scale=128**-0.5,
                m_block_sizes=(512, 512, 128, 512),
                debug_mode=True,
            )
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    pat = re.compile(
        r"-----------start_update_kv_cache-----------\n"
        r"(?:\[RPA debug\] bkv_sem_idx=\d+\n)?"
        r"\[RPA debug\] seq_idx=\d+\n"
        r"\[RPA debug\] offset=(\d+)\n"
        r"\[RPA debug\] update_sz=(\d+)\n"
    )
    return [
        (int(m.group(1)), int(m.group(2))) for m in pat.finditer(stdout_buf.getvalue())
    ]


@pytest.mark.parametrize("kv_q_gap", [0, 1, 1000])
def test_rpa_v3_sliding_window_1_updates_all_kv_blocks_cpu(monkeypatch, kv_q_gap):
    """Verify earlier skipped bkv blocks flush to KV cache with sliding_window=1."""
    q_len = 1024
    updates_sw1 = _capture_interpret_kv_updates(
        monkeypatch, kv_q_gap=kv_q_gap, q_len=q_len, sliding_window=1
    )
    updates_none = _capture_interpret_kv_updates(
        monkeypatch, kv_q_gap=kv_q_gap, q_len=q_len, sliding_window=None
    )

    assert updates_sw1 == updates_none
    assert sum(sz for _, sz in updates_sw1) == q_len
    cursor = kv_q_gap
    for offset, sz in updates_sw1:
        assert offset == cursor
        cursor += sz
    assert cursor == kv_q_gap + q_len


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_q_gap", [0, 1, 1000])
def test_rpa_v3_sliding_window_1_kv_cache_parity_tpu(kv_q_gap):
    """On TPU, sliding_window=1 matches sliding_window=None KV cache writes."""
    _require_tpu()
    rng = np.random.default_rng(11 + kv_q_gap)
    page_size = 128
    pages_per_seq = 24
    num_kv_heads = 1
    num_q_heads = 8
    head_dim = 128
    q_len = 1024
    kv_len = kv_q_gap + q_len

    q = jnp.asarray(
        rng.standard_normal((q_len, num_q_heads, head_dim)) * 0.25, dtype=jnp.bfloat16
    )
    k = jnp.asarray(
        rng.standard_normal((q_len, num_kv_heads, head_dim)) * 0.25,
        dtype=jnp.float8_e4m3fn,
    )
    v = jnp.asarray(
        rng.standard_normal((q_len, num_kv_heads, head_dim)) * 0.25,
        dtype=jnp.float8_e4m3fn,
    )
    cache_shape = K.get_kv_cache_shape(
        pages_per_seq, page_size, num_kv_heads, head_dim, jnp.float8_e4m3fn
    )
    kv_cache_np = (rng.standard_normal(cache_shape) * 0.1).astype(np.float32)
    kv_lens = jnp.array([kv_len], dtype=jnp.int32)
    page_indices = jnp.arange(pages_per_seq, dtype=jnp.int32)
    cu_q_lens = jnp.array([0, q_len], dtype=jnp.int32)
    distribution = jnp.array([0, 0, 1], dtype=jnp.int32)

    fn = jax.jit(
        lambda q_, k_, v_, kv_, kl_, pi_, cql_, d_, sw_: K.ragged_paged_attention(
            q_,
            k_,
            v_,
            kv_,
            kl_,
            pi_,
            cql_,
            d_,
            sliding_window=sw_,
            use_causal_mask=True,
            sm_scale=head_dim**-0.5,
            m_block_sizes=(512, 512, 128, 512),
        ),
        static_argnums=(8,),
    )
    _, kv_cache_sw1 = fn(
        q.copy(),
        k.copy(),
        v.copy(),
        jnp.asarray(kv_cache_np, dtype=jnp.float8_e4m3fn),
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        1,
    )
    _, kv_cache_none = fn(
        q.copy(),
        k.copy(),
        v.copy(),
        jnp.asarray(kv_cache_np, dtype=jnp.float8_e4m3fn),
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        None,
    )

    np.testing.assert_array_equal(
        np.asarray(kv_cache_sw1.astype(jnp.float32)),
        np.asarray(kv_cache_none.astype(jnp.float32)),
    )

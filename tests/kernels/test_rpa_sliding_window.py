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
"""Tests for sliding-window mask dtype selection in RPA v3."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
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

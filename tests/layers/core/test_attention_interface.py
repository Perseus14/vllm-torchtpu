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
"""Tests for the parts of `attention_interface.py` that can run without a
real TPU kernel.

Most of `attention_interface.py` is glue around Pallas kernels: it reshapes
inputs, picks kernel parameters, checks arguments, and then hands off to a
kernel. The kernels themselves are tested in their own files under
`tests/kernels/`. This file covers the glue:

* writing new tokens into the KV cache (`update_cache`), which is ordinary
  array reshaping and scattering with no kernel involved;
* the SMEM-overflow guard around paged attention, which decides whether to
  call the kernel once or split the batch into smaller pieces;
* the request rows the RPA entries hand their kernel; and
* the up-front argument checks that raise a clear error before any kernel
  is ever called.

Because none of these tests dispatch a kernel, they run the same way on any
TPU generation and on CPU.
"""

import contextlib
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import parameterized

from vllm_torchtpu.kernels.mla.kv_cache_utils import (
    KVCacheLayout,
    KVCacheType,
    SparseMLAKVCacheSpec,
)
from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla_kernel
from vllm_torchtpu.layers.core import attention_interface
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata

# Sparse-MLA head dimensions. These are the only sizes the fp8 gather kernel
# accepts (see the assert in `sparse_mla_attention`), so the layout test below
# has to use them to get past the size check and reach the layout check.
LKV_DIM = 512
ROPE_DIM = 64
KV_PACKING = sparse_mla_kernel.get_dtype_packing(jnp.float8_e4m3fn)
# Two cache specs in the TensorCore layout and one in the SparseCore layout,
# so a test can hand `sparse_mla_attention` a mismatched pair.
NOPE_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.NOPE, KVCacheLayout.TENSORCORE, 16, 32, LKV_DIM, KV_PACKING
)
ROPE_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.ROPE, KVCacheLayout.TENSORCORE, 16, 32, ROPE_DIM, KV_PACKING
)
ROPE_SC_SPEC = SparseMLAKVCacheSpec.create(
    KVCacheType.ROPE, KVCacheLayout.SPARSECORE, 16, 32, ROPE_DIM, KV_PACKING
)


class UpdateCacheTest(parameterized.TestCase):
    """`update_cache` writes freshly computed keys or values into the paged
    KV cache.

    The cache is laid out as `(kv_heads, num_blocks, block_size, head_dim)`.
    The function has two very different code paths depending on whether it
    is handling a prefill (many tokens per sequence, written a whole block
    at a time) or a decode step (one token per sequence, written one slot at
    a time). Each test below builds a small cache, calls the function, and
    compares the result to the same update written out by hand.
    """

    def test_decode_writes_one_token_per_sequence(self):
        """Decode: each sequence contributes one new token, and it lands at
        the flat slot index given for that sequence. Every other slot in the
        cache must be left untouched."""
        K, L, S, H = 2, 3, 4, 5
        cache = jnp.zeros((K, L, S, H))
        operand = jnp.arange(2 * K * H, dtype=jnp.float32).reshape(2, K, 1, H)
        indices = jnp.array([1, 5], dtype=jnp.int32)

        updated = attention_interface.update_cache(False, cache, indices, operand)

        flat = updated.reshape(K, L * S, H)
        for b in range(2):
            for k in range(K):
                np.testing.assert_array_equal(flat[k, indices[b]], operand[b, k, 0])
        # Everything else stays zero.
        mask = jnp.ones((L * S,), dtype=bool).at[indices].set(False)
        for k in range(K):
            np.testing.assert_array_equal(flat[k, mask], 0)

    def test_prefill_writes_whole_blocks(self):
        """Prefill: the new tokens for a sequence are split into block-sized
        chunks and each chunk is written to the block it was assigned. With
        T=4 tokens and a block size of 2 that is two blocks."""
        B, K, T, H = 1, 2, 4, 3
        S = 2
        L = 4
        cache = jnp.zeros((K, L, S, H))
        operand = jnp.arange(B * K * T * H, dtype=jnp.float32).reshape(B, K, T, H)
        indices = jnp.array([0, 1], dtype=jnp.int32)

        updated = attention_interface.update_cache(True, cache, indices, operand)

        expected = cache.at[:, indices, :, :].set(
            jnp.swapaxes(operand, 0, 1).reshape(K, B * T // S, S, H)
        )
        np.testing.assert_array_equal(updated, expected)

    def test_prefill_sliding_window_keeps_only_the_tail(self):
        """Prefill with a sliding window: when a prompt is longer than the
        window, only the most recent `sliding_window` tokens are kept. The
        earlier tokens must not be written to the cache at all."""
        B, K, T, H = 1, 2, 6, 3
        sliding_window = 4
        S = 2
        L = 4
        cache = jnp.zeros((K, L, S, H))
        operand = jnp.arange(B * K * T * H, dtype=jnp.float32).reshape(B, K, T, H)
        indices = jnp.array([0, 1], dtype=jnp.int32)

        updated = attention_interface.update_cache(
            True,
            cache,
            indices,
            operand,
            prefill_seq_len=jnp.array(T),
            sliding_window=sliding_window,
        )

        # start = max(0, T - sliding_window) = 2: only the last 4 tokens land
        # in the cache, not the first two.
        tail = operand[:, :, T - sliding_window :, :]
        expected = cache.at[:, indices, :, :].set(
            jnp.swapaxes(tail, 0, 1).reshape(K, sliding_window // S, S, H)
        )
        np.testing.assert_array_equal(updated, expected)


class PagedAttentionGuardedSmemTest(parameterized.TestCase):
    """`paged_attention_with_guarded_smem` protects the paged attention
    kernel from running out of SMEM.

    The kernel keeps every sequence's page table in SMEM, which is small
    and fixed in size. When the total number of page indices is under
    `MAX_ALLOWED_PAGE_INDICES_N`, the function just calls the kernel once.
    When it is over, the function splits the batch into equal-sized smaller
    batches, runs the kernel on each one, and stitches the outputs back
    together.

    The real kernel is replaced with a stub that records how it was called
    and returns `q + 1`. The splitting logic does not depend on what the
    kernel computes, so the stub is enough to check it.
    """

    def test_small_batch_calls_kernel_directly(self):
        """A batch under the limit is passed straight to the kernel in a
        single call, with the page table unchanged."""
        calls = []

        def fake_kernel(q, k_pages, v_pages, lengths, page_indices):
            calls.append(page_indices.shape)
            return q + 1.0

        q = jnp.zeros((4, 2, 8))
        lengths = jnp.zeros((4,), jnp.int32)
        page_indices = jnp.zeros((4, 2), jnp.int32)

        out = attention_interface.paged_attention_with_guarded_smem(
            fake_kernel, q, q, q, lengths, page_indices
        )

        self.assertEqual(calls, [(4, 2)])
        np.testing.assert_array_equal(out, jnp.ones_like(q))

    def test_oversized_batch_splits_into_minibatches(self):
        """A batch over the limit is split up: the kernel is called more
        than once, each time on a slice of the page table, and the combined
        output has the same shape as the input.

        This runs with `jax.disable_jit()`. The split is plain Python (a
        `for` loop and some reshapes), which is all this test is checking.
        Compiling the split for a real TPU at the size needed to trigger it
        is a separate concern for the kernel owners, and on some hosts it
        currently crashes the XLA compiler.
        """
        calls = []

        def fake_kernel(q, k_pages, v_pages, lengths, page_indices):
            calls.append(page_indices.shape)
            return q + 1.0

        max_n = attention_interface.MAX_ALLOWED_PAGE_INDICES_N
        batch_size = 4
        blocks_per_seq = max_n // batch_size + 1  # size > max_n
        self.assertGreater(batch_size * blocks_per_seq, max_n)

        q = jnp.zeros((batch_size, 1, 1))
        lengths = jnp.zeros((batch_size,), jnp.int32)
        page_indices = jnp.zeros((batch_size, blocks_per_seq), jnp.int32)

        with jax.disable_jit():
            out = attention_interface.paged_attention_with_guarded_smem(
                fake_kernel, q, q, q, lengths, page_indices
            )

        self.assertGreater(len(calls), 1)
        self.assertEqual(out.shape, q.shape)
        np.testing.assert_array_equal(out, jnp.ones_like(q))


class ShardedRaggedPagedAttentionValidationTest(parameterized.TestCase):
    """Argument checks in `sharded_ragged_paged_attention` that fail fast,
    before the function builds the sharded kernel call."""

    def test_attention_sink_requires_hd64(self):
        """Attention sinks are only implemented in the head_dim=64 kernel
        variant. Passing one with any other head size must raise a clear
        `NotImplementedError` rather than a confusing kernel failure. The
        check happens before `mesh` or `kv_cache` are read, so both can be
        placeholders here."""
        head_dim = 32  # != 64, so use_hd64 is False
        q = jnp.zeros((4, 2, head_dim))
        kv_lens = jnp.zeros((1,), jnp.int32)
        page_indices = jnp.zeros((1,), jnp.int32)
        cu_q_lens = jnp.zeros((1,), jnp.int32)
        distribution = jnp.zeros((3,), jnp.int32)
        attention_sink = jnp.zeros((2,))

        with self.assertRaisesRegex(NotImplementedError, "head_dim==64"):
            attention_interface.sharded_ragged_paged_attention(
                None,  # mesh: unused before the raise
                q,
                q,
                q,
                jnp.zeros((1,)),  # kv_cache: unused before the raise
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                attention_sink,
                sm_scale=1.0,
            )


class LiveRowsReachTheKernelTest(parameterized.TestCase):
    """An 8-token step out of 16 request rows: the kernels that scalar-prefetch
    the page table (RPA v3, hd64, bundled) get 8 rows and a distribution
    clamped to them; the batched kernel gets all 16."""

    max_num_seqs, num_tokens, pages_per_seq = 16, 8, 4

    def _metadata(self):
        n = self.max_num_seqs
        return (
            jnp.zeros((n,), jnp.int32),
            jnp.zeros((n * self.pages_per_seq,), jnp.int32),
            jnp.zeros((n + 1,), jnp.int32),
            jnp.array([n, n, n], jnp.int32),
        )

    @staticmethod
    def _fake_kernel(seen):
        def fake(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist, *_, **__):
            seen.update(rows=kv_lens.shape[0], pages=page_indices.shape[0])
            seen.update(cu=cu_q_lens.shape[0])
            if not isinstance(dist, jax.core.Tracer):
                seen.update(dist=dist.tolist())
            return q, kv_cache

        return fake

    def _expect(self, seen, rows, dist=True):
        expected = {"rows": rows, "pages": rows * self.pages_per_seq, "cu": rows + 1}
        if dist:
            expected["dist"] = [rows] * 3
        self.assertEqual(seen, expected)

    @parameterized.named_parameters(
        ("v3", 128, "ragged_paged_attention", 8),
        ("hd64", 64, "ragged_paged_attention_hd64", 8),
        ("batched", 128, None, 16),
    )
    def test_sharded_entry(self, head_dim, kernel_name, rows):
        seen = {}
        fake = self._fake_kernel(seen)
        q = jnp.zeros((self.num_tokens, 2, head_dim))
        patch = (
            mock.patch.object(attention_interface, kernel_name, fake)
            if kernel_name
            else contextlib.nullcontext()
        )
        with patch:
            attention_interface.sharded_ragged_paged_attention(
                None,
                q,
                q,
                q,
                jnp.zeros((1,)),
                *self._metadata(),
                None,
                sm_scale=1.0,
                rpa_func=fake,
                shard=False,
            )
        self._expect(seen, rows)

    def test_bundled(self):
        seen = {}
        fake = self._fake_kernel(seen)

        def fake_bundled(q, k, v, bundle, layer_idx, *meta, **kwargs):
            return fake(q, k, v, bundle, *meta)

        kv_lens, page_indices, cu_q_lens, dist = self._metadata()
        q = jnp.zeros((self.num_tokens, 2, 128))
        mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("model",))
        with mock.patch(
            "vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel."
            "ragged_paged_attention_bundled",
            fake_bundled,
        ):
            attention_interface.attention_bundled(
                jnp.zeros((1, 1, 1, 1, 1, 1)),
                jnp.int32(0),
                q,
                q,
                q,
                AttentionMetadata(
                    input_positions=None,
                    block_tables=page_indices,
                    seq_lens=kv_lens,
                    query_start_loc=cu_q_lens,
                    request_distribution=dist,
                ),
                mesh,
            )
        # The kernel runs under shard_map, so only shapes are concrete here.
        self._expect(seen, self.num_tokens, dist=False)


class SparseMlaAttentionLayoutValidationTest(parameterized.TestCase):
    """Argument checks in `sparse_mla_attention` that fail fast, before the
    function builds the sharded kernel call."""

    def test_mismatched_layouts_raise(self):
        """The NoPE and RoPE caches must use the same memory layout (both
        TensorCore or both SparseCore). Handing the function one of each
        must raise a `ValueError` naming both layouts. All the array
        arguments here are zeros of the right shape; only the two layout
        specs matter for this check."""
        mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("x",))

        with self.assertRaisesRegex(ValueError, "matching NoPE and RoPE layouts"):
            attention_interface.sparse_mla_attention(
                jnp.zeros((1, 2, LKV_DIM), jnp.bfloat16),
                jnp.zeros((1, 2, ROPE_DIM), jnp.bfloat16),
                jnp.zeros((1, LKV_DIM), jnp.float8_e4m3fn),
                jnp.zeros((1, ROPE_DIM), jnp.float8_e4m3fn),
                jnp.zeros(NOPE_SPEC.shape, NOPE_SPEC.jax_dtype),
                jnp.zeros(ROPE_SC_SPEC.shape, ROPE_SC_SPEC.jax_dtype),
                jnp.zeros((1, 1), jnp.int32),
                jnp.zeros((1,), jnp.int32),
                jnp.zeros((4,), jnp.int32),
                jnp.zeros((2,), jnp.int32),
                jnp.zeros((3,), jnp.int32),
                mesh,
                NOPE_SPEC,
                ROPE_SC_SPEC,
            )


class SparseMlaSupportsSplitQTest(parameterized.TestCase):
    def test_supports_split_q(self):
        """`supports_split_q` enforces the kernel's `q_pe=` envelope."""
        q_ok = jnp.ones((4, 2, LKV_DIM), jnp.bfloat16)
        pe_ok = jnp.ones((4, 2, ROPE_DIM), jnp.bfloat16)
        self.assertTrue(sparse_mla_kernel.supports_split_q(q_ok, pe_ok))
        # Non-3D inputs.
        self.assertFalse(sparse_mla_kernel.supports_split_q(q_ok[0], pe_ok[0]))
        # Unpacked bf16 head count (1 < packing 2).
        self.assertFalse(
            sparse_mla_kernel.supports_split_q(q_ok[:, :1, :], pe_ok[:, :1, :])
        )
        # Nope dim not a multiple of 128 (e.g. 448 = 3 * 128 + 64).
        self.assertFalse(sparse_mla_kernel.supports_split_q(q_ok[..., :448], pe_ok))
        # Mismatched leading shape or dtype.
        self.assertFalse(sparse_mla_kernel.supports_split_q(q_ok[:2], pe_ok))
        self.assertFalse(
            sparse_mla_kernel.supports_split_q(q_ok, pe_ok.astype(jnp.float32))
        )


def _call_sparse_mla(dcp: bool, ql_nope, q_pe):
    """Runs the non-DCP or DCP entry point on minimal inputs; returns (out, lse)."""
    tokens = ql_nope.shape[0]
    common = (
        jnp.zeros((tokens, LKV_DIM), jnp.float8_e4m3fn),
        jnp.zeros((tokens, ROPE_DIM), jnp.float8_e4m3fn),
    )
    tail = (
        jnp.ones((1,), jnp.int32),
        jnp.zeros((tokens,), jnp.int32),
        jnp.array([0, tokens], jnp.int32),
        jnp.array([0, 0, 1], jnp.int32),
    )
    if not dcp:
        mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("x",))
        _, _, out = attention_interface.sparse_mla_attention(
            ql_nope,
            q_pe,
            *common,
            jnp.zeros(NOPE_SPEC.shape, NOPE_SPEC.jax_dtype),
            jnp.zeros(ROPE_SPEC.shape, ROPE_SPEC.jax_dtype),
            jnp.zeros((tokens, 1), jnp.int32),
            *tail,
            mesh,
            NOPE_SPEC,
            ROPE_SPEC,
        )
        return out, None
    dcp_size = 2
    devices = jax.local_devices()
    if len(devices) < dcp_size:
        pytest.skip(f"needs {dcp_size} local devices, got {len(devices)}")
    mesh = jax.sharding.Mesh(np.array(devices[:dcp_size]), ("dcp",))
    _, _, out, lse = attention_interface.sparse_mla_attention_dcp(
        ql_nope,
        q_pe,
        *common,
        jnp.zeros(
            (dcp_size * NOPE_SPEC.shape[0], *NOPE_SPEC.shape[1:]), NOPE_SPEC.jax_dtype
        ),
        jnp.zeros(
            (dcp_size * ROPE_SPEC.shape[0], *ROPE_SPEC.shape[1:]), ROPE_SPEC.jax_dtype
        ),
        jnp.zeros((dcp_size * tokens, 1), jnp.int32),
        *tail,
        mesh,
        NOPE_SPEC,
        ROPE_SPEC,
        dcp_axis_name="dcp",
        dcp_size=dcp_size,
        interleave_size=1,
    )
    return out, lse


@pytest.mark.parametrize(
    "dcp",
    [
        pytest.param(False, id="non_dcp"),
        pytest.param(True, marks=pytest.mark.tpu_test, id="dcp"),
    ],
)
@pytest.mark.parametrize(
    "split_q, num_heads, expect_split",
    [
        (False, 2, False),
        (False, 1, False),
        (True, 2, True),
        # Unpacked per-device head count (1 < bf16 packing 2) falls back to the
        # concat path (`prepare_q_inputs` pads heads) instead of raising in
        # `static_validate_inputs`.
        (True, 1, False),
    ],
)
def test_split_q_plumbing(dcp: bool, split_q: bool, num_heads: int, expect_split: bool):
    """Both sparse MLA entry points pass `q_pe` separately when
    `TPU_MLA_SPARSE_SPLIT_Q` is on and heads are packed (DCP also exporting a
    lane-dense lse), and otherwise concat `[ql_nope, q_pe]`, warning once when
    the flag asked for a split the shapes cannot take."""
    tokens = 4
    ql_nope = jnp.ones((tokens, num_heads, LKV_DIM), jnp.bfloat16)
    q_pe = jnp.ones((tokens, num_heads, ROPE_DIM), jnp.bfloat16)
    recorded: dict[str, object] = {}

    def fake_kernel(q, kv_nope, kv_rope, *args, **kwargs):
        del kv_nope, kv_rope, args
        recorded["q_shape"] = q.shape
        recorded["q_pe_shape"] = kwargs["q_pe"].shape if "q_pe" in kwargs else None
        recorded["lse_lane_dense"] = kwargs.get("lse_lane_dense", False)
        if dcp:
            return q, jnp.zeros((q.shape[0], num_heads), jnp.float32)
        return q

    kernel_target = (
        (attention_interface.sparse_mla_kernel, "sparse_ragged_paged_attention")
        if dcp
        else (attention_interface, "sparse_mla_ragged_paged_attention")
    )
    writer = "update_sparse_mla_kv_cache_dcp" if dcp else "update_sparse_mla_kv_cache"
    with (
        mock.patch.object(attention_interface.envs, "TPU_MLA_SPARSE_SPLIT_Q", split_q),
        mock.patch.object(*kernel_target, side_effect=fake_kernel),
        mock.patch.object(
            attention_interface,
            writer,
            side_effect=lambda nope, rope, *a, **kw: (nope, rope),
        ),
        mock.patch.object(attention_interface.logger, "warning_once") as mock_warn,
    ):
        out, lse = _call_sparse_mla(dcp, ql_nope, q_pe)

    rows = 2 * tokens if dcp else tokens
    assert out.shape == (rows, num_heads, LKV_DIM)
    if dcp:
        assert lse.shape == (rows, num_heads)
        assert recorded["lse_lane_dense"] == expect_split
    if expect_split:
        assert recorded["q_shape"] == (tokens, num_heads, LKV_DIM)
        assert recorded["q_pe_shape"] == (tokens, num_heads, ROPE_DIM)
    else:
        assert recorded["q_pe_shape"] is None
        assert recorded["q_shape"] == (tokens, num_heads, LKV_DIM + ROPE_DIM)
    if split_q and not expect_split:
        mock_warn.assert_called_once()
        assert mock_warn.call_args.args[1] == (num_heads, LKV_DIM)
        assert mock_warn.call_args.args[3] == (num_heads, ROPE_DIM)
    else:
        mock_warn.assert_not_called()


def test_ergo_rpa_tuned_blocks_flag_default_and_compile_hashed(monkeypatch):
    """``VLLM_TPU_ERGO_RPA_TUNED_BLOCKS`` is default-off and compile-hashed."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import tpu_compiler

    monkeypatch.delenv("VLLM_TPU_ERGO_RPA_TUNED_BLOCKS", raising=False)
    assert envs.VLLM_TPU_ERGO_RPA_TUNED_BLOCKS is False
    assert "VLLM_TPU_ERGO_RPA_TUNED_BLOCKS" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_RPA_TUNED_BLOCKS"]
        is False
    )

    monkeypatch.setenv("VLLM_TPU_ERGO_RPA_TUNED_BLOCKS", "1")
    assert envs.VLLM_TPU_ERGO_RPA_TUNED_BLOCKS is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_RPA_TUNED_BLOCKS"]
        is True
    )


@pytest.mark.parametrize(
    "flag, num_tokens, sw, pages_per_seq, kv_dtype, expected",
    [
        (False, 128, 512, 80, jnp.float8_e4m3fn, None),
        (True, 128, 512, 80, jnp.float8_e4m3fn, (8, 512, 8, 512)),
        (True, 128, None, 80, jnp.float8_e4m3fn, (8, 4096, 8, 512)),
        (True, 1024, 512, 80, jnp.float8_e4m3fn, (512, 512, 128, 512)),
        (True, 1024, None, 80, jnp.float8_e4m3fn, (256, 2048, 128, 512)),
        (True, 128, None, 12, jnp.float8_e4m3fn, (8, 1536, 8, 512)),
        # DSpark sw=32768 bf16 KV caps bkv at 2048 (~4 MiB double-buffered VMEM).
        (True, 128, 32768, 80, jnp.bfloat16, (8, 2048, 8, 512)),
        (True, 128, 32768, 80, jnp.float8_e4m3fn, (8, 4096, 8, 512)),
        (True, 1024, 32768, 80, jnp.bfloat16, (256, 2048, 128, 512)),
        (True, 128, 0, 80, jnp.float8_e4m3fn, None),
    ],
)
def test_ergo_rpa_tuned_blocks_sharded_dispatch(
    monkeypatch, flag, num_tokens, sw, pages_per_seq, kv_dtype, expected
):
    """``sharded_ragged_paged_attention`` sets Ergo ``m_block_sizes`` when eligible."""
    monkeypatch.setattr(
        attention_interface.envs, "VLLM_TPU_ERGO_RPA_TUNED_BLOCKS", flag
    )

    recorded: dict[str, object] = {}

    def fake_rpa(q, k, v, kv_cache, *args, **kwargs):
        del k, v, args
        recorded["m_block_sizes"] = kwargs.get("m_block_sizes")
        return q, kv_cache

    mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("model",))
    max_seqs = 16
    q = jnp.zeros((num_tokens, 8, 128), jnp.bfloat16)
    k = jnp.zeros((num_tokens, 1, 128), kv_dtype)
    v = jnp.zeros((num_tokens, 1, 128), kv_dtype)
    packing = 4 if kv_dtype == jnp.float8_e4m3fn else 2
    kv_cache = jnp.zeros((4, 128, 1, packing, 128), kv_dtype)
    kv_lens = jnp.zeros((max_seqs,), jnp.int32)
    page_indices = jnp.zeros((max_seqs * pages_per_seq,), jnp.int32)
    cu_q_lens = jnp.zeros((max_seqs + 1,), jnp.int32)
    distribution = jnp.zeros((3,), jnp.int32)

    with (
        mock.patch.object(
            attention_interface.rpa_default, "ragged_paged_attention", fake_rpa
        ),
        mock.patch.object(attention_interface, "ragged_paged_attention", fake_rpa),
    ):
        attention_interface.sharded_ragged_paged_attention(
            mesh,
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            attention_sink=None,
            sm_scale=128**-0.5,
            attention_chunk_size=sw,
            rpa_func=fake_rpa,
        )

    assert recorded["m_block_sizes"] == expected


def test_ergo_rpa_tuned_blocks_bundled_and_local_draft_guard(monkeypatch):
    """Bundled path sets tuned ``m_block_sizes``; local ``kv_block_cap`` stays."""
    import vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel as rpa_v3_kernel

    monkeypatch.setattr(
        attention_interface.envs, "VLLM_TPU_ERGO_RPA_TUNED_BLOCKS", True
    )
    mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("model",))
    max_seqs = 16
    pages_per_seq = 80
    md = AttentionMetadata(
        input_positions=None,
        block_tables=jnp.zeros((max_seqs * pages_per_seq,), jnp.int32),
        seq_lens=jnp.zeros((max_seqs,), jnp.int32),
        query_start_loc=jnp.zeros((max_seqs + 1,), jnp.int32),
        request_distribution=jnp.zeros((3,), jnp.int32),
    )

    recorded_bundled: list[object] = []

    def fake_bundled(q, k, v, flat_bundle, layer_idx, *args, **kwargs):
        del k, v, layer_idx, args
        recorded_bundled.append(kwargs.get("m_block_sizes"))
        return q, flat_bundle

    with mock.patch.object(
        rpa_v3_kernel, "ragged_paged_attention_bundled", fake_bundled
    ):
        for num_tokens, sw in [(128, 512), (1024, None)]:
            attention_interface.attention_bundled(
                jnp.zeros((4, 2, 128, 1, 4, 128), jnp.float8_e4m3fn),
                jnp.int32(0),
                jnp.zeros((num_tokens, 8, 128), jnp.bfloat16),
                jnp.zeros((num_tokens, 1, 128), jnp.float8_e4m3fn),
                jnp.zeros((num_tokens, 1, 128), jnp.float8_e4m3fn),
                md,
                mesh,
                attention_chunk_size=sw,
            )

    assert recorded_bundled == [(8, 512, 8, 512), (256, 2048, 128, 512)]

    # Local draft (shard=False, kv_block_cap=1024) keeps capped defaults.
    recorded_local: dict[str, object] = {}

    def fake_local(q, k, v, kv_cache, *args, **kwargs):
        del k, v, args
        recorded_local["m_block_sizes"] = kwargs.get("m_block_sizes")
        return q, kv_cache

    with (
        mock.patch.object(
            attention_interface.rpa_default, "get_tpu_version", return_value=7
        ),
        mock.patch.object(attention_interface, "ragged_paged_attention", fake_local),
    ):
        attention_interface.sharded_ragged_paged_attention(
            mesh,
            jnp.zeros((128, 8, 128), jnp.bfloat16),
            jnp.zeros((128, 1, 128), jnp.float8_e4m3fn),
            jnp.zeros((128, 1, 128), jnp.float8_e4m3fn),
            jnp.zeros((4, 128, 1, 4, 128), jnp.float8_e4m3fn),
            md.seq_lens,
            md.block_tables,
            md.query_start_loc,
            md.request_distribution,
            attention_sink=None,
            sm_scale=128**-0.5,
            attention_chunk_size=None,
            rpa_func=fake_local,
            shard=False,
            kv_block_cap=1024,
        )

    assert recorded_local["m_block_sizes"] == (64, 1024, 64, 512)


def test_ergo_rpa_split_spec_decode_flag_default_and_compile_hashed(monkeypatch):
    """``VLLM_TPU_ERGO_RPA_SPLIT_SPEC_DECODE`` is default-off and compile-hashed."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import tpu_compiler

    monkeypatch.delenv("VLLM_TPU_ERGO_RPA_SPLIT_SPEC_DECODE", raising=False)
    assert envs.VLLM_TPU_ERGO_RPA_SPLIT_SPEC_DECODE is False
    assert (
        "VLLM_TPU_ERGO_RPA_SPLIT_SPEC_DECODE"
        not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_RPA_SPLIT_SPEC_DECODE"]
        is False
    )

    monkeypatch.setenv("VLLM_TPU_ERGO_RPA_SPLIT_SPEC_DECODE", "1")
    assert envs.VLLM_TPU_ERGO_RPA_SPLIT_SPEC_DECODE is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_RPA_SPLIT_SPEC_DECODE"]
        is True
    )


@pytest.mark.parametrize(
    "split_flag, tuned_flag, num_tokens, sw, pages_per_seq, kv_dtype, exp_small, exp_m",
    [
        (False, True, 1024, 512, 80, jnp.float8_e4m3fn, None, (512, 512, 128, 512)),
        (True, True, 128, 512, 80, jnp.float8_e4m3fn, None, (8, 512, 8, 512)),
        (True, True, 256, None, 80, jnp.float8_e4m3fn, None, (8, 4096, 8, 512)),
        (
            True,
            True,
            1024,
            512,
            80,
            jnp.float8_e4m3fn,
            (8, 512, 8, 512),
            (512, 512, 128, 512),
        ),
        (
            True,
            True,
            1024,
            None,
            80,
            jnp.float8_e4m3fn,
            (8, 4096, 8, 512),
            (256, 2048, 128, 512),
        ),
        (
            True,
            True,
            1024,
            32768,
            80,
            jnp.bfloat16,
            (8, 2048, 8, 512),
            (256, 2048, 128, 512),
        ),
        (
            True,
            True,
            1024,
            None,
            12,
            jnp.float8_e4m3fn,
            (8, 1536, 8, 512),
            (256, 1536, 128, 512),
        ),
        (True, False, 1024, None, 80, jnp.float8_e4m3fn, (8, 4096, 8, 512), None),
    ],
)
def test_ergo_rpa_split_spec_decode_dispatch(
    monkeypatch,
    split_flag,
    tuned_flag,
    num_tokens,
    sw,
    pages_per_seq,
    kv_dtype,
    exp_small,
    exp_m,
):
    """Both sharded and bundled paths forward ``small_q_block_sizes`` cleanly."""
    import vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel as rpa_v3_kernel

    monkeypatch.setattr(
        attention_interface.envs, "VLLM_TPU_ERGO_RPA_SPLIT_SPEC_DECODE", split_flag
    )
    monkeypatch.setattr(
        attention_interface.envs, "VLLM_TPU_ERGO_RPA_TUNED_BLOCKS", tuned_flag
    )

    recorded_sharded: dict[str, object] = {}

    def fake_rpa(q, k, v, kv_cache, *args, **kwargs):
        del k, v, args
        recorded_sharded["small_q_block_sizes"] = kwargs.get("small_q_block_sizes")
        recorded_sharded["m_block_sizes"] = kwargs.get("m_block_sizes")
        return q, kv_cache

    mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("model",))
    max_seqs = 16
    q = jnp.zeros((num_tokens, 8, 128), jnp.bfloat16)
    k = jnp.zeros((num_tokens, 1, 128), kv_dtype)
    v = jnp.zeros((num_tokens, 1, 128), kv_dtype)
    packing = 4 if kv_dtype == jnp.float8_e4m3fn else 2
    kv_cache = jnp.zeros((4, 128, 1, packing, 128), kv_dtype)
    kv_lens = jnp.zeros((max_seqs,), jnp.int32)
    page_indices = jnp.zeros((max_seqs * pages_per_seq,), jnp.int32)
    cu_q_lens = jnp.zeros((max_seqs + 1,), jnp.int32)
    distribution = jnp.zeros((3,), jnp.int32)

    with (
        mock.patch.object(
            attention_interface.rpa_default, "ragged_paged_attention", fake_rpa
        ),
        mock.patch.object(attention_interface, "ragged_paged_attention", fake_rpa),
    ):
        attention_interface.sharded_ragged_paged_attention(
            mesh,
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            attention_sink=None,
            sm_scale=128**-0.5,
            attention_chunk_size=sw,
            rpa_func=fake_rpa,
        )

    assert recorded_sharded["small_q_block_sizes"] == exp_small
    assert recorded_sharded["m_block_sizes"] == exp_m

    recorded_bundled: dict[str, object] = {}

    def fake_bundled(q_, k_, v_, flat_bundle, layer_idx, *args, **kwargs):
        del k_, v_, layer_idx, args
        recorded_bundled["small_q_block_sizes"] = kwargs.get("small_q_block_sizes")
        recorded_bundled["m_block_sizes"] = kwargs.get("m_block_sizes")
        return q_, flat_bundle

    md = AttentionMetadata(
        input_positions=None,
        block_tables=page_indices,
        seq_lens=kv_lens,
        query_start_loc=cu_q_lens,
        request_distribution=distribution,
    )
    with mock.patch.object(
        rpa_v3_kernel, "ragged_paged_attention_bundled", fake_bundled
    ):
        attention_interface.attention_bundled(
            jnp.zeros((4, 2, 128, 1, packing, 128), kv_dtype),
            jnp.int32(0),
            q,
            k,
            v,
            md,
            mesh,
            attention_chunk_size=sw,
        )

    assert recorded_bundled["small_q_block_sizes"] == exp_small
    assert recorded_bundled["m_block_sizes"] == exp_m


def test_ergo_rpa_split_spec_decode_local_draft_guard(monkeypatch):
    """Local draft path (``shard=False, kv_block_cap=1024``) never splits."""
    monkeypatch.setattr(
        attention_interface.envs, "VLLM_TPU_ERGO_RPA_SPLIT_SPEC_DECODE", True
    )
    monkeypatch.setattr(
        attention_interface.envs, "VLLM_TPU_ERGO_RPA_TUNED_BLOCKS", True
    )
    mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("model",))
    max_seqs, pages_per_seq = 16, 80
    recorded_local: dict[str, object] = {}

    def fake_local(q, k, v, kv_cache, *args, **kwargs):
        del k, v, args
        recorded_local["small_q_block_sizes"] = kwargs.get("small_q_block_sizes")
        return q, kv_cache

    with (
        mock.patch.object(
            attention_interface.rpa_default, "get_tpu_version", return_value=7
        ),
        mock.patch.object(attention_interface, "ragged_paged_attention", fake_local),
    ):
        attention_interface.sharded_ragged_paged_attention(
            mesh,
            jnp.zeros((1024, 8, 128), jnp.bfloat16),
            jnp.zeros((1024, 1, 128), jnp.float8_e4m3fn),
            jnp.zeros((1024, 1, 128), jnp.float8_e4m3fn),
            jnp.zeros((4, 128, 1, 4, 128), jnp.float8_e4m3fn),
            jnp.zeros((max_seqs,), jnp.int32),
            jnp.zeros((max_seqs * pages_per_seq,), jnp.int32),
            jnp.zeros((max_seqs + 1,), jnp.int32),
            jnp.zeros((3,), jnp.int32),
            attention_sink=None,
            sm_scale=128**-0.5,
            attention_chunk_size=None,
            rpa_func=fake_local,
            shard=False,
            kv_block_cap=1024,
        )

    assert recorded_local["small_q_block_sizes"] is None


def test_ergo_rpa_decode_blocks_flag_default_and_compile_hashed(monkeypatch):
    """``VLLM_TPU_ERGO_RPA_DECODE_BLOCKS`` is default-off and compile-hashed."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import tpu_compiler

    monkeypatch.delenv("VLLM_TPU_ERGO_RPA_DECODE_BLOCKS", raising=False)
    assert envs.VLLM_TPU_ERGO_RPA_DECODE_BLOCKS is False
    assert (
        "VLLM_TPU_ERGO_RPA_DECODE_BLOCKS" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_RPA_DECODE_BLOCKS"]
        is False
    )

    monkeypatch.setenv("VLLM_TPU_ERGO_RPA_DECODE_BLOCKS", "1")
    assert envs.VLLM_TPU_ERGO_RPA_DECODE_BLOCKS is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_RPA_DECODE_BLOCKS"]
        is True
    )


@pytest.mark.parametrize(
    "decode_flag, num_tokens, sw, pages_per_seq, kv_dtype, exp_d",
    [
        (False, 1024, 512, 80, jnp.float8_e4m3fn, None),
        (True, 128, 512, 80, jnp.float8_e4m3fn, (1, 1024, 1, 1024)),
        (True, 1024, 512, 80, jnp.float8_e4m3fn, (1, 1024, 1, 1024)),
        (True, 2048, None, 80, jnp.float8_e4m3fn, None),
        (True, 1024, 32768, 80, jnp.bfloat16, None),
        (True, 1024, 512, 4, jnp.float8_e4m3fn, (1, 512, 1, 512)),
        (True, 1024, 0, 80, jnp.float8_e4m3fn, None),
    ],
)
def test_ergo_rpa_decode_blocks_dispatch(
    monkeypatch, decode_flag, num_tokens, sw, pages_per_seq, kv_dtype, exp_d
):
    """Sharded and bundled paths forward ``d_block_sizes`` cleanly when opted in."""
    import vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel as rpa_v3_kernel

    monkeypatch.setattr(
        attention_interface.envs, "VLLM_TPU_ERGO_RPA_DECODE_BLOCKS", decode_flag
    )

    recorded_sharded: dict[str, object] = {}

    def fake_rpa(q, k, v, kv_cache, *args, **kwargs):
        del k, v, args
        recorded_sharded["d_block_sizes"] = kwargs.get("d_block_sizes")
        return q, kv_cache

    mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("model",))
    max_seqs = 16
    q = jnp.zeros((num_tokens, 8, 128), jnp.bfloat16)
    k = jnp.zeros((num_tokens, 1, 128), kv_dtype)
    v = jnp.zeros((num_tokens, 1, 128), kv_dtype)
    packing = 4 if kv_dtype == jnp.float8_e4m3fn else 2
    kv_cache = jnp.zeros((4, 128, 1, packing, 128), kv_dtype)
    kv_lens = jnp.zeros((max_seqs,), jnp.int32)
    page_indices = jnp.zeros((max_seqs * pages_per_seq,), jnp.int32)
    cu_q_lens = jnp.zeros((max_seqs + 1,), jnp.int32)
    distribution = jnp.zeros((3,), jnp.int32)

    with (
        mock.patch.object(
            attention_interface.rpa_default, "ragged_paged_attention", fake_rpa
        ),
        mock.patch.object(attention_interface, "ragged_paged_attention", fake_rpa),
    ):
        attention_interface.sharded_ragged_paged_attention(
            mesh,
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            attention_sink=None,
            sm_scale=128**-0.5,
            attention_chunk_size=sw,
            rpa_func=fake_rpa,
        )

    assert recorded_sharded["d_block_sizes"] == exp_d

    recorded_bundled: dict[str, object] = {}

    def fake_bundled(q_, k_, v_, flat_bundle, layer_idx, *args, **kwargs):
        del k_, v_, layer_idx, args
        recorded_bundled["d_block_sizes"] = kwargs.get("d_block_sizes")
        return q_, flat_bundle

    md = AttentionMetadata(
        input_positions=None,
        block_tables=page_indices,
        seq_lens=kv_lens,
        query_start_loc=cu_q_lens,
        request_distribution=distribution,
    )
    with mock.patch.object(
        rpa_v3_kernel, "ragged_paged_attention_bundled", fake_bundled
    ):
        attention_interface.attention_bundled(
            jnp.zeros((4, 2, 128, 1, packing, 128), kv_dtype),
            jnp.int32(0),
            q,
            k,
            v,
            md,
            mesh,
            attention_chunk_size=sw,
        )

    assert recorded_bundled["d_block_sizes"] == exp_d


def test_ergo_rpa_decode_blocks_local_draft_guard(monkeypatch):
    """Local draft path keeps capped ``d_block_sizes``."""
    monkeypatch.setattr(
        attention_interface.envs, "VLLM_TPU_ERGO_RPA_DECODE_BLOCKS", True
    )
    mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ("model",))
    max_seqs, pages_per_seq = 16, 80
    recorded_local: dict[str, object] = {}

    def fake_local(q, k, v, kv_cache, *args, **kwargs):
        del k, v, args
        recorded_local["d_block_sizes"] = kwargs.get("d_block_sizes")
        return q, kv_cache

    with (
        mock.patch.object(
            attention_interface.rpa_default, "get_tpu_version", return_value=7
        ),
        mock.patch.object(attention_interface, "ragged_paged_attention", fake_local),
    ):
        attention_interface.sharded_ragged_paged_attention(
            mesh,
            jnp.zeros((1024, 8, 128), jnp.bfloat16),
            jnp.zeros((1024, 1, 128), jnp.float8_e4m3fn),
            jnp.zeros((1024, 1, 128), jnp.float8_e4m3fn),
            jnp.zeros((4, 128, 1, 4, 128), jnp.float8_e4m3fn),
            jnp.zeros((max_seqs,), jnp.int32),
            jnp.zeros((max_seqs * pages_per_seq,), jnp.int32),
            jnp.zeros((max_seqs + 1,), jnp.int32),
            jnp.zeros((3,), jnp.int32),
            attention_sink=None,
            sm_scale=128**-0.5,
            attention_chunk_size=None,
            rpa_func=fake_local,
            shard=False,
            kv_block_cap=1024,
        )

    assert recorded_local["d_block_sizes"] == (1, 1024, 1, 1024)

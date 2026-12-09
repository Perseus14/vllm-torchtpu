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
"""CPU parity, NaN-safety, and gating tests for fused Ergo combine reduction."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import torch

import vllm_torchtpu.compilation.tpu_compiler as tpu_compiler
import vllm_torchtpu.envs as envs
from vllm_torchtpu.models.ergo.ops import ep_all_to_all as a2a_ops


def test_fuse_combine_reduce_env_default_off_and_hashed(monkeypatch):
    """``VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE`` is default-off and compile-hashed."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE", raising=False)
    assert envs.VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE is False
    assert (
        "VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE"
        not in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    )

    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE"]
        is False
    )
    monkeypatch.setenv("VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE", "1")
    assert envs.VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE is True
    assert (
        tpu_compiler._tpu_compile_env_factors()["VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE"]
        is True
    )


def test_prebuild_ergo_ep_all_to_all_keys_fuse_combine_flag(monkeypatch):
    """``prebuild_ergo_ep_all_to_all`` reads env default and caches by fuse flag."""
    fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})
    built_ops: list[tuple[str, object]] = []

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        del mesh, input_partition_specs, output_partition_specs
        built_ops.append((name, fn))

        class _FakeOp:
            def register_fake(self, _fake_fn):
                return None

        return _FakeOp()

    monkeypatch.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
    monkeypatch.setattr(a2a_ops, "ep_mesh_index", lambda: 0)
    monkeypatch.setattr(a2a_ops, "ep_rank_order", lambda: (0, 1, 2, 3))
    monkeypatch.setattr(a2a_ops, "jax_op", fake_jax_op)
    monkeypatch.setattr(a2a_ops, "_OPS", {})
    monkeypatch.setattr(a2a_ops, "_RANK_BUFFERS", {})

    kw = dict(
        num_experts=16,
        topk=4,
        activation="relu2_no_mul",
        rhs_quant_dtype=None,
        topk_weights_float32=True,
        expert_output_norm_eps=1e-6,
        has_scales=False,
        device=torch.device("cpu"),
    )

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE", False)
    built_off = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    built_off_again = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    assert built_off is not None and built_off_again is not None
    op_off, _ = built_off
    op_off_again, _ = built_off_again
    assert op_off is op_off_again
    assert len(built_ops) == 1

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_FUSE_COMBINE_REDUCE", True)
    built_on = a2a_ops.prebuild_ergo_ep_all_to_all(**kw)
    assert built_on is not None
    op_on, _ = built_on
    assert op_on is not op_off
    assert len(built_ops) == 2


@pytest.mark.parametrize("split_3d", [True, False], ids=["3d", "2d"])
@pytest.mark.parametrize(
    ("t_shard", "topk", "hidden_size"),
    [
        (1, 8, 512),
        (3, 2, 256),
        (8, 8, 512),
        (128, 8, 512),
        (160, 8, 256),
        (8, 4, 32),
    ],
    ids=[
        "t1_k8_h512",
        "t3_k2_h256_unaligned_r",
        "t8_k8_h512",
        "t128_k8_h512",
        "t160_k8_h256_multichunk",
        "t8_k4_h32_fallback",
    ],
)
@pytest.mark.parametrize("topk_weights_float32", [True, False], ids=["f32", "bf16"])
def test_reduce_combine_outputs_fused_matches_stock_and_suppresses_nans(
    split_3d: bool,
    t_shard: int,
    topk: int,
    hidden_size: int,
    topk_weights_float32: bool,
):
    """Fused combine reduction matches stock across 2D/3D, chunking, and NaNs."""
    rng = np.random.default_rng(1000 + t_shard + topk + hidden_size + int(split_3d))
    n_routes = t_shard * topk
    perm = rng.permutation(n_routes).astype(np.int32)
    valid = rng.random((t_shard, topk)) > 0.25

    shape = (n_routes, 2, hidden_size // 2) if split_3d else (n_routes, hidden_size)
    raw = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    for idx in range(n_routes):
        tok, k = divmod(idx, topk)
        if not valid[tok, k]:
            raw[perm[idx]] = np.nan

    logits = rng.normal(size=(t_shard, topk)).astype(np.float32)
    exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights_np = exp_logits / exp_logits.sum(axis=1, keepdims=True)

    combine_out = jnp.asarray(raw, dtype=jnp.bfloat16)
    inv_perm = jnp.asarray(perm, dtype=jnp.int32)
    valid_2d = jnp.asarray(valid, dtype=jnp.bool_)
    w_dtype = jnp.float32 if topk_weights_float32 else jnp.bfloat16
    topk_weights = jnp.asarray(weights_np, dtype=w_dtype)

    ref = a2a_ops._reduce_combine_outputs(
        combine_out,
        inv_perm,
        valid_2d,
        topk_weights,
        t_shard=t_shard,
        topk=topk,
        hidden_size=hidden_size,
        topk_weights_float32=topk_weights_float32,
        out_dtype=jnp.dtype(jnp.bfloat16),
        fuse_combine_reduce=False,
    )
    fused = a2a_ops._reduce_combine_outputs(
        combine_out,
        inv_perm,
        valid_2d,
        topk_weights,
        t_shard=t_shard,
        topk=topk,
        hidden_size=hidden_size,
        topk_weights_float32=topk_weights_float32,
        out_dtype=jnp.dtype(jnp.bfloat16),
        fuse_combine_reduce=True,
    )

    assert fused.shape == (t_shard, hidden_size)
    assert fused.dtype == jnp.bfloat16
    fused_f32 = np.asarray(fused, dtype=np.float32)
    ref_f32 = np.asarray(ref, dtype=np.float32)
    assert not np.isnan(fused_f32).any()
    if topk_weights_float32:
        np.testing.assert_allclose(fused_f32, ref_f32, rtol=1e-3, atol=2e-3)
    else:
        np.testing.assert_allclose(fused_f32, ref_f32, rtol=2e-2, atol=2**-5)


def test_reduce_combine_outputs_fused_all_invalid_returns_zeros():
    """All-invalid routes with all-NaN combine buffer return exact zeros."""
    t_shard, topk, hidden_size = 8, 8, 256
    n_routes = t_shard * topk
    combine_out = jnp.full((n_routes, 2, hidden_size // 2), jnp.nan, dtype=jnp.bfloat16)
    inv_perm = jnp.arange(n_routes, dtype=jnp.int32)
    valid_2d = jnp.zeros((t_shard, topk), dtype=jnp.bool_)
    topk_weights = jnp.ones((t_shard, topk), dtype=jnp.float32)

    fused = a2a_ops._reduce_combine_outputs(
        combine_out,
        inv_perm,
        valid_2d,
        topk_weights,
        t_shard=t_shard,
        topk=topk,
        hidden_size=hidden_size,
        topk_weights_float32=True,
        out_dtype=jnp.dtype(jnp.bfloat16),
        fuse_combine_reduce=True,
    )
    np.testing.assert_array_equal(
        np.asarray(fused, dtype=np.float32),
        np.zeros((t_shard, hidden_size), dtype=np.float32),
    )


def test_reduce_combine_outputs_fused_f32_dtype_fallback():
    """Float32 inputs route cleanly to the MXU fallback without error."""
    t_shard, topk, hidden_size = 4, 4, 64
    n_routes = t_shard * topk
    rng = np.random.default_rng(99)
    combine_out = jnp.asarray(rng.normal(size=(n_routes, hidden_size)), jnp.float32)
    inv_perm = jnp.asarray(rng.permutation(n_routes), jnp.int32)
    valid_2d = jnp.ones((t_shard, topk), dtype=jnp.bool_)
    topk_weights = jnp.asarray(rng.uniform(size=(t_shard, topk)), jnp.float32)

    ref = a2a_ops._reduce_combine_outputs(
        combine_out,
        inv_perm,
        valid_2d,
        topk_weights,
        t_shard=t_shard,
        topk=topk,
        hidden_size=hidden_size,
        topk_weights_float32=True,
        out_dtype=jnp.dtype(jnp.float32),
        fuse_combine_reduce=False,
    )
    fused = a2a_ops._reduce_combine_outputs(
        combine_out,
        inv_perm,
        valid_2d,
        topk_weights,
        t_shard=t_shard,
        topk=topk,
        hidden_size=hidden_size,
        topk_weights_float32=True,
        out_dtype=jnp.dtype(jnp.float32),
        fuse_combine_reduce=True,
    )
    np.testing.assert_allclose(
        np.asarray(fused, dtype=np.float32),
        np.asarray(ref, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )

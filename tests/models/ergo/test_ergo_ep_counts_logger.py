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
"""CPU tests for ``VLLM_TPU_ERGO_EP_LOG_COUNTS`` off-by-default and dump format."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn

import vllm_torchtpu.envs as envs
from tests.models.ergo.test_ergo import _tiny_config
from tests.models.ergo.test_ergo_ep_all_to_all import _make_rank_moe, _moe_checkpoint
from vllm_torchtpu.models.ergo import moe as moe_module
from vllm_torchtpu.models.ergo.ops import ep_all_to_all as a2a_ops
from vllm_torchtpu.models.ergo.ops import ep_counts_logger as counts_mod


def test_ep_log_counts_off_by_default(monkeypatch, tmp_path):
    """Default ``VLLM_TPU_ERGO_EP_LOG_COUNTS`` is False and skips log op/capture."""
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_LOG_COUNTS", raising=False)
    monkeypatch.delenv("VLLM_TPU_ERGO_EP_LOG_COUNTS_DIR", raising=False)
    assert envs.environment_variables["VLLM_TPU_ERGO_EP_LOG_COUNTS"]() is False
    assert envs.VLLM_TPU_ERGO_EP_LOG_COUNTS is False

    monkeypatch.setenv("RESULTS", str(tmp_path))
    assert envs.environment_variables["VLLM_TPU_ERGO_EP_LOG_COUNTS_DIR"]() == str(
        tmp_path
    )

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", True)
    config = _tiny_config(shared_intermediate_size=24, num_experts=8)
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=11, quantization=None)
    moe, _, _ = _make_rank_moe(
        monkeypatch,
        config,
        tensors,
        tp=2,
        dp=2,
        tp_rank=0,
        dp_rank=0,
        quantization=None,
    )
    assert moe.use_ep_all_to_all is True
    assert moe.experts._ep_a2a_log_op is None
    assert counts_mod.install_ep_counts_capturer(moe) is None

    # Even on TPU weight post-processing, disabled flag must not prebuild log_op.
    log_calls: list[bool] = []
    with (
        patch.object(
            moe_module,
            "prebuild_ergo_ep_all_to_all",
            return_value=(object(), torch.zeros((1, 1), dtype=torch.int32)),
        ),
        patch.object(
            moe_module,
            "prebuild_ergo_ep_all_to_all_with_counts",
            side_effect=lambda **_kw: log_calls.append(True),
        ),
    ):
        moe.experts.is_mxfp4 = False
        moe.experts.process_weights_after_loading()
    assert not log_calls
    assert moe.experts._ep_a2a_log_op is None
    assert list(tmp_path.iterdir()) == []


def test_prebuild_ergo_ep_all_to_all_with_counts_contract(monkeypatch):
    """``prebuild_ergo_ep_all_to_all_with_counts`` builds a 2-output jax_op."""
    fake_mesh = SimpleNamespace(shape={a2a_ops.EP_AXIS_NAME: 4})
    captured: dict[str, object] = {}

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        captured["name"] = name
        captured["fn"] = fn
        captured["mesh"] = mesh
        captured["in_specs"] = input_partition_specs
        captured["out_specs"] = output_partition_specs

        class _FakeOp:
            def register_fake(self, fake_fn):
                captured["fake_fn"] = fake_fn

        return _FakeOp()

    monkeypatch.setattr(a2a_ops, "build_ep_mesh", lambda: fake_mesh)
    monkeypatch.setattr(a2a_ops, "ep_mesh_index", lambda: 1)
    monkeypatch.setattr(a2a_ops, "ep_rank_order", lambda: (0, 2, 1, 3))
    monkeypatch.setattr(a2a_ops, "jax_op", fake_jax_op)
    monkeypatch.setattr(a2a_ops, "_OPS", {})
    monkeypatch.setattr(a2a_ops, "_RANK_BUFFERS", {})

    built = a2a_ops.prebuild_ergo_ep_all_to_all_with_counts(
        num_experts=16,
        topk=4,
        activation="relu2_no_mul",
        rhs_quant_dtype=None,
        topk_weights_float32=False,
        expert_output_norm_eps=1e-6,
        has_scales=False,
        device=torch.device("cpu"),
    )
    assert built is not None
    _, rank_buf = built
    assert rank_buf.tolist() == [[1]]
    assert str(captured["name"]).startswith(f"{a2a_ops.ERGO_EP_A2A_OP_NAME}_log")
    out_specs = captured["out_specs"]
    assert isinstance(out_specs, tuple) and len(out_specs) == 2

    fake_fn = captured["fake_fn"]
    assert callable(fake_fn)
    fake_out, fake_counts = fake_fn(torch.empty((128, 32), dtype=torch.bfloat16))
    assert fake_out.shape == (128, 32) and fake_out.dtype == torch.bfloat16
    assert fake_counts.shape == (1, 4, 16) and fake_counts.dtype == torch.int32


@torch.inference_mode()
def test_ergo_ep_log_counts_dump_format_filters_and_cap(monkeypatch, tmp_path):
    """Dumps at 1024 tokens, preserves outputs, maps slots, and caps steps."""
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", True)
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_LOG_COUNTS_DIR", str(tmp_path))

    ep_size = 4
    num_experts = 16
    e_local = num_experts // ep_size
    rank_order = (0, 2, 1, 3)  # Non-identity slot mapping matching tpu7x style.
    slot_map = a2a_ops.build_expert_to_slot_map(ep_size, num_experts, rank_order)
    capturer = counts_mod.EpCountsCapturer(
        layer_ids=(1, 2),
        ep_size=ep_size,
        num_experts=num_experts,
        ep_rank_order_tuple=rank_order,
        expert_to_slot=slot_map,
        dp_rank=0,
        ep_rank=0,
        tp_rank=0,
        max_steps=2,
        target_tokens=1024,
    )

    class _FakeCompiledModel(nn.Module):
        def __init__(self, cap: counts_mod.EpCountsCapturer) -> None:
            super().__init__()
            self.cap = cap

        def forward(self, x: torch.Tensor, raw_counts: torch.Tensor) -> torch.Tensor:
            for lid, offset in ((1, 0), (2, 1)):
                if self.cap.is_enabled():
                    self.cap.capture(lid, raw_counts + offset)
            return x * 2.0

    model = _FakeCompiledModel(capturer)
    compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=True)

    # Known slot counts: mesh core 0 sends 3 rows to global expert 4 (mapped to
    # slot_map[4] = 8, owned by mesh core 2) and 1 row to global expert 12
    # (slot_map[12] = 12, mesh core 3).
    base_counts = torch.zeros((ep_size, num_experts), dtype=torch.int32)
    base_counts[0, slot_map[4]] = 3
    base_counts[0, slot_map[12]] = 1
    base_counts[1, slot_map[0]] = 5

    # 1) Off: outputs match and nothing is captured or dumped even at 1024 tokens.
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_LOG_COUNTS", False)
    x_1024 = torch.randn((1024, 8), dtype=torch.bfloat16)
    torch._dynamo.mark_dynamic(x_1024, 0)
    expected_out = x_1024 * 2.0
    out_off = compiled(x_1024, base_counts)
    assert torch.equal(out_off, expected_out)
    assert capturer.maybe_dump_step(1024) is None
    assert list(tmp_path.iterdir()) == []

    # 2) On with dynamic dim 0 (mirrors profile_run): non-1024 bucket does not dump
    # and does not trigger ConstraintViolationError.
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_LOG_COUNTS", True)
    x_dyn_1024 = torch.randn((1024, 8), dtype=torch.bfloat16)
    torch._dynamo.mark_dynamic(x_dyn_1024, 0)
    compiled_on = torch.compile(model, backend="eager", fullgraph=True, dynamic=True)
    assert torch.equal(compiled_on(x_dyn_1024, base_counts), x_dyn_1024 * 2.0)
    capturer.reset_forward()

    x_64 = torch.randn((64, 8), dtype=torch.bfloat16)
    assert torch.equal(compiled_on(x_64, base_counts), x_64 * 2.0)
    assert capturer.maybe_dump_step(64) is None
    assert capturer.counts_buffer is None
    assert list(tmp_path.iterdir()) == []

    # 3) On, synthetic warmup steps ("__*") at 1024 tokens must not dump or eat cap.
    for warmup_ids in (
        ["__mtp_prefill_warmup__"],
        ["__spec_warmup_6__"],
        ["__spec_warmup_b64_0__", "__spec_warmup_b64_1__"],
    ):
        assert torch.equal(compiled_on(x_1024, base_counts), expected_out)
        assert (
            capturer.maybe_dump_step(
                1024,
                num_valid_tokens=1024,
                num_reqs=len(warmup_ids),
                req_ids=warmup_ids,
            )
            is None
        )
        assert capturer.counts_buffer is None
    assert list(tmp_path.iterdir()) == []

    # 4) On, 1024 tokens across 3 real steps (max_steps=2): dumps first 2 only.
    for step_idx in range(3):
        out_on = compiled_on(x_1024, base_counts + step_idx)
        assert torch.equal(out_on, expected_out)
        written = capturer.maybe_dump_step(
            1024,
            num_valid_tokens=900 + step_idx,
            num_reqs=1,
            req_ids=[f"req_{step_idx}"],
        )
        if step_idx < 2:
            assert written is not None
        else:
            assert written is None

    jsonl_path = tmp_path / "ep_counts_dp0_ep00.jsonl"
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2

    rec0 = json.loads(lines[0])
    assert rec0["step"] == 0
    assert rec0["layer_ids"] == [1, 2]
    assert rec0["ep_rank_order"] == list(rank_order)
    assert rec0["expert_to_slot"] == list(slot_map)
    assert rec0["num_tokens"] == 1024
    assert rec0["num_valid_tokens"] == 900
    assert rec0["num_reqs"] == 1
    assert rec0["req_ids"] == ["req_0"]

    # Layer 1 (offset 0): base_counts sums per mesh core:
    # send = [4, 5, 0, 0]; recv = [5 (from exp 0), 0, 3 (from exp 4), 1 (from exp 12)]
    assert rec0["send_rows_per_core"][0] == [4, 5, 0, 0]
    assert rec0["recv_rows_per_core"][0] == [5, 0, 3, 1]
    assert rec0["expert_counts"][0][0] == 5
    assert rec0["expert_counts"][0][4] == 3
    assert rec0["expert_counts"][0][12] == 1

    # Verify NPZ contents and slot-to-expert permutation.
    npz_path = tmp_path / rec0["npz_file"]
    with np.load(npz_path) as data:
        assert data["all_counts"].shape == (2, ep_size, num_experts)
        assert data["all_counts_by_expert"].shape == (2, ep_size, num_experts)
        assert data["core_matrix"].shape == (2, ep_size, ep_size)
        assert int(data["all_counts"][0, 0, slot_map[4]]) == 3
        assert int(data["all_counts_by_expert"][0, 0, 4]) == 3
        assert int(data["core_matrix"][0, 0, 2]) == 3
        assert int(data["core_matrix"][0, 0, 3]) == 1
        assert np.array_equal(
            data["core_matrix"].sum(axis=(1, 2)),
            data["expert_counts"].sum(axis=1),
        )
        assert e_local == 4


@torch.inference_mode()
def test_ergo_moe_cpu_end_to_end_ep_log_counts(monkeypatch, tmp_path):
    """End-to-end ``ErgoMoE`` CPU A2A forward logs exact counts only at 1024 tokens."""
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", True)
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_LOG_COUNTS_DIR", str(tmp_path))

    config = _tiny_config(
        hidden_size=16,
        moe_intermediate_size=16,
        shared_intermediate_size=16,
        num_experts=8,
        num_experts_per_tok=2,
    )
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=41, quantization=None)
    moe, tp_group, _ = _make_rank_moe(
        monkeypatch,
        config,
        tensors,
        tp=2,
        dp=1,
        tp_rank=0,
        dp_rank=0,
        quantization=None,
    )
    tp_group.all_gather = lambda t, dim=0: torch.cat([t, t], dim=dim)
    tp_group.all_reduce = lambda t: t
    tp_group.cpu_group = "fake_cpu_group"
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.ep_mesh.get_ep_group", lambda: tp_group
    )
    monkeypatch.setattr(moe_module.dist, "is_initialized", lambda: True)

    def _fake_all_to_all_single(out, inp, *_args, **_kwargs):
        if inp.numel() == 0 or out.numel() == 0:
            return
        if out.shape == inp.shape:
            out.copy_(inp)
        else:
            rows = min(out.shape[0], inp.shape[0])
            out[:rows].copy_(inp[:rows])

    def _fake_all_gather(tensor_list, tensor, **_kwargs):
        for dst in tensor_list:
            dst.copy_(tensor)

    monkeypatch.setattr(moe_module.dist, "all_to_all_single", _fake_all_to_all_single)
    monkeypatch.setattr(moe_module.dist, "all_gather", _fake_all_gather)

    x_1024 = torch.randn((1024, 16), dtype=torch.bfloat16)
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_LOG_COUNTS", False)
    out_off = moe(x_1024)

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_LOG_COUNTS", True)
    capturer = counts_mod.install_ep_counts_capturer(moe, use_cpu_identity_slots=True)
    assert capturer is not None
    out_on = moe(x_1024)
    assert torch.equal(out_on, out_off)
    written = capturer.maybe_dump_step(1024, num_valid_tokens=1024, num_reqs=1)
    assert written is not None and written.exists()
    row = json.loads(written.read_text(encoding="utf-8").splitlines()[0])
    # Replicated fake_all_gather over 2 cores: each core routes 512*2=1024 rows.
    assert row["send_rows_per_core"][0] == [1024, 1024]
    assert sum(row["expert_counts"][0]) == 2048

    # Non-1024 step captures nothing to disk and clears buffered counts.
    x_64 = torch.randn((64, 16), dtype=torch.bfloat16)
    _ = moe(x_64)
    assert capturer.maybe_dump_step(64) is None
    assert capturer.counts_buffer is None
    assert len(written.read_text(encoding="utf-8").splitlines()) == 1


@torch.inference_mode()
def test_ergo_moe_call_ep_a2a_log_op_dynamic_compile(monkeypatch):
    """``ErgoMoE._call_ep_a2a_log_op`` compiles under dynamic=True + mark_dynamic."""
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_ALL_TO_ALL", True)
    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_EP_LOG_COUNTS", True)
    config = _tiny_config(
        hidden_size=16,
        moe_intermediate_size=16,
        shared_intermediate_size=16,
        num_experts=8,
        num_experts_per_tok=2,
    )
    tensors = _moe_checkpoint(config, torch.bfloat16, seed=42, quantization=None)
    moe, _, _ = _make_rank_moe(
        monkeypatch,
        config,
        tensors,
        tp=2,
        dp=1,
        tp_rank=0,
        dp_rank=0,
        quantization=None,
    )
    capturer = counts_mod.install_ep_counts_capturer(moe, use_cpu_identity_slots=True)
    assert capturer is not None
    moe.experts._ep_a2a_rank = torch.tensor([[0]], dtype=torch.int32)
    moe.experts._ep_a2a_log_op = lambda x_s, *_a: (
        x_s * 1.0,
        torch.ones((1, 2, 8), dtype=torch.int32),
    )
    compiled_log_call = torch.compile(
        moe._call_ep_a2a_log_op, backend="eager", fullgraph=True, dynamic=True
    )
    x_dyn = torch.randn((512, 16), dtype=torch.bfloat16)
    w_dyn = torch.ones((512, 2), dtype=torch.float32)
    ids_dyn = torch.zeros((512, 2), dtype=torch.int32)
    torch._dynamo.mark_dynamic(x_dyn, 0)
    torch._dynamo.mark_dynamic(w_dyn, 0)
    torch._dynamo.mark_dynamic(ids_dyn, 0)
    out_dyn = compiled_log_call(x_dyn, w_dyn, ids_dyn)
    assert torch.equal(out_dyn, x_dyn)
    assert capturer.counts_buffer is not None
    capturer.reset_forward()

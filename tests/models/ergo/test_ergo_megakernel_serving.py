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
"""CPU serving-integration and KV-sharing parity tests for Ergo megakernel."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import socket
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from vllm.config import (
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.compilation import CompilationMode
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_torchtpu.kernels.ergo_megakernel import ErgoMegakernelConfig
from vllm_torchtpu.megakernel.adapter import agreement as agreement_mod
from vllm_torchtpu.megakernel.adapter import driver as driver_mod
from vllm_torchtpu.megakernel.adapter import guards as guards_mod
from vllm_torchtpu.megakernel.adapter import stepping, testing
from vllm_torchtpu.megakernel.adapter.hooks import StepContext
from vllm_torchtpu.megakernel.adapter.plugin import RunnerView
from vllm_torchtpu.models.ergo import config as ergo_cfg_mod
from vllm_torchtpu.models.ergo import megakernel as ergo_mk_mod
from vllm_torchtpu.models.ergo import model as ergo_model_mod
from vllm_torchtpu.models.ergo.megakernel import dp4 as ergo_dp4_mod

_PAGE_SIZE = 8
_NUM_BLOCKS = 24


def _tiny_serving_cfg() -> ErgoMegakernelConfig:
    return ErgoMegakernelConfig(
        vocab_size=256,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        local_attention_window=8,
        global_attention_every_n_layers=2,
        global_attention_scale=1.25,
        num_dense_blocks=1,
        first_dense_intermediate_size=256,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_intermediate_size=256,
        quantization="mxfp4",
        aux_layers=(0, 2, 4),
    )


def _to_hf_config(cfg: ErgoMegakernelConfig) -> ergo_cfg_mod.ErgoConfig:
    hf = ergo_cfg_mod.ErgoConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        max_position_embeddings=256,
        rope_theta=cfg.rope_theta,
        rms_norm_eps=cfg.rms_norm_eps,
        local_attention_window=cfg.local_attention_window,
        global_attention_every_n_layers=cfg.global_attention_every_n_layers,
        global_attention_scale=cfg.global_attention_scale,
        num_dense_blocks=cfg.num_dense_blocks,
        first_dense_intermediate_size=cfg.first_dense_intermediate_size,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        moe_intermediate_size=cfg.moe_intermediate_size,
        shared_intermediate_size=cfg.shared_intermediate_size,
        moe_routed_scaling_factor=cfg.moe_routed_scaling_factor,
    )
    hf.architectures = ["ErgoForCausalLM"]
    return hf


def _build_ckpt(cfg: ErgoMegakernelConfig, seed: int = 17) -> dict[str, torch.Tensor]:
    rng = torch.Generator().manual_seed(seed)
    h, hd = cfg.hidden_size, cfg.head_dim
    heads, kvh = cfg.num_attention_heads, cfg.num_key_value_heads

    def mat(*s: int, fan_in: int) -> torch.Tensor:
        return (torch.randn(s, generator=rng) / math.sqrt(fan_in)).to(torch.bfloat16)

    def gain(*s: int) -> torch.Tensor:
        return 1.0 + 0.1 * torch.randn(s, generator=rng)

    ckpt: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": torch.randn(cfg.vocab_size, h, generator=rng),
        "norm.weight": gain(h),
        "output.weight": mat(cfg.vocab_size, h, fan_in=h),
    }
    for li in range(cfg.num_hidden_layers):
        p = f"layers.{li}"
        qkv_rows = (heads + 2 * kvh) * hd
        ckpt |= {
            f"{p}.attention_norm.weight": gain(h),
            f"{p}.attention.wqkv.weight": mat(qkv_rows, h, fan_in=h),
            f"{p}.attention.q_norm.weight": gain(hd),
            f"{p}.attention.k_norm.weight": gain(hd),
            f"{p}.attention.wo.weight": mat(h, heads * hd, fan_in=heads * hd),
            f"{p}.post_attention_norm.weight": gain(h),
            f"{p}.post_attention_residual.scale": 0.2 * torch.randn(h, generator=rng),
            f"{p}.ffn_norm.weight": gain(h),
            f"{p}.post_ffn_norm.weight": gain(h),
            f"{p}.post_ffn_residual.scale": 0.2 * torch.randn(h, generator=rng),
        }
        ff = f"{p}.feed_forward"
        if not cfg.is_moe_layer(li):
            ckpt[f"{ff}.up.weight"] = mat(
                cfg.first_dense_intermediate_size, h, fan_in=h
            )
            ckpt[f"{ff}.down.weight"] = mat(
                h,
                cfg.first_dense_intermediate_size,
                fan_in=cfg.first_dense_intermediate_size,
            )
        else:
            ckpt |= {
                f"{ff}.gate_kernel": mat(h, cfg.num_experts, fan_in=h),
                f"{ff}.router_bias": 0.2 * torch.randn(cfg.num_experts, generator=rng),
                f"{ff}.expert_output_norm.scale": gain(cfg.num_experts, h),
                f"{ff}.shared_up_proj": mat(h, cfg.shared_intermediate_size, fan_in=h),
                f"{ff}.shared_down_proj": mat(
                    cfg.shared_intermediate_size,
                    h,
                    fan_in=cfg.shared_intermediate_size,
                ),
                f"{ff}.shared_expert_output_norm.scale": gain(h),
                f"{ff}.up_proj": torch.randint(
                    0,
                    256,
                    (cfg.num_experts, cfg.moe_intermediate_size, h // 2),
                    generator=rng,
                    dtype=torch.uint8,
                ),
                f"{ff}.up_proj_scale": torch.randint(
                    121,
                    125,
                    (cfg.num_experts, cfg.moe_intermediate_size, h // 32),
                    generator=rng,
                    dtype=torch.uint8,
                ),
                f"{ff}.down_proj": torch.randint(
                    0,
                    256,
                    (cfg.num_experts, h, cfg.moe_intermediate_size // 2),
                    generator=rng,
                    dtype=torch.uint8,
                ),
                f"{ff}.down_proj_scale": torch.randint(
                    121,
                    125,
                    (cfg.num_experts, h, cfg.moe_intermediate_size // 32),
                    generator=rng,
                    dtype=torch.uint8,
                ),
            }
    return ckpt


class _ActiveFwd:
    attn_metadata: dict[str, Any] = {}


_ACTIVE_FWD = _ActiveFwd()


class _PagedFp8KvEagerAttention(nn.Module):
    """CPU paged attention sharing `(num_blocks, page_size, 1, 4, head_dim)`
    FP8 KV caches with the Ergo megakernel via `_ACTIVE_FWD.attn_metadata`."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        *,
        prefix: str = "",
        per_layer_sliding_window: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        del kwargs
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.layer_name = prefix
        self.prefix = prefix
        self.window = per_layer_sliding_window
        self.kv_cache: list[torch.Tensor] = []

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        md = _ACTIVE_FWD.attn_metadata[self.layer_name]
        kv = self.kv_cache[0]  # (num_blocks, page_size, 1, 4, head_dim) FP8
        page_size = kv.shape[1]
        num_seqs = int(md.num_seqs)
        qsl = md.query_start_loc
        pos_all = md.input_positions
        bt = md.block_tables.reshape(int(md.seq_lens.shape[0]), -1)
        groups = self.num_heads // self.num_kv_heads
        out_chunks: list[torch.Tensor] = []

        for r in range(num_seqs):
            s0, s1 = int(qsl[r]), int(qsl[r + 1])
            q_len = s1 - s0
            for t in range(q_len):
                p = int(pos_all[s0 + t])
                blk = int(bt[r, p // page_size])
                off = p % page_size
                kv[blk, off, 0, 0, :] = (
                    k[s0 + t].reshape(self.head_size).to(torch.float8_e4m3fn)
                )
                kv[blk, off, 0, 1, :] = (
                    v[s0 + t].reshape(self.head_size).to(torch.float8_e4m3fn)
                )

            p_end = int(pos_all[s1 - 1])
            p_start = (
                max(0, int(pos_all[s0]) - (self.window - 1))
                if self.window is not None
                else 0
            )
            ks: list[torch.Tensor] = []
            vs: list[torch.Tensor] = []
            for kp in range(p_start, p_end + 1):
                blk = int(bt[r, kp // page_size])
                off = kp % page_size
                ks.append(kv[blk, off, 0, 0, :].to(q.dtype))
                vs.append(kv[blk, off, 0, 1, :].to(q.dtype))
            k_seq = torch.stack(ks, dim=0)  # (seq, hd)
            v_seq = torch.stack(vs, dim=0)
            k_exp = k_seq[None, :, :].expand(self.num_heads, -1, -1)
            v_exp = v_seq[None, :, :].expand(self.num_heads, -1, -1)
            q_r = (
                q[s0:s1].reshape(q_len, self.num_heads, self.head_size).transpose(0, 1)
            )
            sc = torch.matmul(q_r.float(), k_exp.float().transpose(1, 2)) * self.scale
            q_pos = pos_all[s0:s1, None]
            k_pos = torch.arange(p_start, p_end + 1)[None, :]
            allowed = k_pos <= q_pos
            if self.window is not None:
                allowed = allowed & (k_pos > q_pos - self.window)
            sc = sc.masked_fill(~allowed[None, :, :], float("-inf"))
            probs = torch.softmax(sc, dim=-1, dtype=torch.float32).to(q.dtype)
            attn_r = torch.matmul(probs, v_exp).transpose(0, 1).reshape(q_len, -1)
            out_chunks.append(attn_r)
        del groups
        tail_rows = int(q.shape[0]) - int(qsl[num_seqs])
        if tail_rows > 0:
            out_chunks.append(
                torch.zeros((tail_rows, self.num_heads * self.head_size), dtype=q.dtype)
            )
        return torch.cat(out_chunks, dim=0)


def _make_step_md(
    cfg: ErgoMegakernelConfig,
    layer_names: list[str],
    q_lens: list[int],
    positions_list: list[int],
    bt_swa: torch.Tensor,
    bt_gl: torch.Tensor,
    per_layer_bt: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    qsl = torch.tensor([0], dtype=torch.int32)
    cur = 0
    lens = []
    for q in q_lens:
        cur += q
        lens.append(cur)
    qsl = torch.tensor([0, *lens], dtype=torch.int32)
    pos_t = torch.tensor(positions_list, dtype=torch.int32)
    num_seqs = len(q_lens)
    seq_lens = torch.full((num_seqs,), 1, dtype=torch.int32)
    swa_md = SimpleNamespace(
        input_positions=pos_t,
        block_tables=bt_swa[:num_seqs].reshape(-1).contiguous(),
        seq_lens=seq_lens,
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        num_seqs=num_seqs,
    )
    gl_md = SimpleNamespace(
        input_positions=pos_t,
        block_tables=bt_gl[:num_seqs].reshape(-1).contiguous(),
        seq_lens=seq_lens,
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        num_seqs=num_seqs,
    )
    out: dict[str, Any] = {}
    for li, name in enumerate(layer_names):
        if per_layer_bt is not None and name in per_layer_bt:
            out[name] = SimpleNamespace(
                input_positions=pos_t,
                block_tables=per_layer_bt[name][:num_seqs].reshape(-1).contiguous(),
                seq_lens=seq_lens,
                query_start_loc=qsl,
                query_start_loc_cpu=qsl,
                num_seqs=num_seqs,
            )
        else:
            out[name] = swa_md if cfg.is_local_layer(li) else gl_md
    return out


def _setup_ergo_model(
    cfg: ErgoMegakernelConfig, ckpt: dict[str, torch.Tensor]
) -> tuple[
    ExitStack, ergo_model_mod.ErgoForCausalLM, Any, list[torch.Tensor], list[str]
]:
    stack = ExitStack()
    orig_attn = ergo_model_mod.Attention
    orig_dev_name = current_platform.device_name
    orig_dev_type = current_platform.device_type
    try:
        torch.device("tpu")
    except RuntimeError:
        current_platform.device_name = "cpu"
        current_platform.device_type = "cpu"

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        os.environ["MASTER_PORT"] = str(sock.getsockname()[1])
    destroy_model_parallel()
    destroy_distributed_environment()
    ergo_model_mod.Attention = _PagedFp8KvEagerAttention  # type: ignore[misc]

    def _cleanup() -> None:
        ergo_model_mod.Attention = orig_attn
        destroy_model_parallel()
        destroy_distributed_environment()
        current_platform.device_name = orig_dev_name
        current_platform.device_type = orig_dev_type

    stack.callback(_cleanup)

    hf_cfg = _to_hf_config(cfg)
    vllm_cfg = VllmConfig(device_config=DeviceConfig("cpu"))
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf_cfg,
            model=None,
            dtype=torch.bfloat16,
            max_model_len=256,
            quantization=cfg.quantization,
            enable_sleep_mode=False,
            multimodal_config=None,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            tensor_parallel_size=1,
            enable_eplb=False,
            enable_expert_parallel=False,
            data_parallel_size=1,
            expert_placement_strategy="linear",
        ),
        load_config=SimpleNamespace(load_format="dummy"),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.NONE, static_forward_context={}
        ),
        cache_config=SimpleNamespace(
            block_size=_PAGE_SIZE,
            cache_dtype="fp8",
            mamba_ssm_cache_dtype="auto",
            mamba_cache_mode="none",
            enable_prefix_caching=True,
        ),
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
        quant_config=None,
        aux_output_config=SimpleNamespace(enabled=False),
        additional_config={"megakernel": {"plugin": "ergo"}},
    )
    init_distributed_environment(
        world_size=1,
        rank=0,
        distributed_init_method="env://",
        local_rank=0,
        backend="gloo",
    )
    with (
        set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))),
        set_default_torch_dtype(torch.bfloat16),
        torch.no_grad(),
    ):
        initialize_model_parallel(tensor_model_parallel_size=1)
        lm = ergo_model_mod.ErgoForCausalLM(vllm_config=vllm_cfg)
        loaded = lm.load_weights(ckpt.items())
        assert loaded == {n for n, _ in lm.named_parameters()}
        for child in lm.modules():
            qm = getattr(child, "quant_method", None)
            if qm is not None:
                qm.process_weights_after_loading(child)
        lm.set_aux_hidden_state_layers(cfg.aux_layers)

    kv_list: list[torch.Tensor] = []
    layer_names: list[str] = []
    for li, layer in enumerate(lm.model.layers):
        attn = layer.attention.attn
        kv = torch.zeros(
            (_NUM_BLOCKS, _PAGE_SIZE, 1, 4, cfg.head_dim), dtype=torch.float8_e4m3fn
        )
        attn.kv_cache = [kv]
        name = attn.layer_name
        vllm_cfg.compilation_config.static_forward_context[name] = attn
        kv_list.append(kv)
        layer_names.append(name)
    return stack, lm, vllm_cfg, kv_list, layer_names


def _make_serving_runner(
    lm: ergo_model_mod.ErgoForCausalLM,
    vllm_cfg: Any,
    cfg: ErgoMegakernelConfig,
) -> Any:
    runner = testing.fake_runner(
        model=lm,
        hf_config=vllm_cfg.model_config.hf_config,
        megakernel={
            "plugin": "ergo",
            "options": {
                "buckets": (1, 4),
                "page_size": _PAGE_SIZE,
                "k_tile": 128,
                "n_tile": 128,
                "from_model": True,
            },
        },
        tp_size=1,
        block_size=_PAGE_SIZE,
        kv_cache_dtype="fp8",
        enable_prefix_caching=True,
        req_block_pairs=((4, 4),),
        token_paddings=(8, 16),
    )
    vllm_cfg.additional_config = runner.vllm_config.additional_config
    runner.vllm_config = vllm_cfg
    runner.model_config = vllm_cfg.model_config
    runner.cache_config = vllm_cfg.cache_config
    runner.parallel_config = vllm_cfg.parallel_config
    runner.input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.zeros((8,), dtype=np.int32),
        num_prompt_tokens=np.zeros((8,), dtype=np.int32),
    )
    runner.query_start_loc_np = np.zeros((9,), dtype=np.int32)
    runner.positions_np = np.zeros((32,), dtype=np.int32)
    runner._attn_metadata_builder_ctx = SimpleNamespace(
        num_reqs=0, start_index=0, position_ids_override=None
    )
    del cfg
    return runner


def _bind_driver(
    runner: Any, monkeypatch: pytest.MonkeyPatch
) -> driver_mod.ProgramDriver:
    monkeypatch.setattr(agreement_mod, "_tp_cpu_group", lambda: None)
    monkeypatch.setattr(stepping, "get_forward_context", lambda: _ACTIVE_FWD)
    monkeypatch.setattr(
        ergo_mk_mod,
        "SPEC",
        dataclasses.replace(
            ergo_mk_mod.SPEC,
            tp_sizes=(1,),
            requires={**ergo_mk_mod.SPEC.requires, "block_size": str(_PAGE_SIZE)},
        ),
    )
    drv = driver_mod.ProgramDriver.maybe_create(runner)
    assert isinstance(drv, driver_mod.ProgramDriver)
    runner._megakernel = drv
    drv.bind_and_warmup(runner)
    return drv


@torch.no_grad()
def test_stock_prefill_kernel_decode_and_reverse_shared_kv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stock prefill -> kernel decode -> stock decode on the exact same FP8 KV
    tensors, checking hidden, aux, logits, and in-place KV buffer donation."""
    cfg = _tiny_serving_cfg()
    ckpt = _build_ckpt(cfg, seed=29)
    stack, lm, vllm_cfg, kv_list, layer_names = _setup_ergo_model(cfg, ckpt)
    with stack:
        runner = _make_serving_runner(lm, vllm_cfg, cfg)
        drv = _bind_driver(runner, monkeypatch)
        kv_ptrs = [kv.data_ptr() for kv in kv_list]

        # SWA uses physical pages [2, 5]; global uses distinct pages [4, 7].
        bt_swa = torch.tensor([[2, 5, 0, 0]], dtype=torch.int32)
        bt_gl = torch.tensor([[4, 7, 0, 0]], dtype=torch.int32)

        # 1. Stock prefill for 5 tokens (poses 0..4).
        prompt = [12, 45, 78, 199, 3]
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg, layer_names, [5], list(range(5)), bt_swa, bt_gl
        )
        runner.input_batch.num_computed_tokens_cpu[0] = 0
        runner.input_batch.num_prompt_tokens[0] = 5
        runner.query_start_loc_np[:2] = [0, 5]
        runner.positions_np[:5] = list(range(5))
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=1, start_index=0, position_ids_override=None
        )
        ids_pre = torch.tensor(prompt, dtype=torch.long)
        pos_pre = torch.arange(5, dtype=torch.int32)
        # Must decline prefill (`q_len=5 > T=4` and `num_computed < num_prompt`).
        hit_pre, _ = drv.try_forward(runner, StepContext(ids_pre, pos_pre))
        assert not hit_pre
        stock_pre_h, stock_pre_aux = lm(ids_pre, pos_pre)
        del stock_pre_h, stock_pre_aux

        # Snapshot post-prefill KV caches to compute exact stock reference decode.
        kv_backup = [kv.clone() for kv in kv_list]

        # 2. Stock reference for tokens 5..9 (crosses `_PAGE_SIZE = 8` boundary).
        next_toks = [210, 88, 5, 17, 63]
        ref_dec_outputs: list[
            tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]
        ] = []
        for idx_step, tok_val in enumerate(next_toks):
            p = 5 + idx_step
            _ACTIVE_FWD.attn_metadata = _make_step_md(
                cfg, layer_names, [1], [p], bt_swa, bt_gl
            )
            t_in = torch.tensor([tok_val], dtype=torch.long)
            p_in = torch.tensor([p], dtype=torch.int32)
            h_ref, aux_ref = lm(t_in, p_in)
            lg_ref = lm.compute_logits(h_ref)
            ref_dec_outputs.append(
                (h_ref.clone(), [a.clone() for a in aux_ref], lg_ref)
            )

        # Restore post-prefill KV caches into the shared buffers in place.
        for kv, bkp in zip(kv_list, kv_backup, strict=True):
            kv.copy_(bkp)

        # 3. Kernel decode steps at pos=5..8 (crossing page 0 -> page 1) on shared KV.
        runner.input_batch.num_computed_tokens_cpu[0] = 5
        for idx_step, tok_val in enumerate(next_toks[:4]):
            p = 5 + idx_step
            _ACTIVE_FWD.attn_metadata = _make_step_md(
                cfg, layer_names, [1], [p], bt_swa, bt_gl
            )
            runner.query_start_loc_np[:2] = [0, 1]
            runner.positions_np[0] = p
            t_in = torch.tensor([tok_val], dtype=torch.int32)
            p_in = torch.tensor([p], dtype=torch.int32)
            hit, out = drv.try_forward(runner, StepContext(t_in, p_in))
            assert hit
            mk_h, mk_aux = out
            assert [kv.data_ptr() for kv in kv_list] == kv_ptrs

            ref_h, ref_aux, ref_lg = ref_dec_outputs[idx_step]
            rel_h = float(
                torch.norm(mk_h.float() - ref_h.float())
                / (torch.norm(ref_h.float()) + 1e-8)
            )
            assert rel_h < 0.03, f"step pos={p} hidden rel={rel_h:.5f}"
            for ai, (ma, ra) in enumerate(zip(mk_aux, ref_aux, strict=True)):
                rel_a = float(
                    torch.norm(ma.float() - ra.float())
                    / (torch.norm(ra.float()) + 1e-8)
                )
                assert rel_a < 0.03, f"step pos={p} aux[{ai}] rel={rel_a:.5f}"
            mk_lg = lm.compute_logits(mk_h)
            assert int(torch.argmax(mk_lg[0])) == int(torch.argmax(ref_lg[0]))

        # Page column 1 was populated by kernel (`5` on SWA, `7` on global).
        assert bool(torch.any(kv_list[0][5] != 0))
        assert bool(torch.any(kv_list[1][7] != 0))

        # 4. Reverse direction: stock decode at pos=9 reads page 1 written by kernel.
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg, layer_names, [1], [9], bt_swa, bt_gl
        )
        t_last = torch.tensor([next_toks[4]], dtype=torch.long)
        p_last = torch.tensor([9], dtype=torch.int32)
        h_after, aux_after = lm(t_last, p_last)
        ref_h9, ref_aux9, ref_lg9 = ref_dec_outputs[4]
        rel_h9 = float(
            torch.norm(h_after.float() - ref_h9.float())
            / (torch.norm(ref_h9.float()) + 1e-8)
        )
        assert rel_h9 < 0.03, f"stock-after-kernel pos=9 hidden rel={rel_h9:.5f}"
        for ai, (aa, ra) in enumerate(zip(aux_after, ref_aux9, strict=True)):
            rel_a9 = float(
                torch.norm(aa.float() - ra.float()) / (torch.norm(ra.float()) + 1e-8)
            )
            assert rel_a9 < 0.03, f"stock-after-kernel aux[{ai}] rel={rel_a9:.5f}"
        lg_after = lm.compute_logits(h_after)
        assert int(torch.argmax(lg_after[0])) == int(torch.argmax(ref_lg9[0]))


@torch.no_grad()
def test_ragged_windows_and_async_device_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ragged windows `[3, 1]` with padded output rows `[8]` and device-updated
    positions (`subtract_num_rejected_tokens` simulation) match stock per request."""
    cfg = _tiny_serving_cfg()
    ckpt = _build_ckpt(cfg, seed=11)
    stack, lm, vllm_cfg, kv_list, layer_names = _setup_ergo_model(cfg, ckpt)
    with stack:
        runner = _make_serving_runner(lm, vllm_cfg, cfg)
        drv = _bind_driver(runner, monkeypatch)

        # Prefill request 0 (4 tokens) and request 1 (3 tokens) in separate pages.
        bt_swa = torch.tensor([[2, 3, 0, 0], [8, 9, 0, 0]], dtype=torch.int32)
        bt_gl = torch.tensor([[4, 5, 0, 0], [10, 11, 0, 0]], dtype=torch.int32)
        p0_toks = [11, 22, 33, 44]
        p1_toks = [55, 66, 77]
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg,
            layer_names,
            [4, 3],
            [0, 1, 2, 3, 0, 1, 2],
            bt_swa,
            bt_gl,
        )
        lm(
            torch.tensor(p0_toks + p1_toks, dtype=torch.long),
            torch.tensor([0, 1, 2, 3, 0, 1, 2], dtype=torch.int32),
        )
        kv_backup = [kv.clone() for kv in kv_list]

        # Stock reference for ragged step: req0 gets [88, 99, 111] @ [4, 5, 6],
        # req1 gets [123] @ [2] (simulating 1 rejected draft token -> pos 2!).
        r0_new = [88, 99, 111]
        r1_new = [123]
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg,
            layer_names,
            [3, 1],
            [4, 5, 6, 2],
            bt_swa,
            bt_gl,
        )
        ref_h, ref_aux = lm(
            torch.tensor(r0_new + r1_new, dtype=torch.long),
            torch.tensor([4, 5, 6, 2], dtype=torch.int32),
        )

        for kv, bkp in zip(kv_list, kv_backup, strict=True):
            kv.copy_(bkp)

        # Kernel ragged forward with 8 padded rows; host positions_np keeps
        # optimistic pos=3 for req1 while device positions tensor has corrected 2.
        runner.input_batch.num_computed_tokens_cpu[:2] = [4, 3]
        runner.input_batch.num_prompt_tokens[:2] = [4, 3]
        runner.query_start_loc_np[:3] = [0, 3, 4]
        runner.positions_np[:4] = [4, 5, 6, 3]
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=2, start_index=0, position_ids_override=None
        )
        tok_padded = torch.tensor(r0_new + r1_new + [0, 0, 0, 0], dtype=torch.int32)
        pos_padded = torch.tensor([4, 5, 6, 2, 0, 0, 0, 0], dtype=torch.int32)
        hit, out = drv.try_forward(runner, StepContext(tok_padded, pos_padded))
        assert hit
        mk_h, mk_aux = out
        assert mk_h.shape == (8, cfg.hidden_size) and mk_h.dtype == torch.bfloat16
        rel_h = float(
            torch.norm(mk_h[:4].float() - ref_h.float())
            / (torch.norm(ref_h.float()) + 1e-8)
        )
        assert rel_h < 0.03, f"ragged hidden rel={rel_h:.5f}"
        assert torch.equal(mk_h[4:], torch.zeros_like(mk_h[4:]))
        for ai, (ma, ra) in enumerate(zip(mk_aux, ref_aux, strict=True)):
            assert ma.shape == (8, cfg.hidden_size) and ma.dtype == torch.float32
            rel_a = float(
                torch.norm(ma[:4].float() - ra.float())
                / (torch.norm(ra.float()) + 1e-8)
            )
            assert rel_a < 0.03, f"ragged aux[{ai}] rel={rel_a:.5f}"
            assert torch.equal(ma[4:], torch.zeros_like(ma[4:]))


def test_shorthand_guards_rank_agreement_and_step_mix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `VLLM_TPU_MEGAKERNEL=ergo`, startup/bind decline guards, rank
    agreement, and step-mix hit-rate tracking via `fake_runner`."""
    monkeypatch.setattr(agreement_mod, "_tp_cpu_group", lambda: None)
    monkeypatch.setattr(stepping, "get_forward_context", lambda: _ACTIVE_FWD)

    cfg = _tiny_serving_cfg()
    hf_cfg = _to_hf_config(cfg)

    def _spec_runner(**kw: Any) -> Any:
        defaults: dict[str, Any] = {
            "hf_config": hf_cfg,
            "megakernel": "ergo",
            "tp_size": 32,
            "block_size": 128,
            "kv_cache_dtype": "fp8",
            "enable_expert_parallel": True,
            "enable_prefix_caching": True,
        }
        defaults.update(kw)
        return testing.fake_runner(**defaults)

    # Shorthand via VLLM_TPU_MEGAKERNEL=ergo resolves to Ergo and declines bad TP.
    monkeypatch.setenv("VLLM_TPU_MEGAKERNEL", "ergo")
    assert (
        driver_mod.ProgramDriver.maybe_create(_spec_runner(megakernel=None, tp_size=8))
        is None
    )
    monkeypatch.delenv("VLLM_TPU_MEGAKERNEL", raising=False)
    assert driver_mod.ProgramDriver.maybe_create(_spec_runner(tp_size=8)) is None
    # Unsupported KV dtype / block size / DP>1 / LoRA / multimodal decline.
    assert (
        driver_mod.ProgramDriver.maybe_create(_spec_runner(kv_cache_dtype="auto"))
        is None
    )
    assert driver_mod.ProgramDriver.maybe_create(_spec_runner(block_size=256)) is None
    assert (
        guards_mod.check_spec(
            _spec_runner(block_size=512),
            ergo_mk_mod.SPEC,
            view=RunnerView(_spec_runner(block_size=512)),
        )
        is None
    )
    assert (
        guards_mod.check_spec(
            _spec_runner(megakernel="ergo_dp4", tp_size=8, dp_size=4, block_size=512),
            ergo_dp4_mod.SPEC,
            view=RunnerView(
                _spec_runner(
                    megakernel="ergo_dp4", tp_size=8, dp_size=4, block_size=512
                )
            ),
        )
        is None
    )
    assert (
        driver_mod.ProgramDriver.maybe_create(_spec_runner(lora_config=object()))
        is None
    )
    assert (
        driver_mod.ProgramDriver.maybe_create(_spec_runner(supports_mm_inputs=True))
        is None
    )
    # Wrong TPU chip declines via check_spec.
    monkeypatch.setattr(
        "vllm_torchtpu.utils.local_device_kind", lambda: "TPU6e", raising=False
    )
    assert (
        driver_mod.ProgramDriver.maybe_create(
            _spec_runner(device=SimpleNamespace(type="tpu"))
        )
        is None
    )
    # Missing weights declines cleanly with DeclinedDriver.
    hf_tp32 = _to_hf_config(
        ErgoMegakernelConfig(
            vocab_size=4096,
            hidden_size=256,
            num_hidden_layers=4,
            num_attention_heads=64,
            num_key_value_heads=1,
            head_dim=128,
            local_attention_window=8,
            global_attention_every_n_layers=2,
            num_dense_blocks=1,
            first_dense_intermediate_size=4096,
            num_experts=32,
            num_experts_per_tok=2,
            moe_intermediate_size=128,
            shared_intermediate_size=4096,
            quantization="mxfp4",
        )
    )
    drv_no_w = driver_mod.ProgramDriver.maybe_create(
        _spec_runner(hf_config=hf_tp32, model=None)
    )
    assert isinstance(drv_no_w, driver_mod.DeclinedDriver)
    assert drv_no_w.decline.code == "ergo_weights_unavailable"

    # Full bind + peer agreement decline + step-mix hit rate on CPU model.
    ckpt = _build_ckpt(cfg, seed=7)
    stack, lm, vllm_cfg, kv_list, layer_names = _setup_ergo_model(cfg, ckpt)
    with stack:
        runner = _make_serving_runner(lm, vllm_cfg, cfg)
        # Peer decline during bind agreement propagates cleanly to DeclinedDriver.
        codes = driver_mod.vote_codes(ergo_mk_mod.SPEC.decline_codes)
        calls = {"n": 0}

        def _fake_reduce(t: Any, g: Any = None) -> None:
            del g
            calls["n"] += 1
            if calls["n"] >= 2:
                t[0] = max(int(t[0]), codes.index("cache_layout_incompatible") + 1)

        fake_grp = SimpleNamespace(all_reduce_max=_fake_reduce)
        monkeypatch.setattr(agreement_mod, "_tp_cpu_group", lambda: fake_grp)
        monkeypatch.setattr(agreement_mod, "_all_reduce_max", _fake_reduce)
        monkeypatch.setattr(
            ergo_mk_mod,
            "SPEC",
            dataclasses.replace(
                ergo_mk_mod.SPEC,
                tp_sizes=(1,),
                requires={**ergo_mk_mod.SPEC.requires, "block_size": str(_PAGE_SIZE)},
            ),
        )
        drv_peer = driver_mod.ProgramDriver.maybe_create(runner)
        assert isinstance(drv_peer, driver_mod.ProgramDriver)
        runner._megakernel = drv_peer
        drv_peer.bind_and_warmup(runner)
        assert isinstance(runner._megakernel, driver_mod.DeclinedDriver)
        assert (
            runner._megakernel.decline.code == "peer_declined:cache_layout_incompatible"
        )

        # Normal single-rank driver tracks prefill decline, batch decline, and MK hits.
        drv = _bind_driver(runner, monkeypatch)
        drv.on_warmup_done(runner)
        bt = torch.zeros((4, 4), dtype=torch.int32)
        _ACTIVE_FWD.attn_metadata = _make_step_md(cfg, layer_names, [1], [4], bt, bt)

        # Prefill step declined (`num_computed < num_prompt`).
        runner.input_batch.num_computed_tokens_cpu[0] = 0
        runner.input_batch.num_prompt_tokens[0] = 4
        runner.query_start_loc_np[:2] = [0, 1]
        runner.positions_np[0] = 0
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=1, start_index=0, position_ids_override=None
        )
        ids = torch.zeros((8,), dtype=torch.int32)
        pos = torch.zeros((8,), dtype=torch.int32)
        assert not drv.try_forward(runner, StepContext(ids, pos))[0]

        # Over-batch step declined (`num_reqs=5 > max_reqs=4`).
        runner.input_batch.num_computed_tokens_cpu[:5] = 4
        runner.input_batch.num_prompt_tokens[:5] = 4
        runner.query_start_loc_np[:6] = [0, 1, 2, 3, 4, 5]
        runner.positions_np[:5] = 4
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=5, start_index=0, position_ids_override=None
        )
        bt_5 = torch.zeros((5, 4), dtype=torch.int32)
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg, layer_names, [1] * 5, [4] * 5, bt_5, bt_5
        )
        assert not drv.try_forward(runner, StepContext(ids, pos))[0]
        _ACTIVE_FWD.attn_metadata = _make_step_md(cfg, layer_names, [1], [4], bt, bt)

        # Over-context position and oversized block table decline cleanly.
        runner.input_batch.num_computed_tokens_cpu[:2] = [32, 4]
        runner.input_batch.num_prompt_tokens[:2] = [4, 4]
        runner.query_start_loc_np[:2] = [0, 1]
        runner.positions_np[0] = 32
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=1, start_index=0, position_ids_override=None
        )
        assert not drv.try_forward(runner, StepContext(ids, pos))[0]

        runner.input_batch.num_computed_tokens_cpu[0] = 4
        runner.positions_np[0] = 4
        bt_wide = torch.zeros((4, 5), dtype=torch.int32)
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg, layer_names, [1], [4], bt_wide, bt_wide
        )
        assert not drv.try_forward(runner, StepContext(ids, pos))[0]

        runner.input_batch.num_computed_tokens_cpu[0] = 8
        runner.positions_np[0] = 8
        bt_narrow = torch.zeros((4, 1), dtype=torch.int32)
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg, layer_names, [1], [8], bt_narrow, bt_narrow
        )
        assert not drv.try_forward(runner, StepContext(ids, pos))[0]
        runner.input_batch.num_computed_tokens_cpu[0] = 4
        runner.positions_np[0] = 4
        _ACTIVE_FWD.attn_metadata = _make_step_md(cfg, layer_names, [1], [4], bt, bt)

        # Eligible decode steps hit MK (`mk_t4_b4` and `mk_t4_b16`).
        runner.query_start_loc_np[:2] = [0, 1]
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=1, start_index=0, position_ids_override=None
        )
        assert drv.try_forward(runner, StepContext(ids, pos))[0]
        runner.query_start_loc_np[:3] = [0, 1, 2]
        runner.positions_np[:2] = [4, 4]
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=2, start_index=0, position_ids_override=None
        )
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg, layer_names, [1, 1], [4, 4], bt, bt
        )
        assert drv.try_forward(runner, StepContext(ids, pos))[0]

        assert drv.step_mix_tracker.counts == {
            "stock_prefill": 1,
            "stock_over_batch": 1,
            "stock_over_ctx": 3,
            "mk_t4_b4": 1,
            "mk_t4_b16": 1,
        }
        del kv_list


@torch.no_grad()
def test_bind_hma_dedup_and_incompatible_kv_declines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HMA shared contiguous KV pools deduplicate without double donation,
    and incompatible KV layouts (bundle, strided, partial alias, non-unit scale)
    fail closed at bind()."""
    cfg = _tiny_serving_cfg()
    ckpt = _build_ckpt(cfg, seed=19)
    stack, lm, vllm_cfg, kv_list, layer_names = _setup_ergo_model(cfg, ckpt)
    with stack:
        # 1. Share layer 0 (SWA) and layer 1 (global) on one contiguous tensor (HMA).
        shared_kv = kv_list[0]
        lm.model.layers[1].attention.attn.kv_cache = [shared_kv]
        runner = _make_serving_runner(lm, vllm_cfg, cfg)
        drv = _bind_driver(runner, monkeypatch)
        prog = drv.program
        assert len(prog._kv_caches) == 3 and prog._layer_kv_pool == (0, 0, 1, 2)

        bt_swa = torch.tensor([[2, 5, 0, 0]], dtype=torch.int32)
        bt_gl = torch.tensor([[4, 7, 0, 0]], dtype=torch.int32)
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg, layer_names, [1], [0], bt_swa, bt_gl
        )
        runner.input_batch.num_computed_tokens_cpu[0] = 0
        runner.input_batch.num_prompt_tokens[0] = 0
        runner.query_start_loc_np[:2] = [0, 1]
        runner.positions_np[0] = 0
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=1, start_index=0, position_ids_override=None
        )
        hit, _ = drv.try_forward(
            runner,
            StepContext(
                torch.tensor([9], dtype=torch.int32),
                torch.tensor([0], dtype=torch.int32),
            ),
        )
        assert hit
        # Both SWA page 2 and global page 4 were written into `shared_kv`.
        assert bool(torch.any(shared_kv[2] != 0))
        assert bool(torch.any(shared_kv[4] != 0))
        assert not bool(torch.any(shared_kv[0] != 0))

        # Decode parity at pos=1 reading pages written into the HMA-shared pool
        # (SWA layer 0 page 2, global layer 1 page 4).
        hma_bkp = [kv.clone() for kv in prog._kv_caches]
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg, layer_names, [1], [1], bt_swa, bt_gl
        )
        t_ref = torch.tensor([23], dtype=torch.long)
        p_ref = torch.tensor([1], dtype=torch.int32)
        h_ref, aux_ref = lm(t_ref, p_ref)
        for kv, bkp in zip(prog._kv_caches, hma_bkp, strict=True):
            kv.copy_(bkp)
        runner.input_batch.num_computed_tokens_cpu[0] = 1
        runner.positions_np[0] = 1
        hit_dec, out_dec = drv.try_forward(
            runner,
            StepContext(
                torch.tensor([23], dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32),
            ),
        )
        assert hit_dec
        mk_h_dec, mk_aux_dec = out_dec
        rel_h = float(
            torch.norm(mk_h_dec.float() - h_ref.float())
            / (torch.norm(h_ref.float()) + 1e-8)
        )
        assert rel_h < 0.03, f"HMA decode hidden rel={rel_h:.5f}"
        for ai, (ma, ra) in enumerate(zip(mk_aux_dec, aux_ref, strict=True)):
            rel_a = float(
                torch.norm(ma.float() - ra.float()) / (torch.norm(ra.float()) + 1e-8)
            )
            assert rel_a < 0.03, f"HMA decode aux[{ai}] rel={rel_a:.5f}"

        # 2. Non-unit FP8 scale must fail closed with DeclinedDriver.
        lm.model.layers[0].attention.attn._k_scale_float = 0.5
        runner_bad_scale = _make_serving_runner(lm, vllm_cfg, cfg)
        drv_bs = _bind_driver_or_declined(runner_bad_scale, monkeypatch)
        assert isinstance(drv_bs, driver_mod.DeclinedDriver)
        assert drv_bs.decline.code == "cache_layout_incompatible"
        lm.model.layers[0].attention.attn._k_scale_float = 1.0

        # 3. Non-contiguous strided view (block-major bundle slice) fails closed.
        bundle = torch.zeros(
            (_NUM_BLOCKS, 2, _PAGE_SIZE, 1, 4, cfg.head_dim), dtype=torch.float8_e4m3fn
        )
        lm.model.layers[0].attention.attn.kv_cache = [bundle[:, 0]]
        runner_strided = _make_serving_runner(lm, vllm_cfg, cfg)
        drv_st = _bind_driver_or_declined(runner_strided, monkeypatch)
        assert isinstance(drv_st, driver_mod.DeclinedDriver)
        assert drv_st.decline.code == "cache_layout_incompatible"

        # 4. Contiguous offset slice sharing backing storage with another layer fails.
        lm.model.layers[0].attention.attn.kv_cache = [shared_kv]
        big = torch.zeros(
            (2 * _NUM_BLOCKS, _PAGE_SIZE, 1, 4, cfg.head_dim), dtype=torch.float8_e4m3fn
        )
        lm.model.layers[0].attention.attn.kv_cache = [big[:_NUM_BLOCKS]]
        lm.model.layers[1].attention.attn.kv_cache = [big[_NUM_BLOCKS:]]
        runner_off = _make_serving_runner(lm, vllm_cfg, cfg)
        drv_off = _bind_driver_or_declined(runner_off, monkeypatch)
        assert isinstance(drv_off, driver_mod.DeclinedDriver)
        assert drv_off.decline.code == "cache_layout_incompatible"

        # 5. _kv_cache_bundle attribute on runner fails closed.
        lm.model.layers[0].attention.attn.kv_cache = [kv_list[0]]
        lm.model.layers[1].attention.attn.kv_cache = [kv_list[1]]
        runner_bun = _make_serving_runner(lm, vllm_cfg, cfg)
        runner_bun._kv_cache_bundle = bundle
        drv_bn = _bind_driver_or_declined(runner_bun, monkeypatch)
        assert isinstance(drv_bn, driver_mod.DeclinedDriver)
        assert drv_bn.decline.code == "cache_layout_incompatible"


def _bind_driver_or_declined(runner: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(agreement_mod, "_tp_cpu_group", lambda: None)
    monkeypatch.setattr(stepping, "get_forward_context", lambda: _ACTIVE_FWD)
    monkeypatch.setattr(
        ergo_mk_mod,
        "SPEC",
        dataclasses.replace(
            ergo_mk_mod.SPEC,
            tp_sizes=(1,),
            requires={**ergo_mk_mod.SPEC.requires, "block_size": str(_PAGE_SIZE)},
        ),
    )
    drv = driver_mod.ProgramDriver.maybe_create(runner)
    assert isinstance(drv, driver_mod.ProgramDriver)
    runner._megakernel = drv
    drv.bind_and_warmup(runner)
    return runner._megakernel


def test_dp4_shorthand_guards_and_torus_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `ergo_dp4` explicit shorthand, DP+EP guard acceptance,
    `tpu_distributed.global_device_attributes()` torus assertions, and EP-sharded
    weight loading."""
    import json
    import sys
    import tempfile

    import jax
    import safetensors.torch as st_torch

    from vllm_torchtpu.megakernel.adapter.driver import MeshDecline
    from vllm_torchtpu.models.ergo.megakernel import adapter as ergo_adapter
    from vllm_torchtpu.models.ergo.megakernel import dp4 as ergo_dp4_mod
    from vllm_torchtpu.models.ergo.megakernel import weights as ergo_weights_mod

    monkeypatch.setattr(agreement_mod, "_tp_cpu_group", lambda: None)
    monkeypatch.setattr(agreement_mod, "_kernel_mesh_cpu_group", lambda: None)

    cfg = _tiny_serving_cfg()
    hf_tp8 = _to_hf_config(
        ErgoMegakernelConfig(
            vocab_size=1024,
            hidden_size=256,
            num_hidden_layers=4,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=128,
            local_attention_window=8,
            global_attention_every_n_layers=2,
            num_dense_blocks=1,
            first_dense_intermediate_size=1024,
            num_experts=32,
            num_experts_per_tok=2,
            moe_intermediate_size=128,
            shared_intermediate_size=1024,
            quantization="mxfp4",
        )
    )
    assert ergo_dp4_mod.SPEC.name == "ergo_dp4"
    assert ergo_dp4_mod.SPEC.tp_sizes == (8,)

    # Fake v7x 2x2x4 physical device table matching live ep_rank_order:
    # local tp_rank 0..7 = [0,1,4,5,6,7,2,3], host z = (2, 0, 3, 1).
    local_tp_order = (0, 1, 4, 5, 6, 7, 2, 3)
    host_z = (2, 0, 3, 1)
    attrs = []
    mesh_ids = []
    for d in range(4):
        z = host_z[d]
        for l_idx in local_tp_order:
            chip = l_idx // 2
            x, y = chip % 2, chip // 2
            core = l_idx % 2
            dev_id = ((z * 2 + y) * 2 + x) * 2 + core
            attrs.append(
                SimpleNamespace(id=dev_id, coords=(x, y, z), core_on_chip=core)
            )
            mesh_ids.append(SimpleNamespace(id=dev_id))
    fake_tpu_dist = SimpleNamespace(global_device_attributes=lambda: list(attrs))
    fake_pallas_pkg = SimpleNamespace(
        _internal=SimpleNamespace(
            distributed=SimpleNamespace(tpu_distributed=fake_tpu_dist)
        )
    )
    monkeypatch.setitem(sys.modules, "torch_tpu._internal", fake_pallas_pkg._internal)
    monkeypatch.setitem(
        sys.modules,
        "torch_tpu._internal.distributed",
        fake_pallas_pkg._internal.distributed,
    )
    fake_mesh = SimpleNamespace(devices=np.array(mesh_ids, dtype=object).reshape(4, 8))
    ergo_adapter._verify_dp4_mesh_topology(fake_mesh, 4, 8)

    # Misaligned (x, y, core) across DP hosts must fail closed with MeshDecline.
    bad_devs = np.array(mesh_ids, dtype=object).reshape(4, 8).copy()
    bad_devs[1, 0], bad_devs[1, 1] = bad_devs[1, 1], bad_devs[1, 0]
    with pytest.raises(MeshDecline) as exc_info:
        ergo_adapter._verify_dp4_mesh_topology(SimpleNamespace(devices=bad_devs), 4, 8)
    assert exc_info.value.result.code == "pallas_mesh_mismatch"

    # Mixed Z inside one DP host fails closed too.
    bad_z = np.array(mesh_ids, dtype=object).reshape(4, 8).copy()
    bad_z[0, 0], bad_z[1, 0] = bad_z[1, 0], bad_z[0, 0]
    with pytest.raises(MeshDecline) as exc_z:
        ergo_adapter._verify_dp4_mesh_topology(SimpleNamespace(devices=bad_z), 4, 8)
    assert exc_z.value.result.code == "pallas_mesh_mismatch"

    # Explicit `ergo_dp4` resolves via plugin driver, passes DP4+EP guards, and
    # declines cleanly with pallas_mesh_mismatch when topology check fails.
    runner_dp = testing.fake_runner(
        hf_config=hf_tp8,
        megakernel="ergo_dp4",
        tp_size=8,
        dp_size=4,
        block_size=128,
        kv_cache_dtype="fp8",
        enable_expert_parallel=True,
        enable_prefix_caching=True,
        _dp_lockstep_enabled=lambda: True,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.ep_mesh.get_ep_group",
        lambda: SimpleNamespace(world_size=32, cpu_group=None, rank_in_group=0),
        raising=False,
    )
    drv_no_w = driver_mod.ProgramDriver.maybe_create(runner_dp)
    assert isinstance(drv_no_w, driver_mod.DeclinedDriver)
    assert drv_no_w.decline.code == "ergo_weights_unavailable"

    # Verify EP-sharded safetensors loading for dp4 on CPU (tp=2, ep=4).
    ckpt = _build_ckpt(cfg, seed=11)
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_json = {
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "local_attention_window": cfg.local_attention_window,
            "global_attention_every_n_layers": cfg.global_attention_every_n_layers,
            "global_attention_scale": cfg.global_attention_scale,
            "num_dense_blocks": cfg.num_dense_blocks,
            "first_dense_intermediate_size": cfg.first_dense_intermediate_size,
            "num_experts": cfg.num_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "shared_intermediate_size": cfg.shared_intermediate_size,
            "rope_theta": cfg.rope_theta,
            "rms_norm_eps": cfg.rms_norm_eps,
            "moe_routed_scaling_factor": cfg.moe_routed_scaling_factor,
            "quantization_config": {"quant_method": "mxfp4"},
        }
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_json, f)
        st_torch.save_file(ckpt, os.path.join(tmpdir, "model.safetensors"))
        w_cpu = ergo_weights_mod.load_ergo_rank_torch_weights(
            tmpdir,
            cfg,
            tp_rank=0,
            tp_size=2,
            ep_rank=3,
            ep_size=4,
            device=torch.device("cpu"),
            num_workers=2,
        )
        assert w_cpu["wqkv"].shape[0] == 2
        assert w_cpu["e_up"].shape[0] == 4
    del jax


@torch.no_grad()
def test_dp4_lockstep_equal_buckets_idle_peer_and_agreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DP4 `decide()`/`forward()`/`_route_kernel_mesh` handle unequal DP
    request counts, `_dp_dummy_active=True` idle participation, and cross-DP
    prefill/bucket disagreement fallback cleanly."""
    from vllm_torchtpu.megakernel.core.runtime.contract import StepDecision
    from vllm_torchtpu.models.ergo.megakernel import dp4 as ergo_dp4_mod

    cfg = _tiny_serving_cfg()
    ckpt = _build_ckpt(cfg, seed=29)
    stack, lm, vllm_cfg, _, layer_names = _setup_ergo_model(cfg, ckpt)
    with stack:
        runner = _make_serving_runner(lm, vllm_cfg, cfg)
        runner.parallel_config.data_parallel_size = 2
        runner.vllm_config.parallel_config.data_parallel_size = 2
        runner._dp_lockstep_enabled = lambda: True
        runner._dp_step_max_reqs = 0
        runner._dp_dummy_active = False

        class _VoteGrp:
            def __init__(self) -> None:
                self.peer_votes = [0]
                self.peer_token: int | None = None

            def all_reduce(self, t: torch.Tensor, g: Any) -> None:
                assert g is self
                tok = int(t[1])
                pt = tok if self.peer_token is None else self.peer_token
                t[0] = max(int(t[0]), *self.peer_votes)
                t[1] = max(tok, pt)
                t[2] = max(-tok, -pt)

        grp = _VoteGrp()
        monkeypatch.setattr(agreement_mod, "_tp_cpu_group", lambda: None)
        monkeypatch.setattr(agreement_mod, "_kernel_mesh_cpu_group", lambda: grp)
        monkeypatch.setattr(driver_mod, "agreement_group", lambda d, r: grp)
        monkeypatch.setattr(stepping, "agreement_group", lambda d, r: grp)
        monkeypatch.setattr(agreement_mod, "_all_reduce_max", grp.all_reduce)
        monkeypatch.setattr(stepping, "get_forward_context", lambda: _ACTIVE_FWD)
        monkeypatch.setattr(
            ergo_dp4_mod,
            "SPEC",
            dataclasses.replace(
                ergo_dp4_mod.SPEC,
                tp_sizes=(1,),
                requires={**ergo_dp4_mod.SPEC.requires, "block_size": str(_PAGE_SIZE)},
            ),
        )
        runner.vllm_config.additional_config = {
            "megakernel": {
                "plugin": "vllm_torchtpu.models.ergo.megakernel.dp4",
                "options": {
                    "page_size": _PAGE_SIZE,
                    "max_reqs": "1,4,8",
                    "k_tile": 128,
                    "n_tile": 128,
                    "comm_mode": "flat",
                },
            }
        }
        # CPU runner has 1 JAX device in main pytest process, so force dp_size=1 in mesh
        # while exercising _dp_step_max_reqs / _dp_dummy_active and cross-DP voting.
        runner.parallel_config.data_parallel_size = 1
        runner.vllm_config.parallel_config.data_parallel_size = 1
        drv = driver_mod.ProgramDriver.maybe_create(runner)
        assert isinstance(drv, driver_mod.ProgramDriver)
        runner._megakernel = drv
        drv.bind_and_warmup(runner)
        drv.on_warmup_done(runner)
        assert drv.pool_layout_facts["kv_pool_blocks"] == tuple(
            _NUM_BLOCKS for _ in drv.program._kv_caches
        )
        assert drv.pool_layout_facts["max_pages_per_seq"] == 4

        # Force _is_dp=True for bucket sizing + idle dummy step unit checks.
        drv.program._is_dp = True
        bt = torch.zeros((4, 4), dtype=torch.int32)
        _ACTIVE_FWD.attn_metadata = _make_step_md(cfg, layer_names, [1], [1], bt, bt)
        runner.input_batch.num_computed_tokens_cpu[:4] = 1
        runner.input_batch.num_prompt_tokens[:4] = 1
        runner.query_start_loc_np[:2] = [0, 1]
        runner.positions_np[:1] = 1
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=1, start_index=0, position_ids_override=None
        )
        # 1 local req, peer has 3 reqs (_dp_step_max_reqs=3) -> bucket_t=16.
        runner._dp_step_max_reqs = 3
        dec_eq = drv.program.decide(
            StepContext(
                torch.zeros((16,), dtype=torch.int32),
                torch.zeros((16,), dtype=torch.int32),
            ),
            drv._forward_view(runner),
        )
        assert dec_eq == StepDecision(True, "mk_t4_b16", 1, 1, 16)

        # Normal step with non-None position_ids_override declines as stock_override.
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=0,
            start_index=0,
            position_ids_override=torch.zeros((16,), dtype=torch.int32),
        )
        assert drv.try_forward(
            runner,
            StepContext(
                torch.zeros((16,), dtype=torch.int32),
                torch.zeros((16,), dtype=torch.int32),
            ),
        ) == (False, None)
        assert drv.step_mix_tracker.counts["stock_override"] == 1

        # Idle DP host (_dp_dummy_active=True matching TPUModelRunner._dummy_run,
        # which sets position_ids_override) participates cleanly via mk_dp_idle_b16,
        # caches its zero inputs across repeated steps, and leaves KV untouched.
        runner._dp_dummy_active = True
        kv_before = [kv.clone() for kv in drv.program._kv_caches]
        for _ in range(2):
            hit_idle, out_idle = drv.try_forward(
                runner,
                StepContext(
                    torch.zeros((16,), dtype=torch.int32),
                    torch.zeros((16,), dtype=torch.int32),
                ),
            )
            assert hit_idle
            idle_h, idle_aux = out_idle
            assert idle_h.shape == (16, cfg.hidden_size)
            assert torch.equal(idle_h, torch.zeros_like(idle_h))
            assert all(torch.equal(a, torch.zeros_like(a)) for a in idle_aux)
        assert len(drv.program._idle_step_cache) == 1
        for kv_now, kv_prev in zip(drv.program._kv_caches, kv_before, strict=True):
            assert torch.equal(kv_now, kv_prev)
        runner._dp_dummy_active = False
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=1, start_index=0, position_ids_override=None
        )

        # Cross-DP prefill peer forces decoding rank back to stock.
        grp.peer_votes = [stepping._STEP_VOTE_CODES.index("stock_prefill") + 1]
        assert drv.try_forward(
            runner,
            StepContext(
                torch.zeros((16,), dtype=torch.int32),
                torch.zeros((16,), dtype=torch.int32),
            ),
        ) == (False, None)
        assert drv.step_mix_tracker.counts["stock_peer_declined:stock_prefill"] == 1
        assert drv.step_mix_tracker.counts["mk_dp_idle_b16"] == 2


@torch.no_grad()
def test_dp4_coordinated_step_folds_agree_on_decline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_dp_coordinated_step` coordinates `ErgoMonoProgram` eligibility
    across busy and idle DP ranks so `_route_kernel_mesh` skips the second
    `agree_on_decline` collective."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.models.ergo.megakernel import dp4 as ergo_dp4_mod
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    cfg = _tiny_serving_cfg()
    ckpt = _build_ckpt(cfg, seed=31)
    stack, lm, vllm_cfg, _, layer_names = _setup_ergo_model(cfg, ckpt)
    with stack:
        runner = _make_serving_runner(lm, vllm_cfg, cfg)
        runner._dp_lockstep_enabled = lambda: True
        runner._dp_step_max_reqs = 0
        runner._dp_dummy_active = False
        runner._dp_step_mk_pre_decision = None
        runner.supports_mm_inputs = False
        runner._pp_is_first = True
        runner._pp_is_last = True
        runner._adaptive_verification = None
        runner.most_model_len = None
        runner.num_tokens_paddings = [16, 32]
        runner.input_batch.req_ids = ["r0"]
        runner.input_batch.num_reqs = 1
        runner.input_batch.req_id_to_index = {"r0": 0}
        runner.input_batch.block_table = SimpleNamespace(
            block_tables=[
                SimpleNamespace(max_num_blocks_per_req=4),
                SimpleNamespace(max_num_blocks_per_req=4),
            ]
        )

        monkeypatch.setattr(agreement_mod, "_tp_cpu_group", lambda: None)
        monkeypatch.setattr(stepping, "get_forward_context", lambda: _ACTIVE_FWD)
        monkeypatch.setattr(
            ergo_dp4_mod,
            "SPEC",
            dataclasses.replace(
                ergo_dp4_mod.SPEC,
                tp_sizes=(1,),
                requires={**ergo_dp4_mod.SPEC.requires, "block_size": str(_PAGE_SIZE)},
            ),
        )
        runner.vllm_config.additional_config = {
            "megakernel": {
                "plugin": "vllm_torchtpu.models.ergo.megakernel.dp4",
                "options": {
                    "page_size": _PAGE_SIZE,
                    "max_reqs": "1,4,8",
                    "k_tile": 128,
                    "n_tile": 128,
                    "comm_mode": "flat",
                },
            }
        }
        drv = driver_mod.ProgramDriver.maybe_create(runner)
        assert isinstance(drv, driver_mod.ProgramDriver)
        runner._megakernel = drv
        drv.bind_and_warmup(runner)
        drv.on_warmup_done(runner)
        drv.program._is_dp = True

        # Pair active runner (rank 0) with an idle peer (rank 1) sharing the
        # same bound driver contract for _dp_coordinated_step.
        idle = object.__new__(TPUModelRunner)
        idle._dp_lockstep_enabled = lambda: True
        idle.num_tokens_paddings = [16, 32]
        idle._dp_step_other_decode = False
        idle._dp_step_prompt_logprob_rows = 0
        idle._dp_step_running_reqs_bounds = None
        idle._dp_step_mk_pre_decision = None
        idle._dp_dummy_active = True
        idle.supports_mm_inputs = False
        idle._pp_is_first = True
        idle._pp_is_last = True
        idle._adaptive_verification = None
        idle._megakernel = drv

        def _sync_dp(
            active_args: tuple[Any, ...],
            active_kwargs: dict[str, Any],
        ) -> tuple[tuple[int | None, int], tuple[int | None, int]]:
            sent: list[torch.Tensor] = []
            for rank, r_obj, args, kw in (
                (0, runner, active_args, active_kwargs),
                (1, idle, (0, 0), {}),
            ):
                grp = SimpleNamespace(rank_in_group=rank, world_size=2, cpu_group=None)
                monkeypatch.setattr(parallel_state, "get_dp_group", lambda grp=grp: grp)
                monkeypatch.setattr(
                    torch.distributed,
                    "all_reduce",
                    lambda t, op=None, group=None: sent.append(t.clone()),
                )
                TPUModelRunner._dp_coordinated_step(r_obj, *args, **kw)
            reduced = torch.stack(sent).amax(dim=0)
            outs: list[tuple[int | None, int]] = []
            for rank, r_obj, args, kw in (
                (0, runner, active_args, active_kwargs),
                (1, idle, (0, 0), {}),
            ):
                grp = SimpleNamespace(rank_in_group=rank, world_size=2, cpu_group=None)
                monkeypatch.setattr(parallel_state, "get_dp_group", lambda grp=grp: grp)
                monkeypatch.setattr(
                    torch.distributed,
                    "all_reduce",
                    lambda t, op=None, group=None: t.copy_(reduced),
                )
                outs.append(TPUModelRunner._dp_coordinated_step(r_obj, *args, **kw))
            return outs[0], outs[1]

        def _fail_agree(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("agree_on_decline called despite pre-decision")

        monkeypatch.setattr(stepping, "agree_on_decline", _fail_agree)

        # Case A: decode on rank 0 + idle rank 1 -> BOTH pre-agree on bucket_t=4.
        bt = torch.zeros((4, 4), dtype=torch.int32)
        _ACTIVE_FWD.attn_metadata = _make_step_md(cfg, layer_names, [1], [1], bt, bt)
        runner.input_batch.num_computed_tokens_cpu[:4] = 1
        runner.input_batch.num_prompt_tokens[:4] = 1
        runner.query_start_loc_np[:2] = [0, 1]
        runner.positions_np[:1] = 1
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=1, start_index=0, position_ids_override=None
        )
        sched_dec = SimpleNamespace(num_scheduled_tokens={"r0": 1})
        out_act, out_idl = _sync_dp(
            (1, 1),
            {"local_num_reqs": 1, "local_mk_scheduler_output": sched_dec},
        )
        assert out_act == (16, 1) and out_idl == (16, 1)
        assert runner._dp_step_mk_pre_decision == (True, 4)
        assert idle._dp_step_mk_pre_decision == (True, 4)

        hit_a, _ = drv.try_forward(
            runner,
            StepContext(
                torch.zeros((16,), dtype=torch.int32),
                torch.zeros((16,), dtype=torch.int32),
            ),
        )
        assert hit_a
        # Idle peer reuses the pre-decision with zero agree_on_decline calls.
        runner._dp_dummy_active = True
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=0,
            start_index=0,
            position_ids_override=torch.zeros((16,), dtype=torch.int32),
        )
        runner._dp_step_mk_pre_decision = idle._dp_step_mk_pre_decision
        hit_i, out_i = drv.try_forward(
            runner,
            StepContext(
                torch.zeros((16,), dtype=torch.int32),
                torch.zeros((16,), dtype=torch.int32),
            ),
        )
        assert hit_i and torch.equal(out_i[0], torch.zeros_like(out_i[0]))
        runner._dp_dummy_active = False
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=1, start_index=0, position_ids_override=None
        )

        # Case B: rank 0 prefill -> BOTH pre-agree on False / stock_prefill.
        sched_pf = SimpleNamespace(num_scheduled_tokens={"r0": 8})
        _sync_dp(
            (8, 1),
            {"local_num_reqs": 1, "local_mk_scheduler_output": sched_pf},
        )
        assert runner._dp_step_mk_pre_decision == (False, "stock_prefill")
        assert idle._dp_step_mk_pre_decision == (False, "stock_prefill")
        assert drv.try_forward(
            runner,
            StepContext(
                torch.zeros((16,), dtype=torch.int32),
                torch.zeros((16,), dtype=torch.int32),
            ),
        ) == (False, None)
        assert drv.step_mix_tracker.counts["stock_prefill"] == 1

        # Case C: multi-chunk step -> BOTH decline as stock_over_batch.
        _sync_dp(
            (16, 2),
            {"local_num_reqs": 1, "local_mk_scheduler_output": sched_dec},
        )
        assert runner._dp_step_mk_pre_decision == (False, "stock_over_batch")
        assert idle._dp_step_mk_pre_decision == (False, "stock_over_batch")

        # Case D: missing/unbound peer -> falls back to None (agree_on_decline).
        idle._megakernel = None
        _sync_dp(
            (1, 1),
            {"local_num_reqs": 1, "local_mk_scheduler_output": sched_dec},
        )
        assert runner._dp_step_mk_pre_decision is None
        assert idle._dp_step_mk_pre_decision is None
        idle._megakernel = drv

        # Case E: MultiGroupBlockTable with narrower SWA width (2 pages vs GL 4).
        runner.input_batch.block_table = SimpleNamespace(
            block_tables=[
                SimpleNamespace(max_num_blocks_per_req=2),
                SimpleNamespace(max_num_blocks_per_req=4),
            ]
        )
        bt_swa = torch.zeros((4, 2), dtype=torch.int32)
        bt_gl = torch.zeros((4, 4), dtype=torch.int32)
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg, layer_names, [1], [1], bt_swa, bt_gl
        )
        runner.input_batch.num_computed_tokens_cpu[:4] = 15
        runner.positions_np[:1] = 15
        _sync_dp(
            (1, 1),
            {"local_num_reqs": 1, "local_mk_scheduler_output": sched_dec},
        )
        assert runner._dp_step_mk_pre_decision == (True, 4)
        hit_e, _ = drv.try_forward(
            runner,
            StepContext(
                torch.zeros((16,), dtype=torch.int32),
                torch.full((16,), 15, dtype=torch.int32),
            ),
        )
        assert hit_e

        # At comp=16, SWA width=2 declines with stock_over_ctx in both paths.
        runner.input_batch.num_computed_tokens_cpu[:4] = 16
        runner.positions_np[:1] = 16
        _sync_dp(
            (1, 1),
            {"local_num_reqs": 1, "local_mk_scheduler_output": sched_dec},
        )
        assert runner._dp_step_mk_pre_decision == (False, "stock_over_ctx")
        assert idle._dp_step_mk_pre_decision == (False, "stock_over_ctx")
        assert drv.try_forward(
            runner,
            StepContext(
                torch.zeros((16,), dtype=torch.int32),
                torch.full((16,), 16, dtype=torch.int32),
            ),
        ) == (False, None)

        # Case F: uncertain pre-vote cases (most_model_len non-multiple,
        # mrope_positions, num_reqs != local_max_chunk_reqs, and idle=False
        # dummy step) return None so agree_on_decline runs cleanly.
        runner.input_batch.num_computed_tokens_cpu[:4] = 15
        runner.positions_np[:1] = 15
        runner.most_model_len = 13
        _sync_dp(
            (1, 1),
            {"local_num_reqs": 1, "local_mk_scheduler_output": sched_dec},
        )
        assert runner._dp_step_mk_pre_decision is None
        runner.most_model_len = None

        runner.mrope_positions = object()
        _sync_dp(
            (1, 1),
            {"local_num_reqs": 1, "local_mk_scheduler_output": sched_dec},
        )
        assert runner._dp_step_mk_pre_decision is None
        runner.mrope_positions = None

        runner.input_batch.num_reqs = 2
        _sync_dp(
            (1, 1),
            {"local_num_reqs": 1, "local_mk_scheduler_output": sched_dec},
        )
        assert runner._dp_step_mk_pre_decision is None
        runner.input_batch.num_reqs = 1

        idle._dp_dummy_active = False
        _sync_dp(
            (1, 1),
            {"local_num_reqs": 1, "local_mk_scheduler_output": sched_dec},
        )
        assert runner._dp_step_mk_pre_decision is None

        # Case G: execute_model clears _dp_step_mk_pre_decision in try/finally on error.
        boom_runner = object.__new__(TPUModelRunner)
        boom_runner.execute_model_state = None
        boom_runner._adaptive_verification = None
        boom_runner._update_states = lambda _s: None
        boom_runner._routed_experts = None
        boom_runner.scheduler_config = SimpleNamespace(async_scheduling=False)
        boom_runner._mtp_prefill_only = False
        boom_runner.vllm_config = SimpleNamespace(
            speculative_config=None, model_config=SimpleNamespace(hf_config=None)
        )
        boom_runner.speculative_config = None
        boom_runner._kv_transfer_lifecycle = None
        boom_runner._dp_step_mk_pre_decision = None
        boom_runner._reorder_batch_for_rpa = lambda _s: (0, 0)
        boom_runner._count_input_chunks = lambda _s: (1, 1)
        boom_runner._any_decode = lambda _s: True
        boom_runner._dp_local_prompt_logprob_rows = lambda _s: 0
        boom_runner.requests = {}

        def _set_pre(*_a: Any, **_kw: Any) -> tuple[int, int]:
            boom_runner._dp_step_mk_pre_decision = (True, 4)
            return 16, 1

        boom_runner._dp_coordinated_step = _set_pre

        def _boom(*_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("injected chunk error")

        boom_runner._readmit_trimmed_drafts = _boom
        fake_sched = SimpleNamespace(
            num_scheduled_tokens={"r0": 1},
            total_num_scheduled_tokens=1,
            scheduled_encoder_inputs={},
        )
        with pytest.raises(RuntimeError, match="injected chunk error"):
            TPUModelRunner.execute_model(boom_runner, fake_sched)
        assert boom_runner._dp_step_mk_pre_decision is None


def test_dp4_multidevice_program_cpu_parity_subprocess() -> None:
    """Spawn a 4-CPU-device subprocess running `ErgoMonoProgram(layout='dp4')`
    (`tp=2, dp=2, ep=4`) from safetensors weights with HMA KV + idle DP peer."""
    import json
    import subprocess
    import sys
    import tempfile

    import safetensors.torch as st_torch

    cfg = ErgoMegakernelConfig(
        vocab_size=512,
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        local_attention_window=8,
        global_attention_every_n_layers=2,
        num_dense_blocks=1,
        first_dense_intermediate_size=512,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_intermediate_size=512,
        quantization="mxfp4",
        aux_layers=(0, 2, 4),
    )
    ckpt = _build_ckpt(cfg, seed=19)
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_json = {
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "local_attention_window": cfg.local_attention_window,
            "global_attention_every_n_layers": cfg.global_attention_every_n_layers,
            "global_attention_scale": cfg.global_attention_scale,
            "num_dense_blocks": cfg.num_dense_blocks,
            "first_dense_intermediate_size": cfg.first_dense_intermediate_size,
            "num_experts": cfg.num_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "shared_intermediate_size": cfg.shared_intermediate_size,
            "rope_theta": cfg.rope_theta,
            "rms_norm_eps": cfg.rms_norm_eps,
            "moe_routed_scaling_factor": cfg.moe_routed_scaling_factor,
            "quantization_config": {"quant_method": "mxfp4"},
        }
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_json, f)
        st_torch.save_file(ckpt, os.path.join(tmpdir, "model.safetensors"))

        script = f"""
import numpy as np, torch
from types import SimpleNamespace
from tests.kernels.test_ergo_megakernel import _run_ergo_stack_cpu
from vllm_torchtpu.kernels.ergo_megakernel import ErgoMegakernelConfig
from vllm_torchtpu.megakernel.adapter import stepping, testing
from vllm_torchtpu.megakernel.adapter.hooks import StepContext
from vllm_torchtpu.megakernel.core.runtime.contract import StepDecision
from vllm_torchtpu.models.ergo.megakernel.adapter import ErgoMonoProgram
from tests.models.ergo.test_ergo_megakernel_serving import _build_ckpt, _to_hf_config

cfg = ErgoMegakernelConfig(
    vocab_size=512, hidden_size=512, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, head_dim=128,
    local_attention_window=8, global_attention_every_n_layers=2,
    num_dense_blocks=1, first_dense_intermediate_size=512,
    num_experts=8, num_experts_per_tok=2, moe_intermediate_size=128,
    shared_intermediate_size=512, quantization="mxfp4", aux_layers=(0, 2, 4),
)
ckpt = _build_ckpt(cfg, seed=19)
toks = [10, 20, 30, 40]
[(ref_streams, _)] = _run_ergo_stack_cpu(cfg, ckpt, [toks])
fnorm_w = ckpt["norm.weight"].float().numpy()
last_s = ref_streams[-1]
mean_sq = np.mean(last_s * last_s, axis=-1, keepdims=True)
rms = last_s / np.sqrt(mean_sq + cfg.rms_norm_eps)
ref_hid = (
    torch.from_numpy((rms * fnorm_w).astype(np.float32))
    .to(torch.bfloat16).float().numpy()
)

hf_cfg = _to_hf_config(cfg)
layers = []
kv_pools = [
    torch.zeros((16, 8, 2, 4, cfg.head_dim), dtype=torch.float8_e4m3fn)
    for _ in range(cfg.num_hidden_layers)
]
for li in range(cfg.num_hidden_layers):
    attn = SimpleNamespace(
        layer_name=f"l{{li}}", _k_scale_float=1.0, _v_scale_float=1.0,
        _q_scale_float=1.0, kv_cache=[kv_pools[li]],
    )
    layers.append(SimpleNamespace(attention=SimpleNamespace(attn=attn)))
model = SimpleNamespace(
    model=SimpleNamespace(
        embed_tokens=object(),
        norm=object(),
        layers=layers,
        aux_hidden_state_layers=(0, 2, 4),
    )
)
runner = testing.fake_runner(
    model=model, hf_config=hf_cfg, tp_size=2, dp_size=2, block_size=8,
    kv_cache_dtype="fp8", enable_expert_parallel=True,
    req_block_pairs=((4, 4),),
)
view = SimpleNamespace(
    _runner=runner, vllm_config=runner.vllm_config, model=model,
    device=runner.device, tp_size=2, tp_rank=0, cache_block_size=8,
    max_pages_per_seq=4, token_paddings=(8, 16),
)
prog = ErgoMonoProgram(
    view, cfg, t_tok=4, max_reqs_buckets=(1, 2), page_size=8, hier=None,
    rsag=False, comm_mode="flat", k_tile=128, n_tile=128,
    expert_n_tile=None, expert_buffer_count=None,
    weights_dir={tmpdir!r}, from_model=False, layout="dp4",
    dp_size=2, dp_rank=0, ep_rank=0,
)
mesh = prog.build_mesh(view)
assert mesh.shape == {{"dp": 2, "tp": 2}}
prog.load(mesh)
facts = prog.bind(view)
assert facts["num_kv_blocks"] == 16
steps = {{b.key: prog.build(b) for b in prog.buckets((8, 16))}}
bt_swa = torch.tensor([[2, 5, 0, 0]], dtype=torch.int32)
bt_gl = torch.tensor([[4, 7, 0, 0]], dtype=torch.int32)
md = {{
    "l0": SimpleNamespace(block_tables=bt_swa),
    "l1": SimpleNamespace(block_tables=bt_gl),
    "l2": SimpleNamespace(block_tables=bt_swa),
    "l3": SimpleNamespace(block_tables=bt_gl),
}}
runner.input_batch = SimpleNamespace(
    num_computed_tokens_cpu=np.array([0], dtype=np.int32),
    num_prompt_tokens=np.array([0], dtype=np.int32),
)
runner.query_start_loc_np = np.array([0, 4], dtype=np.int32)
runner.positions_np = np.array([0, 1, 2, 3], dtype=np.int32)
runner._attn_metadata_builder_ctx = SimpleNamespace(
    num_reqs=1, start_index=0, position_ids_override=None
)
fwd = stepping.ForwardView(md, None, steps, 4, lambda *a: None)
pos_t = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
ctx = StepContext(torch.tensor(toks, dtype=torch.int32), pos_t)
dec = prog.decide(ctx, fwd)
assert dec == StepDecision(True, "mk_t4_b4", 1, 4, 4)
h_out, aux_out = prog.forward(dec, ctx, fwd)
h_np = h_out.float().numpy()
rel_h = float(np.linalg.norm(h_np - ref_hid) / (np.linalg.norm(ref_hid) + 1e-8))
assert rel_h < 0.03, f"dp4 e2e hid rel={{rel_h:.5f}}"
for ai, lidx in enumerate(cfg.aux_layers):
    a_np = aux_out[ai].float().numpy()
    r_np = ref_streams[lidx]
    rel_a = float(np.linalg.norm(a_np - r_np) / (np.linalg.norm(r_np) + 1e-8))
    assert rel_a < 0.03, f"dp4 e2e aux l={{lidx}} rel={{rel_a:.5f}}"
for li, kv_p in enumerate(kv_pools):
    assert torch.equal(kv_p[8:], torch.zeros_like(kv_p[8:]))
    exp_pg = 2 if cfg.is_local_layer(li) else 4
    assert bool(torch.any(kv_p[exp_pg, :4] != 0))
print("DP4_CPU_E2E_OK")
"""
        env = dict(
            os.environ,
            JAX_PLATFORMS="cpu",
            XLA_FLAGS="--xla_force_host_platform_device_count=4",
        )
        res = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert res.returncode == 0, res.stdout[-1500:] + res.stderr[-2500:]
        assert "DP4_CPU_E2E_OK" in res.stdout


def test_has_safetensors_dir_and_runai_streamer_decline(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_has_safetensors_dir` requires actual shard files and declines
    with an `options.weights_dir` hint when shards are missing under
    `runai_streamer`."""
    from vllm_torchtpu.models.ergo.megakernel import adapter as ergo_adapter_mod

    monkeypatch.setattr(agreement_mod, "_tp_cpu_group", lambda: None)

    assert not ergo_adapter_mod._has_safetensors_dir(None)
    assert not ergo_adapter_mod._has_safetensors_dir(tmp_path / "missing")

    # Index-only directory (as cached by runai_streamer) -> False.
    idx_only = tmp_path / "streamer_cache"
    idx_only.mkdir()
    index_payload = {
        "metadata": {},
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "lm_head.weight": "model-00002-of-00002.safetensors",
        },
    }
    (idx_only / "model.safetensors.index.json").write_text(
        json.dumps(index_payload), encoding="utf-8"
    )
    assert not ergo_adapter_mod._has_safetensors_dir(idx_only)

    # Partial shards -> still False until all referenced shards exist.
    (idx_only / "model-00001-of-00002.safetensors").write_bytes(b"")
    assert not ergo_adapter_mod._has_safetensors_dir(idx_only)
    (idx_only / "model-00002-of-00002.safetensors").write_bytes(b"")
    assert ergo_adapter_mod._has_safetensors_dir(idx_only)

    # Invalid index JSON -> False.
    bad_idx = tmp_path / "bad_idx"
    bad_idx.mkdir()
    (bad_idx / "model.safetensors.index.json").write_text("{not-json", encoding="utf-8")
    assert not ergo_adapter_mod._has_safetensors_dir(bad_idx)

    # Single-file safetensors -> True (populate real checkpoint so load() works).
    import safetensors.torch as st_torch

    cfg = _tiny_serving_cfg()
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    st_torch.save_file(_build_ckpt(cfg, seed=19), str(single_dir / "model.safetensors"))
    assert ergo_adapter_mod._has_safetensors_dir(single_dir)

    # Serving startup with a loaded backbone under load_format='runai_streamer'
    # and an index-only directory declines clearly naming `options.weights_dir`.
    idx_only_2 = tmp_path / "idx_only_2"
    idx_only_2.mkdir()
    (idx_only_2 / "model.safetensors.index.json").write_text(
        json.dumps(index_payload), encoding="utf-8"
    )
    hf_cfg = _to_hf_config(cfg)
    backbone_stub = SimpleNamespace(
        model=SimpleNamespace(
            embed_tokens=object(),
            norm=object(),
            layers=[object() for _ in range(cfg.num_hidden_layers)],
            aux_hidden_state_layers=cfg.aux_layers,
        )
    )
    monkeypatch.setattr(
        ergo_mk_mod,
        "SPEC",
        dataclasses.replace(
            ergo_mk_mod.SPEC,
            tp_sizes=(1,),
            requires={**ergo_mk_mod.SPEC.requires, "block_size": "8"},
        ),
    )
    runner = testing.fake_runner(
        model=backbone_stub,
        hf_config=hf_cfg,
        tp_size=1,
        block_size=8,
        kv_cache_dtype="fp8",
        enable_expert_parallel=True,
        enable_prefix_caching=True,
    )
    runner.vllm_config.model_config.model = str(idx_only_2)
    runner.vllm_config.model_config.quantization = cfg.quantization
    runner.vllm_config.load_config = SimpleNamespace(load_format="runai_streamer")
    monkeypatch.setenv("VLLM_TPU_MEGAKERNEL", '{"plugin":"ergo"}')
    drv_decl = driver_mod.ProgramDriver.maybe_create(runner)
    assert isinstance(drv_decl, driver_mod.DeclinedDriver)
    assert drv_decl.decline.code == "ergo_weights_unavailable"
    assert "options.weights_dir" in drv_decl.decline.message
    assert "runai_streamer" in drv_decl.decline.message

    # Passing a real shard dir via `options.weights_dir` succeeds via JSON config.
    monkeypatch.setenv(
        "VLLM_TPU_MEGAKERNEL",
        json.dumps({"plugin": "ergo", "options": {"weights_dir": str(single_dir)}}),
    )
    drv_ok = driver_mod.ProgramDriver.maybe_create(runner)
    assert isinstance(drv_ok, driver_mod.ProgramDriver)
    assert drv_ok.program._weights_dir == str(single_dir)
    assert drv_ok.program._from_model is False

    # Simulated TPU device with missing shards (even load_format='auto') declines too.
    tpu_cfg = dataclasses.replace(
        cfg,
        vocab_size=1024,
        num_attention_heads=64,
        num_key_value_heads=8,
        num_experts=32,
        first_dense_intermediate_size=1024,
        shared_intermediate_size=1024,
    )
    tpu_hf = _to_hf_config(tpu_cfg)
    tpu_view = SimpleNamespace(
        _runner=SimpleNamespace(),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=tpu_hf,
                model=str(idx_only_2),
                quantization=cfg.quantization,
            ),
            parallel_config=SimpleNamespace(data_parallel_size=4),
            load_config=SimpleNamespace(load_format="auto"),
        ),
        model=backbone_stub,
        device=SimpleNamespace(type="tpu"),
        hf_config=tpu_hf,
        tp_size=8,
        tp_rank=0,
    )
    decl_tpu = ergo_adapter_mod.create_dp4(tpu_view, {"page_size": 8})
    assert isinstance(decl_tpu, ergo_adapter_mod.Decline)
    assert decl_tpu.code == "ergo_weights_unavailable"
    assert "options.weights_dir" in decl_tpu.message
    prog_tpu = ergo_adapter_mod.create_dp4(
        tpu_view, {"page_size": 8, "weights_dir": str(idx_only)}
    )
    assert isinstance(prog_tpu, ergo_adapter_mod.ErgoMonoProgram)
    assert prog_tpu._weights_dir == str(idx_only)


class _FakeDevTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor, fake_dev: Any) -> _FakeDevTensor:
        out = torch.Tensor._make_subclass(cls, data)
        out._fake_dev = fake_dev
        return out

    @property  # type: ignore[override]
    def device(self) -> Any:
        return self._fake_dev


def test_bind_normalizes_device_index_none_to_zero() -> None:
    """Verify `bind()` normalizes `device.index=None` to `0` (`tpu` vs `tpu:0`)
    while still rejecting mismatched device indices or types."""
    from vllm_torchtpu.megakernel.core.runtime.contract import LayoutDecline
    from vllm_torchtpu.models.ergo.megakernel import adapter as ergo_adapter_mod

    assert ergo_adapter_mod._normalize_device(torch.device("cpu")) == ("cpu", 0)
    assert ergo_adapter_mod._normalize_device(torch.device("cpu:0")) == ("cpu", 0)
    assert ergo_adapter_mod._normalize_device(
        SimpleNamespace(type="tpu", index=None)
    ) == ("tpu", 0)
    assert ergo_adapter_mod._normalize_device(SimpleNamespace(type="tpu", index=0)) == (
        "tpu",
        0,
    )
    assert ergo_adapter_mod._normalize_device(SimpleNamespace(type="tpu", index=1)) == (
        "tpu",
        1,
    )

    cfg = _tiny_serving_cfg()
    tpu_dev_none = SimpleNamespace(type="tpu", index=None)
    tpu_dev_zero = SimpleNamespace(type="tpu", index=0)
    tpu_dev_one = SimpleNamespace(type="tpu", index=1)

    def _make_bind_view(view_dev: Any, kv_devs: list[Any]) -> Any:
        layers = []
        for li, kv_d in enumerate(kv_devs):
            raw_kv = torch.zeros(
                (4, _PAGE_SIZE, 1, 4, cfg.head_dim), dtype=torch.float8_e4m3fn
            )
            kv = _FakeDevTensor(raw_kv, kv_d)
            attn = SimpleNamespace(layer_name=f"l{li}", kv_cache=[kv])
            layers.append(SimpleNamespace(attention=SimpleNamespace(attn=attn)))
        model = SimpleNamespace(
            model=SimpleNamespace(
                embed_tokens=object(),
                norm=object(),
                layers=layers,
                aux_hidden_state_layers=cfg.aux_layers,
            )
        )
        return SimpleNamespace(
            _runner=SimpleNamespace(_kv_cache_bundle=None),
            vllm_config=SimpleNamespace(
                compilation_config=SimpleNamespace(static_forward_context={})
            ),
            model=model,
            device=view_dev,
            tp_size=1,
            tp_rank=0,
            cache_block_size=_PAGE_SIZE,
            max_pages_per_seq=4,
            token_paddings=(8, 16),
        )

    # Form 1: runner device `tpu` (index=None), KV device `tpu:0` (index=0) -> passes.
    view_a = _make_bind_view(
        tpu_dev_none, [tpu_dev_zero for _ in range(cfg.num_hidden_layers)]
    )
    prog_a = ergo_adapter_mod.ErgoMonoProgram(
        view_a,
        cfg,
        t_tok=4,
        max_reqs_buckets=(1, 4),
        page_size=_PAGE_SIZE,
        hier=None,
        rsag=False,
        comm_mode="auto",
        k_tile=128,
        n_tile=128,
        expert_n_tile=None,
        expert_buffer_count=None,
        weights_dir=None,
        from_model=True,
    )
    facts_a = prog_a.bind(view_a)
    assert facts_a["num_kv_pools"] == cfg.num_hidden_layers

    # Form 2: runner device `tpu:0` (index=0), KV device `tpu` (index=None) -> passes.
    view_b = _make_bind_view(
        tpu_dev_zero, [tpu_dev_none for _ in range(cfg.num_hidden_layers)]
    )
    facts_b = prog_a.bind(view_b)
    assert facts_b["num_kv_pools"] == cfg.num_hidden_layers

    # Real mismatch: `tpu:1` vs `tpu` still declines with `cache_layout_incompatible`.
    view_bad = _make_bind_view(
        tpu_dev_none, [tpu_dev_one for _ in range(cfg.num_hidden_layers)]
    )
    with pytest.raises(LayoutDecline) as exc_info:
        prog_a.bind(view_bad)
    assert exc_info.value.result.code == "cache_layout_incompatible"


def test_bind_hma_multi_group_mapping_and_unassigned_layer_decline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`bind()` maps dense per-group HMA splits cleanly (ignoring draft groups)
    and fails closed when target layers are missing or duplicated across groups."""
    cfg = _tiny_serving_cfg()
    ckpt = _build_ckpt(cfg, seed=41)
    stack, lm, vllm_cfg, _kv_list, layer_names = _setup_ergo_model(cfg, ckpt)
    with stack:
        monkeypatch.setattr(agreement_mod, "_tp_cpu_group", lambda: None)
        monkeypatch.setattr(stepping, "get_forward_context", lambda: _ACTIVE_FWD)
        monkeypatch.setattr(
            ergo_mk_mod,
            "SPEC",
            dataclasses.replace(
                ergo_mk_mod.SPEC,
                tp_sizes=(1,),
                requires={**ergo_mk_mod.SPEC.requires, "block_size": str(_PAGE_SIZE)},
            ),
        )
        swa_all = [n for li, n in enumerate(layer_names) if cfg.is_local_layer(li)]
        gl_all = [n for li, n in enumerate(layer_names) if not cfg.is_local_layer(li)]

        # Missing target layer or duplicate target layer fails closed at bind().
        for bad_groups in (
            [
                SimpleNamespace(layer_names=[swa_all[0]]),
                SimpleNamespace(layer_names=gl_all),
            ],
            [
                SimpleNamespace(layer_names=swa_all),
                SimpleNamespace(layer_names=[swa_all[0], *gl_all]),
            ],
        ):
            runner_bad = _make_serving_runner(lm, vllm_cfg, cfg)
            runner_bad.kv_cache_config = SimpleNamespace(kv_cache_groups=bad_groups)
            drv_bad = driver_mod.ProgramDriver.maybe_create(runner_bad)
            assert isinstance(drv_bad, driver_mod.ProgramDriver)
            runner_bad._megakernel = drv_bad
            drv_bad.bind_and_warmup(runner_bad)
            assert isinstance(runner_bad._megakernel, driver_mod.DeclinedDriver)
            assert runner_bad._megakernel.decline.code == "cache_layout_incompatible"

        # Multi-group HMA split (with extra draft group) and 1 uniform group bind.
        split_groups = [
            SimpleNamespace(layer_names=[swa_all[0]]),
            SimpleNamespace(layer_names=[gl_all[0]]),
            SimpleNamespace(layer_names=swa_all[1:]),
            SimpleNamespace(layer_names=gl_all[1:]),
            SimpleNamespace(layer_names=["draft.layers.0.attention.attn"]),
        ]
        runner_split = _make_serving_runner(lm, vllm_cfg, cfg)
        runner_split.kv_cache_config = SimpleNamespace(kv_cache_groups=split_groups)
        drv_split = _bind_driver(runner_split, monkeypatch)
        assert drv_split._bound
        assert drv_split.pool_layout_facts["num_pt_groups"] == len(layer_names)
        assert drv_split.pool_layout_facts["layer_pt_group"] == (0, 1, 2, 3)

        runner_uni = _make_serving_runner(lm, vllm_cfg, cfg)
        runner_uni.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=list(layer_names))]
        )
        drv_uni = _bind_driver(runner_uni, monkeypatch)
        assert drv_uni._bound
        assert drv_uni.pool_layout_facts["num_pt_groups"] == 1
        assert drv_uni.pool_layout_facts["layer_pt_group"] == (0, 0, 0, 0)


@torch.no_grad()
def test_hma_multi_group_shared_pool_serving_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end stock-prefill -> kernel-decode parity when HMA splits SWA
    layers across independent groups sharing one backing KV pool with distinct
    per-group `block_tables` and mixed widths."""
    cfg = _tiny_serving_cfg()
    ckpt = _build_ckpt(cfg, seed=53)
    stack, lm, vllm_cfg, kv_list, layer_names = _setup_ergo_model(cfg, ckpt)
    with stack:
        # Share ONE backing KV pool across all 4 layers (mirroring HMA pool sharing)
        # with enough disjoint physical pages for 3 KV groups.
        shared_pool = torch.zeros(
            (12, _PAGE_SIZE, 1, 4, cfg.head_dim), dtype=torch.float8_e4m3fn
        )
        for layer in lm.model.layers:
            layer.attention.attn.kv_cache = [shared_pool]
        kv_list[:] = [shared_pool]

        swa_all = [n for li, n in enumerate(layer_names) if cfg.is_local_layer(li)]
        gl_all = [n for li, n in enumerate(layer_names) if not cfg.is_local_layer(li)]
        runner = _make_serving_runner(lm, vllm_cfg, cfg)
        runner.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=[swa_all[0]]),
                SimpleNamespace(layer_names=[swa_all[1]]),
                SimpleNamespace(layer_names=gl_all),
                SimpleNamespace(layer_names=["draft.attn"]),
            ]
        )
        drv = _bind_driver(runner, monkeypatch)
        assert drv.pool_layout_facts["num_pt_groups"] == 3
        assert drv.pool_layout_facts["num_kv_pools"] == 1

        # Group 0 (l0 SWA): pages [1, 2] (width 2)
        # Group 1 (l2 SWA): pages [5, 6] (width 2)
        # Group 2 (l1, l3 GL): pages [3, 4, 0, 0] (width 4 — mixed width check!)
        bt_swa_g0 = torch.tensor([[1, 2]], dtype=torch.int32)
        bt_swa_g1 = torch.tensor([[5, 6]], dtype=torch.int32)
        bt_gl_g2 = torch.tensor([[3, 4, 0, 0]], dtype=torch.int32)

        def _hma_step_md(q_lens: list[int], pos: list[int]) -> dict[str, Any]:
            return _make_step_md(
                cfg,
                layer_names,
                q_lens,
                pos,
                bt_swa_g0,
                bt_gl_g2,
                per_layer_bt={swa_all[1]: bt_swa_g1},
            )

        # 1. Stock prefill 5 tokens.
        _ACTIVE_FWD.attn_metadata = _hma_step_md([5], list(range(5)))
        runner.input_batch.num_computed_tokens_cpu[0] = 0
        runner.input_batch.num_prompt_tokens[0] = 5
        runner.query_start_loc_np[:2] = [0, 5]
        runner.positions_np[:5] = list(range(5))
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=1, start_index=0, position_ids_override=None
        )
        lm(
            torch.tensor([12, 45, 78, 199, 3], dtype=torch.long),
            torch.arange(5, dtype=torch.int32),
        )
        kv_prefill = shared_pool.clone()

        # 2. Stock reference decode for pos=5..6 (note page 0 holds pos=0..4,
        # pos=5..6 write slots 5, 6 of physical pages 1 (l0), 5 (l2), 3 (gl)).
        next_toks = [210, 88]
        refs: list[tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]] = []
        for step_i, tok in enumerate(next_toks):
            p = 5 + step_i
            _ACTIVE_FWD.attn_metadata = _hma_step_md([1], [p])
            h_ref, aux_ref = lm(
                torch.tensor([tok], dtype=torch.long),
                torch.tensor([p], dtype=torch.int32),
            )
            refs.append(
                (h_ref.clone(), [a.clone() for a in aux_ref], lm.compute_logits(h_ref))
            )

        shared_pool.copy_(kv_prefill)
        pool_ptr = shared_pool.data_ptr()

        # 3. Kernel decode on the exact same shared pool & disjoint per-group tables.
        runner.input_batch.num_computed_tokens_cpu[0] = 5
        for step_i, tok in enumerate(next_toks):
            p = 5 + step_i
            _ACTIVE_FWD.attn_metadata = _hma_step_md([1], [p])
            runner.query_start_loc_np[:2] = [0, 1]
            runner.positions_np[0] = p
            hit, out = drv.try_forward(
                runner,
                StepContext(
                    torch.tensor([tok], dtype=torch.int32),
                    torch.tensor([p], dtype=torch.int32),
                ),
            )
            assert hit
            assert shared_pool.data_ptr() == pool_ptr
            mk_h, mk_aux = out
            ref_h, ref_aux, ref_lg = refs[step_i]
            rel_h = float(
                torch.norm(mk_h.float() - ref_h.float())
                / (torch.norm(ref_h.float()) + 1e-8)
            )
            assert rel_h < 0.03, f"hma pos={p} hidden rel={rel_h:.5f}"
            for ai, (ma, ra) in enumerate(zip(mk_aux, ref_aux, strict=True)):
                rel_a = float(
                    torch.norm(ma.float() - ra.float())
                    / (torch.norm(ra.float()) + 1e-8)
                )
                assert rel_a < 0.03, f"hma pos={p} aux[{ai}] rel={rel_a:.5f}"
            mk_lg = lm.compute_logits(mk_h)
            assert int(torch.argmax(mk_lg[0])) == int(torch.argmax(ref_lg[0]))

        # Unused page 0 must remain untouched while group pages 1, 3, 5 were updated.
        assert torch.equal(shared_pool[0], torch.zeros_like(shared_pool[0]))
        for pg in (1, 3, 5):
            assert bool(torch.any(shared_pool[pg, 5:7] != 0))

        # 4. Intra-group disagreement (gl_all[1] mismatched) still fails closed.
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg,
            layer_names,
            [1],
            [7],
            bt_swa_g0,
            bt_gl_g2,
            per_layer_bt={
                swa_all[1]: bt_swa_g1,
                gl_all[1]: torch.tensor([[9, 10, 0, 0]], dtype=torch.int32),
            },
        )
        runner.query_start_loc_np[:2] = [0, 1]
        runner.positions_np[0] = 7
        hit_bad, _ = drv.try_forward(
            runner,
            StepContext(
                torch.tensor([17], dtype=torch.int32),
                torch.tensor([7], dtype=torch.int32),
            ),
        )
        assert not hit_bad
        assert drv.step_mix_tracker.counts.get("stock_multi_kv_group", 0) == 1


@torch.no_grad()
def test_decide_declines_when_block_tables_differ_across_same_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`decide()` fails closed with `stock_multi_kv_group` if layers of a type
    do not share the same block table (both distinct values and distinct
    non-CPU backing tensors)."""
    from vllm_torchtpu.models.ergo.megakernel import adapter as ergo_adapter_mod

    cfg = _tiny_serving_cfg()
    ckpt = _build_ckpt(cfg, seed=43)
    stack, lm, vllm_cfg, _kv_list, layer_names = _setup_ergo_model(cfg, ckpt)
    with stack:
        runner = _make_serving_runner(lm, vllm_cfg, cfg)
        drv = _bind_driver(runner, monkeypatch)

        bt_swa_l0 = torch.tensor([[2, 5, 0, 0]], dtype=torch.int32)
        bt_swa_l2 = torch.tensor([[8, 9, 0, 0]], dtype=torch.int32)
        bt_gl = torch.tensor([[4, 7, 0, 0]], dtype=torch.int32)

        runner.input_batch.num_computed_tokens_cpu[0] = 5
        runner.input_batch.num_prompt_tokens[0] = 5
        runner.query_start_loc_np[:2] = [0, 1]
        runner.positions_np[0] = 5
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=1, start_index=0, position_ids_override=None
        )
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg,
            layer_names,
            [1],
            [5],
            bt_swa_l0,
            bt_gl,
            per_layer_bt={layer_names[2]: bt_swa_l2},
        )
        hit, out = drv.try_forward(
            runner,
            StepContext(
                torch.tensor([210], dtype=torch.int32),
                torch.tensor([5], dtype=torch.int32),
            ),
        )
        assert not hit
        assert out is None
        assert drv.step_mix_tracker.counts.get("stock_multi_kv_group", 0) == 1

        # Distinct non-CPU backing tensors decline without calling torch.equal,
        # while views sharing (data_ptr, shape, storage_offset) succeed.
        fake_tpu = SimpleNamespace(type="tpu", index=0)
        bt_a = _FakeDevTensor(bt_swa_l0.clone(), fake_tpu)
        bt_b = _FakeDevTensor(bt_swa_l0.clone(), fake_tpu)
        md: dict[str, Any] = {
            layer_names[0]: SimpleNamespace(block_tables=bt_a),
            layer_names[1]: SimpleNamespace(block_tables=bt_b),
        }
        resolved, reason = ergo_adapter_mod._uniform_block_table_2d(
            md, (layer_names[0], layer_names[1]), 1
        )
        assert resolved is None
        assert reason == "stock_multi_kv_group"

        bt_same_storage = _FakeDevTensor(bt_a.as_subclass(torch.Tensor), fake_tpu)
        md[layer_names[1]] = SimpleNamespace(block_tables=bt_same_storage)
        resolved_ok, reason_ok = ergo_adapter_mod._uniform_block_table_2d(
            md, (layer_names[0], layer_names[1]), 1
        )
        assert reason_ok is None
        assert resolved_ok is bt_a

        # Bucketed packer keeps all `min(r, max_reqs)` rows even when `num_reqs=1`
        # (avoiding per-num_reqs eager recompiles on TPU), and handles mixed widths.
        bt_bucket_0 = torch.arange(16, dtype=torch.int32).reshape(4, 4)
        bt_bucket_1 = torch.arange(100, 108, dtype=torch.int32).reshape(4, 2)
        packed_same = ergo_adapter_mod._format_group_block_tables(
            {
                "g0": SimpleNamespace(block_tables=bt_bucket_0),
                "g1": SimpleNamespace(block_tables=bt_bucket_0 + 1),
            },
            ("g0", "g1"),
            4,
            4,
            torch.device("cpu"),
            num_reqs=1,
        )
        assert packed_same.shape == (8, 4)
        assert torch.equal(packed_same[:4], bt_bucket_0)
        assert torch.equal(packed_same[4:], bt_bucket_0 + 1)

        packed_mixed = ergo_adapter_mod._format_group_block_tables(
            {
                "g0": SimpleNamespace(block_tables=bt_bucket_0),
                "g1": SimpleNamespace(block_tables=bt_bucket_1),
            },
            ("g0", "g1"),
            4,
            4,
            torch.device("cpu"),
            num_reqs=1,
        )
        assert packed_mixed.shape == (8, 4)
        assert torch.equal(packed_mixed[:4], bt_bucket_0)
        assert torch.equal(packed_mixed[4:, :2], bt_bucket_1)
        assert torch.equal(packed_mixed[4:, 2:], torch.zeros((4, 2), dtype=torch.int32))


def test_ergo_adapter_auto_t_and_vmem_safe_dp4_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adapter derives T=K+1 for K in {4, 5} and picks VMEM-safe dp4 buckets
    keeping mr in {8, 16, 32} unless explicitly overridden."""
    from vllm_torchtpu.megakernel.adapter.plugin import RunnerView
    from vllm_torchtpu.megakernel.core.ops import round_up
    from vllm_torchtpu.models.ergo.megakernel import adapter as ergo_adapter_mod

    cfg = ErgoMegakernelConfig(
        vocab_size=4096,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=128,
        local_attention_window=8,
        global_attention_every_n_layers=2,
        num_dense_blocks=1,
        first_dense_intermediate_size=4096,
        num_experts=32,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_intermediate_size=4096,
        quantization="mxfp4",
    )
    hf_cfg = _to_hf_config(cfg)
    monkeypatch.setattr(ergo_adapter_mod, "_has_safetensors_dir", lambda _p: True)

    def _view(
        spec_tok: int, *, tp_size: int = 8, dp_size: int = 4, block_size: int = 128
    ) -> RunnerView:
        runner = testing.fake_runner(
            hf_config=hf_cfg,
            tp_size=tp_size,
            dp_size=dp_size,
            block_size=block_size,
            kv_cache_dtype="fp8",
            enable_expert_parallel=True,
            enable_prefix_caching=True,
            speculative_tokens=spec_tok,
        )
        return RunnerView(runner, tp_rank=0)

    # Default dp4 ladder for K=0, 3, 4, 5, 6.
    for spec_tok, exp_t, exp_buckets in [
        (0, 4, (1, 4, 8)),
        (3, 4, (1, 4, 8)),
        (4, 5, (1, 3, 8)),
        (5, 6, (1, 2, 5, 6)),
        (6, 4, (1, 4, 8)),
    ]:
        prog = ergo_adapter_mod.create_dp4(_view(spec_tok), {})
        assert isinstance(prog, ergo_adapter_mod.ErgoMonoProgram)
        assert prog._t_tok == exp_t
        assert prog._max_reqs_buckets == exp_buckets
        assert all(round_up(r * exp_t, 8) in (8, 16, 32, 40) for r in exp_buckets)

    # K=5 (T=6) keeps mr=32 (max_reqs=5) for c=16 skew and mr=40 (max_reqs=6) for c=24.
    prog_dp6 = ergo_adapter_mod.create_dp4(_view(5), {})
    assert isinstance(prog_dp6, ergo_adapter_mod.ErgoMonoProgram)
    assert prog_dp6.resolve_dp_bucket_t(SimpleNamespace(_dp_step_max_reqs=5), 4) == 30
    assert prog_dp6.resolve_dp_bucket_t(SimpleNamespace(_dp_step_max_reqs=6), 4) == 36

    # K=4 (T=5) covers full c=32 (8 reqs/DP rank) with mr=40 and skips mr=24.
    prog_dp5 = ergo_adapter_mod.create_dp4(_view(4), {})
    assert isinstance(prog_dp5, ergo_adapter_mod.ErgoMonoProgram)
    assert [(b.B, b.T) for b in prog_dp5.buckets((8, 16, 32, 64))] == [
        (5, 5),
        (15, 5),
        (40, 5),
    ]
    assert prog_dp5.resolve_dp_bucket_t(SimpleNamespace(_dp_step_max_reqs=8), 8) == 40
    assert prog_dp5.resolve_dp_bucket_t(SimpleNamespace(_dp_step_max_reqs=8), 1) == 40
    assert prog_dp5.resolve_dp_bucket_t(SimpleNamespace(_dp_step_max_reqs=9), 1) is None

    # TP layout keeps (1, 4) while adapting T=K+1 for K=4, 5.
    prog_tp5 = ergo_adapter_mod.create(_view(4, tp_size=32, dp_size=1), {})
    assert isinstance(prog_tp5, ergo_adapter_mod.ErgoMonoProgram)
    assert prog_tp5._t_tok == 5
    assert prog_tp5._max_reqs_buckets == (1, 4)

    # Explicit options override cleanly; server block_size=512 sets page_size=512.
    prog_ov = ergo_adapter_mod.create_dp4(_view(3), {"T": 6, "max_reqs": "1,5"})
    assert isinstance(prog_ov, ergo_adapter_mod.ErgoMonoProgram)
    assert prog_ov._t_tok == 6
    assert prog_ov._max_reqs_buckets == (1, 5)
    prog_512 = ergo_adapter_mod.create_dp4(_view(3, block_size=512), {})
    assert isinstance(prog_512, ergo_adapter_mod.ErgoMonoProgram)
    assert prog_512._page_size == 512


@pytest.mark.parametrize("verify_t", [5, 6])
@torch.no_grad()
def test_ergo_serving_verify_t5_and_t6_cpu_parity(
    monkeypatch: pytest.MonkeyPatch,
    verify_t: int,
) -> None:
    """ErgoMonoProgram handles T=5 (K=4) and T=6 (K=5) verify forwards with
    numerical/argmax parity against stock ErgoForCausalLM on CPU interpret."""
    cfg = _tiny_serving_cfg()
    ckpt = _build_ckpt(cfg, seed=53 + verify_t)
    stack, lm, vllm_cfg, kv_list, layer_names = _setup_ergo_model(cfg, ckpt)
    with stack:
        runner = _make_serving_runner(lm, vllm_cfg, cfg)
        runner.speculative_config = SimpleNamespace(num_speculative_tokens=verify_t - 1)
        runner.vllm_config.speculative_config = runner.speculative_config
        runner.vllm_config.additional_config["megakernel"]["options"] = {
            "buckets": (1,),
            "page_size": _PAGE_SIZE,
            "k_tile": 128,
            "n_tile": 128,
            "from_model": True,
        }
        drv = _bind_driver(runner, monkeypatch)

        bt_swa = torch.tensor([[1, 2, 0, 0]], dtype=torch.int32)
        bt_gl = torch.tensor([[3, 4, 0, 0]], dtype=torch.int32)
        # Prefill 3 context tokens.
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg, layer_names, [3], [0, 1, 2], bt_swa, bt_gl
        )
        lm(
            torch.tensor([11, 22, 33], dtype=torch.long),
            torch.arange(3, dtype=torch.int32),
        )
        kv_backup = [kv.clone() for kv in kv_list]

        # Stock reference verify forward of length T=verify_t at positions [3 .. 3+T-1].
        verify_toks = [40 + i for i in range(verify_t)]
        verify_pos = [3 + i for i in range(verify_t)]
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg, layer_names, [verify_t], verify_pos, bt_swa, bt_gl
        )
        ref_h, ref_aux = lm(
            torch.tensor(verify_toks, dtype=torch.long),
            torch.tensor(verify_pos, dtype=torch.int32),
        )
        ref_lg = lm.compute_logits(ref_h)

        for kv, bkp in zip(kv_list, kv_backup, strict=True):
            kv.copy_(bkp)

        runner.input_batch.num_computed_tokens_cpu[0] = 3
        runner.input_batch.num_prompt_tokens[0] = 3
        runner.query_start_loc_np[:2] = [0, verify_t]
        runner.positions_np[:verify_t] = verify_pos
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=1, start_index=0, position_ids_override=None
        )
        pad_len = max(8, verify_t)
        tok_in = torch.tensor(
            verify_toks + [0] * (pad_len - verify_t), dtype=torch.int32
        )
        pos_in = torch.tensor(
            verify_pos + [0] * (pad_len - verify_t), dtype=torch.int32
        )
        hit, out = drv.try_forward(runner, StepContext(tok_in, pos_in))
        assert hit
        mk_h, mk_aux = out
        rel_h = float(
            torch.norm(mk_h[:verify_t].float() - ref_h.float())
            / (torch.norm(ref_h.float()) + 1e-8)
        )
        assert rel_h < 0.03, f"T={verify_t} hidden rel={rel_h:.5f}"
        for ai, (ma, ra) in enumerate(zip(mk_aux, ref_aux, strict=True)):
            rel_a = float(
                torch.norm(ma[:verify_t].float() - ra.float())
                / (torch.norm(ra.float()) + 1e-8)
            )
            assert rel_a < 0.03, f"T={verify_t} aux[{ai}] rel={rel_a:.5f}"
        mk_lg = lm.compute_logits(mk_h[:verify_t])
        assert torch.equal(torch.argmax(mk_lg, dim=-1), torch.argmax(ref_lg, dim=-1))

        # q_len > T cleanly falls back to stock.
        runner.query_start_loc_np[:2] = [0, verify_t + 1]
        assert not drv.try_forward(runner, StepContext(tok_in, pos_in))[0]


def test_format_swa_group_block_tables_ring_gather_edges() -> None:
    """Verify `_format_swa_group_block_tables` gathers exact modulo slots across
    long-context wraparound (`155K`), partial batches (`r_use < max_reqs`), and
    narrow block tables (`c < max_swa_pages`)."""
    from vllm_torchtpu.models.ergo.megakernel import adapter as ergo_adapter_mod

    dev = torch.device("cpu")
    # Simulate 155K context (start_pg=1206, W=8, c=1213, r_use=2 < max_reqs=4).
    c_wide = 1213
    bt_wide = torch.arange(2 * c_wide, dtype=torch.int32).reshape(2, c_wide) + 100
    attn_md = {
        "swa_g0": SimpleNamespace(block_tables=bt_wide),
    }
    p0_vec = torch.tensor([155_000, 10, 0, 0], dtype=torch.int32)
    pt_swa = ergo_adapter_mod._format_swa_group_block_tables(
        attn_md,
        ("swa_g0",),
        max_reqs=4,
        max_swa_pages=8,
        max_gl_pages=c_wide,
        page_size=128,
        swa_window=512,
        p0_vec=p0_vec,
        device=dev,
        num_reqs=2,
    )
    assert pt_swa.shape == (4, 8)
    # Req 0: start_pos = 155000 - 511 = 154489 -> start_pg = 1206.
    # Pages 1206..1211 must reside at `pg % 8`.
    for pg in range(1206, 1212):
        assert int(pt_swa[0, pg % 8]) == int(bt_wide[0, pg])
    # Req 1: p0=10 -> start_pg=0, linear 0..7.
    for pg in range(8):
        assert int(pt_swa[1, pg]) == int(bt_wide[1, pg])
    # Padded idle rows >= r_use are zero.
    assert torch.all(pt_swa[2:] == 0)

    # Narrow bt_2d (c=2 < W=8) clamps safely without out-of-bounds gather.
    bt_narrow = torch.tensor([[11, 22]], dtype=torch.int32)
    pt_narrow = ergo_adapter_mod._format_swa_group_block_tables(
        {"swa_g0": SimpleNamespace(block_tables=bt_narrow)},
        ("swa_g0",),
        max_reqs=2,
        max_swa_pages=8,
        max_gl_pages=8,
        page_size=8,
        swa_window=32,
        p0_vec=torch.tensor([9, 0], dtype=torch.int32),
        device=dev,
        num_reqs=1,
    )
    assert pt_narrow.shape == (2, 8)
    assert int(pt_narrow[0, 0]) == 11 and int(pt_narrow[0, 1]) == 22


@pytest.mark.parametrize("uniform_pt_group", [False, True])
@torch.no_grad()
def test_split_swa_pt_ring_modulo_long_context_cpu_parity(
    monkeypatch: pytest.MonkeyPatch,
    uniform_pt_group: bool,
) -> None:
    """Verify split narrow `pt_swa` + wide `pt_gl` ring-modulo wraparound parity
    past `max_swa_pages * page_size` (10 pages > W=8) for both disjoint HMA
    groups and 1-group uniform KV layouts."""
    from vllm_torchtpu.kernels.ergo_megakernel import swa_page_table_width

    cfg = _tiny_serving_cfg()
    ckpt = _build_ckpt(cfg, seed=71 if not uniform_pt_group else 73)
    # _NUM_BLOCKS=24 gives 24 distinct physical blocks across 12 pages/seq (> W=8).
    stack, lm, vllm_cfg, kv_list, layer_names = _setup_ergo_model(cfg, ckpt)
    with stack:
        runner = _make_serving_runner(lm, vllm_cfg, cfg)
        runner._attention_kernel_shapes = lambda _is_max: (4, 16, _PAGE_SIZE)
        if uniform_pt_group:
            runner.kv_cache_config = SimpleNamespace(
                kv_cache_groups=[SimpleNamespace(layer_names=list(layer_names))]
            )
        else:
            swa_all = [n for li, n in enumerate(layer_names) if cfg.is_local_layer(li)]
            gl_all = [
                n for li, n in enumerate(layer_names) if not cfg.is_local_layer(li)
            ]
            runner.kv_cache_config = SimpleNamespace(
                kv_cache_groups=[
                    SimpleNamespace(layer_names=swa_all),
                    SimpleNamespace(layer_names=gl_all),
                ]
            )
        runner.vllm_config.additional_config["megakernel"]["options"] = {
            "buckets": (1,),
            "page_size": _PAGE_SIZE,
            "k_tile": 128,
            "n_tile": 128,
            "from_model": True,
        }
        drv = _bind_driver(runner, monkeypatch)
        facts = drv.pool_layout_facts
        exp_swa_w = swa_page_table_width(cfg.local_attention_window, 4, _PAGE_SIZE)
        assert exp_swa_w == 4
        assert facts["two_page_tables"] is True
        assert facts["max_swa_pages"] == exp_swa_w
        if uniform_pt_group:
            assert facts["num_pt_groups"] == 1
            assert facts["layer_pt_group"] == (0, 0, 0, 0)

        # Prefill 70 tokens (9 pages > W=8) so pos=70..73 wraps pg=8..9 modulo 8.
        bt_swa = torch.tensor(
            [[19, 3, 17, 5, 15, 7, 13, 9, 11, 21, 1, 23]], dtype=torch.int32
        )
        bt_gl = torch.tensor(
            [[20, 2, 18, 4, 16, 6, 14, 8, 12, 22, 10, 0]], dtype=torch.int32
        )
        if uniform_pt_group:
            bt_gl = bt_swa
        prefill_len = 70
        prefill_toks = [(i * 13 + 7) % cfg.vocab_size for i in range(prefill_len)]
        prefill_pos = list(range(prefill_len))
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg, layer_names, [prefill_len], prefill_pos, bt_swa, bt_gl
        )
        lm(
            torch.tensor(prefill_toks, dtype=torch.long),
            torch.tensor(prefill_pos, dtype=torch.int32),
        )
        kv_backup = [kv.clone() for kv in kv_list]

        # Step across the 72->73 (pg 8->9, modulo 0->1) page boundary with T=4 verify.
        ver_toks = [12, 34, 56, 78]
        ver_pos = [70, 71, 72, 73]
        _ACTIVE_FWD.attn_metadata = _make_step_md(
            cfg, layer_names, [4], ver_pos, bt_swa, bt_gl
        )
        ref_h, ref_aux = lm(
            torch.tensor(ver_toks, dtype=torch.long),
            torch.tensor(ver_pos, dtype=torch.int32),
        )
        ref_lg = lm.compute_logits(ref_h)

        for kv, bkp in zip(kv_list, kv_backup, strict=True):
            kv.copy_(bkp)
        runner.input_batch.num_computed_tokens_cpu[0] = prefill_len
        runner.input_batch.num_prompt_tokens[0] = prefill_len
        runner.query_start_loc_np[:2] = [0, 4]
        runner.positions_np[:4] = ver_pos
        runner._attn_metadata_builder_ctx = SimpleNamespace(
            num_reqs=1, start_index=0, position_ids_override=None
        )
        hit, out = drv.try_forward(
            runner,
            StepContext(
                torch.tensor(ver_toks + [0] * 4, dtype=torch.int32),
                torch.tensor(ver_pos + [0] * 4, dtype=torch.int32),
            ),
        )
        assert hit
        mk_h, mk_aux = out
        rel_h = float(
            torch.norm(mk_h[:4].float() - ref_h.float())
            / (torch.norm(ref_h.float()) + 1e-8)
        )
        assert rel_h < 0.03, f"split-PT wrap hidden rel={rel_h:.5f}"
        for ai, (ma, ra) in enumerate(zip(mk_aux, ref_aux, strict=True)):
            rel_a = float(
                torch.norm(ma[:4].float() - ra.float())
                / (torch.norm(ra.float()) + 1e-8)
            )
            assert rel_a < 0.03, f"split-PT wrap aux[{ai}] rel={rel_a:.5f}"
        mk_lg = lm.compute_logits(mk_h[:4])
        assert torch.equal(torch.argmax(mk_lg, dim=-1), torch.argmax(ref_lg, dim=-1))


def test_extract_ergo_torch_weights_from_model_unpacks_packed_bf16_scales():
    """Megakernel extraction recovers fp32 scales from int32 packed-bf16 scales."""
    from vllm_torchtpu.models.ergo.megakernel.weights import (
        extract_ergo_torch_weights_from_model,
    )
    from vllm_torchtpu.models.ergo.moe import _mxfp4_to_kernel_scale

    cfg = _tiny_serving_cfg()
    ckpt = _build_ckpt(cfg, seed=73)
    stack, model, _, _, _ = _setup_ergo_model(cfg, ckpt)
    with stack:
        expected_up: list[torch.Tensor] = []
        expected_dn: list[torch.Tensor] = []
        for li in range(cfg.num_hidden_layers):
            if not cfg.is_moe_layer(li):
                continue
            exp = model.model.layers[li].feed_forward.experts
            up_u8_scale = exp.up_proj_scale.data.clone()
            dn_u8_scale = exp.down_proj_scale.data.clone()
            expected_up.append(_mxfp4_to_kernel_scale(up_u8_scale, packed_bf16=False))
            expected_dn.append(_mxfp4_to_kernel_scale(dn_u8_scale, packed_bf16=False))
            # Simulate processed non-uint8 weights with int32 packed-bf16 scales.
            exp.up_proj = nn.Parameter(
                torch.zeros(
                    (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size),
                    dtype=torch.bfloat16,
                ),
                requires_grad=False,
            )
            exp.down_proj = nn.Parameter(
                torch.zeros(
                    (cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size),
                    dtype=torch.bfloat16,
                ),
                requires_grad=False,
            )
            exp.up_proj_scale = nn.Parameter(
                _mxfp4_to_kernel_scale(up_u8_scale, packed_bf16=True),
                requires_grad=False,
            )
            exp.down_proj_scale = nn.Parameter(
                _mxfp4_to_kernel_scale(dn_u8_scale, packed_bf16=True),
                requires_grad=False,
            )

        extracted = extract_ergo_torch_weights_from_model(
            model,
            cfg,
            tp_rank=0,
            tp_size=1,
            device=torch.device("cpu"),
        )
        assert extracted["e_up_s"].dtype == torch.float32
        assert extracted["e_down_s"].dtype == torch.float32
        torch.testing.assert_close(
            extracted["e_up_s"][0], torch.stack(expected_up, dim=0), rtol=0, atol=0
        )
        torch.testing.assert_close(
            extracted["e_down_s"][0], torch.stack(expected_dn, dim=0), rtol=0, atol=0
        )

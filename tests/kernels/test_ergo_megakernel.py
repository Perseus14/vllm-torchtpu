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
"""CPU parity, race detection, and TPU7x lowering tests for Ergo megakernel."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import (
    AbstractDevice,
    AbstractMesh,
    Mesh,
    NamedSharding,
    use_abstract_mesh,
)
from jax.sharding import PartitionSpec as P
from torch import nn

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.ergo_megakernel import (
    ErgoMegakernelConfig,
    load_ergo_config_from_dir,
    load_ergo_mxfp4_safetensors_sharded,
    make_ergo_decode_step,
    make_ergo_dp_tp_mesh,
    make_ergo_tp_mesh,
    pack_mxfp4_kmajor,
    prepare_ergo_weights_from_state,
    residual_gate_coeffs,
    shard_weights_on_mesh,
    swa_page_table_width,
)
from vllm_torchtpu.layers.core.quantization import dequantize_mxfp4_packed
from vllm_torchtpu.models.ergo.config import ErgoConfig
from vllm_torchtpu.models.ergo.layers import ErgoResidualGate

_DEVICE_FLAG = "--xla_force_host_platform_device_count"
_TIMEOUT_S = 180


def _tiny_cfg(
    *,
    hidden_size: int = 256,
    num_attention_heads: int = 2,
    num_key_value_heads: int = 2,
    moe_intermediate_size: int = 128,
    quantization: str | None = "mxfp4",
    aux_layers: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> ErgoMegakernelConfig:
    return ErgoMegakernelConfig(
        vocab_size=512,
        hidden_size=hidden_size,
        num_hidden_layers=4,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=128,
        local_attention_window=8,
        global_attention_every_n_layers=4,
        global_attention_scale=1.25,
        num_dense_blocks=1,
        first_dense_intermediate_size=hidden_size,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=moe_intermediate_size,
        shared_intermediate_size=hidden_size,
        quantization=quantization,
        aux_layers=aux_layers,
    )


def _build_ckpt(cfg: ErgoMegakernelConfig, seed: int = 42) -> dict[str, torch.Tensor]:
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
            }
            if cfg.quantization == "mxfp4":
                e_n = cfg.num_experts
                i_m = cfg.moe_intermediate_size
                ckpt[f"{ff}.up_proj"] = torch.randint(
                    0, 256, (e_n, i_m, h // 2), generator=rng, dtype=torch.uint8
                )
                ckpt[f"{ff}.up_proj_scale"] = torch.randint(
                    121, 125, (e_n, i_m, h // 32), generator=rng, dtype=torch.uint8
                )
                ckpt[f"{ff}.down_proj"] = torch.randint(
                    0, 256, (e_n, h, i_m // 2), generator=rng, dtype=torch.uint8
                )
                ckpt[f"{ff}.down_proj_scale"] = torch.randint(
                    121, 125, (e_n, h, i_m // 32), generator=rng, dtype=torch.uint8
                )
            else:
                ckpt[f"{ff}.up_proj"] = mat(
                    cfg.num_experts, h, cfg.moe_intermediate_size, fan_in=h
                )
                ckpt[f"{ff}.down_proj"] = mat(
                    cfg.num_experts,
                    cfg.moe_intermediate_size,
                    h,
                    fan_in=cfg.moe_intermediate_size,
                )
    return ckpt


class _Fp8KvEagerAttention(nn.Module):
    """Single-sequence causal GQA simulating FP8 KV cache quantization on CPU."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.window = kwargs["per_layer_sliding_window"]

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        tokens = q.shape[0]
        q = q.reshape(tokens, self.num_heads, self.head_size).transpose(0, 1)
        k_fp8 = k.to(torch.float8_e4m3fn).to(q.dtype)
        v_fp8 = v.to(torch.float8_e4m3fn).to(q.dtype)
        k_t = k_fp8.reshape(tokens, self.num_kv_heads, self.head_size).transpose(0, 1)
        v_t = v_fp8.reshape(tokens, self.num_kv_heads, self.head_size).transpose(0, 1)
        groups = self.num_heads // self.num_kv_heads
        k_t = k_t.repeat_interleave(groups, 0)
        v_t = v_t.repeat_interleave(groups, 0)
        scores = torch.matmul(q.float(), k_t.float().transpose(1, 2)) * self.scale
        pos = torch.arange(tokens)
        mask = pos[None, :] <= pos[:, None]
        if self.window is not None:
            mask &= pos[:, None] - pos[None, :] < self.window
        scores = scores.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(probs, v_t).transpose(0, 1).reshape(tokens, -1)


def _run_ergo_stack_cpu(
    cfg: ErgoMegakernelConfig,
    ckpt: dict[str, torch.Tensor],
    token_batches: list[list[int]],
) -> list[tuple[list[np.ndarray], np.ndarray]]:
    """Run the existing `ErgoForCausalLM` / `ErgoDecoderLayer` stack on CPU."""
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.config.compilation import CompilationMode
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_torchtpu.models.ergo import model as ergo_model

    hf_cfg = ErgoConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        max_position_embeddings=256,
        rope_theta=cfg.rope_theta,
        rms_norm_eps=cfg.rms_norm_eps,
        global_attention_every_n_layers=cfg.global_attention_every_n_layers,
        local_attention_window=cfg.local_attention_window,
        global_attention_scale=cfg.global_attention_scale,
        num_dense_blocks=cfg.num_dense_blocks,
        first_dense_intermediate_size=cfg.first_dense_intermediate_size,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        moe_intermediate_size=cfg.moe_intermediate_size,
        shared_intermediate_size=cfg.shared_intermediate_size,
        moe_routed_scaling_factor=cfg.moe_routed_scaling_factor,
    )
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf_cfg,
            dtype=torch.bfloat16,
            max_model_len=256,
            quantization=cfg.quantization,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_eplb=False,
            enable_expert_parallel=False,
            data_parallel_size=1,
            expert_placement_strategy="linear",
        ),
        load_config=SimpleNamespace(load_format="safetensors"),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        cache_config=None,
        quant_config=None,
    )

    orig_attn = ergo_model.Attention
    orig_dev_name = current_platform.device_name
    orig_dev_type = current_platform.device_type
    try:
        torch.device("tpu")
    except RuntimeError:
        current_platform.device_name = "cpu"
        current_platform.device_type = "cpu"

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29591"
    destroy_model_parallel()
    destroy_distributed_environment()
    ergo_model.Attention = _Fp8KvEagerAttention  # type: ignore[misc]
    try:
        with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method="env://",
                local_rank=0,
                backend="gloo",
            )
            initialize_model_parallel(tensor_model_parallel_size=1)
            with set_default_torch_dtype(torch.bfloat16), torch.no_grad():
                lm = ergo_model.ErgoForCausalLM(vllm_config=vllm_cfg)
                loaded = lm.load_weights(ckpt.items())
                assert loaded == {n for n, _ in lm.named_parameters()}
                for child in lm.modules():
                    qm = getattr(child, "quant_method", None)
                    if qm is not None:
                        qm.process_weights_after_loading(child)

                results: list[tuple[list[np.ndarray], np.ndarray]] = []
                for tokens in token_batches:
                    ids_t = torch.tensor(tokens, dtype=torch.long)
                    pos_t = torch.arange(len(tokens), dtype=torch.long)
                    stream = lm.embed_input_ids(ids_t)
                    streams = [stream.detach().cpu().numpy()]
                    for layer in lm.model.layers:
                        stream = layer(pos_t, stream)
                        streams.append(stream.detach().cpu().numpy())
                    normed = lm.model.norm(stream, out_dtype=torch.bfloat16)
                    logits = lm.compute_logits(normed).detach().cpu().numpy()
                    results.append((streams, logits))
                return results
    finally:
        ergo_model.Attention = orig_attn
        destroy_model_parallel()
        destroy_distributed_environment()
        current_platform.device_name = orig_dev_name
        current_platform.device_type = orig_dev_type


def _spawn_cpu_subtest(num_devices: int, tag: str) -> None:
    if jax.device_count() == num_devices:
        _SUBTESTS[tag]()
        return
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        MALLOC_ARENA_MAX="2",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_FLAG}={num_devices}"]),
    )
    out = subprocess.run(
        [sys.executable or "python3", __file__, tag],
        env=env,
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]


def _inproc_tp2_multistep_parity() -> None:
    mesh = Mesh(np.array(jax.devices()), ("tp",))
    sp_rep = NamedSharding(mesh, P())
    sp_tp = NamedSharding(mesh, P("tp"))
    seq_tokens = [12, 45, 78, 199, 3, 210, 88, 5, 17, 64, 102, 230]

    for quant, seed in ((None, 42), ("mxfp4", 42)):
        cfg = _tiny_cfg(quantization=quant)
        ckpt = _build_ckpt(cfg, seed=seed)
        [(ref_streams, ref_logits)] = _run_ergo_stack_cpu(cfg, ckpt, [seq_tokens])

        w_jax = shard_weights_on_mesh(
            prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2), mesh
        )
        step = make_ergo_decode_step(
            mesh,
            cfg,
            T=4,
            max_reqs=2,
            page_size=8,
            hier=0,
            interpret=pltpu.InterpretParams(detect_races=(quant == "mxfp4")),
            return_logits=True,
            k_tile=128,
            n_tile=128,
        )
        kv = jax.device_put(
            jnp.zeros(
                (2, cfg.num_hidden_layers, 8, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
            ),
            sp_tp,
        )
        pt = jax.device_put(jnp.array([[2, 5, 0, 0], [3, 6, 0, 0]], jnp.int32), sp_rep)

        mk_lgs = []
        mk_auxs = []
        mk_nexts = []
        for blk in range(3):
            ctrl = np.full((3, 8), -1, np.int32)
            ctrl[0, :4] = seq_tokens[blk * 4 : (blk + 1) * 4]
            ctrl[1, :4] = list(range(blk * 4, (blk + 1) * 4))
            nxt, kv, aux, lg = step(
                jax.device_put(jnp.array(ctrl), sp_rep), pt, w_jax, kv
            )
            mk_lgs.append(
                np.concatenate([np.asarray(lg[r, :4]) for r in range(2)], axis=-1)
            )
            mk_auxs.append(np.asarray(aux[0, :, :4]))
            mk_nexts.append(np.asarray(nxt[0, :4]))

        if quant == "mxfp4":
            assert ipc.races is not None and not ipc.races.races_found

        mk_logits = np.concatenate(mk_lgs, axis=0)
        mk_next = np.concatenate(mk_nexts, axis=0)

        for ai, lidx in enumerate(cfg.aux_layers):
            mk_a = np.concatenate([ax[ai] for ax in mk_auxs], axis=0)
            ref_a = ref_streams[lidx]
            rel = float(np.linalg.norm(mk_a - ref_a) / (np.linalg.norm(ref_a) + 1e-8))
            assert rel < 0.03, f"quant={quant} aux layer {lidx}: rel={rel:.5f}"

        max_diff = float(np.max(np.abs(mk_logits - ref_logits)))
        assert max_diff < 0.35, f"quant={quant}: logits max_diff={max_diff:.5f}"
        # Every position where top-2 logits are non-degenerate matches greedy argmax.
        sorted_ref = np.sort(ref_logits, axis=-1)
        clear = (sorted_ref[:, -1] - sorted_ref[:, -2]) > 0.05
        assert np.any(clear)
        assert np.array_equal(mk_next[clear], np.argmax(ref_logits, axis=-1)[clear])
        # Verify KV cache stayed zero for inactive request 1 (pages 3 and 6).
        kv_np = np.asarray(kv)
        assert np.all(kv_np[:, :, [3, 6]] == 0)

        # Verify page-boundary crossing inside one T=4 block (pos=[6,7,8,9] with
        # page_size=8 spanning physical pages 3 and 6) and subsequent attention.
        if quant == "mxfp4":
            cross_tokens = seq_tokens + [55, 99]
            [(_, ref_cross_logits)] = _run_ergo_stack_cpu(cfg, ckpt, [cross_tokens])
            b1_blocks = (
                (cross_tokens[0:4], [0, 1, 2, 3]),
                (cross_tokens[4:6] + [-1, -1], [4, 5, -1, -1]),
                (cross_tokens[6:10], [6, 7, 8, 9]),
                (cross_tokens[10:14], [10, 11, 12, 13]),
            )
            cross_lgs = []
            for blk_toks, blk_pos in b1_blocks:
                ctrl_c = np.full((3, 8), -1, np.int32)
                ctrl_c[0, 4:8] = blk_toks
                ctrl_c[1, 4:8] = blk_pos
                _, kv, _, lg_c = step(
                    jax.device_put(jnp.array(ctrl_c), sp_rep), pt, w_jax, kv
                )
                cross_lgs.append(
                    np.concatenate(
                        [np.asarray(lg_c[r, 4:8]) for r in range(2)], axis=-1
                    )
                )
            assert ipc.races is not None and not ipc.races.races_found
            assert (
                float(np.max(np.abs(cross_lgs[1][:2] - ref_cross_logits[4:6]))) < 0.35
            )
            assert float(np.max(np.abs(cross_lgs[2] - ref_cross_logits[6:10]))) < 0.35
            assert float(np.max(np.abs(cross_lgs[3] - ref_cross_logits[10:14]))) < 0.35

            # Empty control (`total_wr_rows == 0`) must leave KV bitwise unchanged.
            kv_before_empty = np.asarray(kv).copy()
            _, kv, _, lg_empty = step(
                jax.device_put(np.full((3, 8), -1, np.int32), sp_rep),
                pt,
                w_jax,
                kv,
            )
            jax.block_until_ready((kv, lg_empty))
            assert ipc.races is not None and not ipc.races.races_found
            assert np.array_equal(np.asarray(kv), kv_before_empty)


def _inproc_tp4_r4_sparse_and_r16() -> None:
    """Test TP4 with NKV=2<TP=4 (2x KV replication), R=4 sparse, and R=16."""
    cfg = _tiny_cfg(
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        quantization="mxfp4",
        aux_layers=(0, 1, 4),
    )
    ckpt = _build_ckpt(cfg, seed=7)
    mesh = Mesh(np.array(jax.devices()), ("tp",))
    sp_rep = NamedSharding(mesh, P())
    sp_tp = NamedSharding(mesh, P("tp"))
    w_jax = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=4), mesh
    )
    step = make_ergo_decode_step(
        mesh,
        cfg,
        T=4,
        max_reqs=4,
        page_size=8,
        hier=0,
        interpret=pltpu.InterpretParams(detect_races=False),
        return_logits=True,
        k_tile=128,
        n_tile=128,
    )
    pt = jax.device_put(
        jnp.array(
            [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
            jnp.int32,
        ),
        sp_rep,
    )

    # Subtest A: R=4 active tokens (1 req) inside MR=16 (EP=4 > active tokens).
    seqs = [
        [10, 20, 30, 40],
        [50, 60, 70, 80],
        [90, 100, 110, 120],
        [130, 140, 150, 160],
    ]
    kv_a = jax.device_put(
        jnp.zeros(
            (4, cfg.num_hidden_layers, 16, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_tp,
    )
    ctrl_a = np.full((3, 16), -1, np.int32)
    ctrl_a[0, :4] = seqs[0]
    ctrl_a[1, :4] = [0, 1, 2, 3]
    nxt_a, kv_a, aux_a, lg_a = step(
        jax.device_put(jnp.array(ctrl_a), sp_rep), pt, w_jax, kv_a
    )
    assert np.all(np.asarray(kv_a)[:, :, 4:] == 0)

    # Subtest B: R=16 (all 4 requests active simultaneously).
    kv_b = jax.device_put(
        jnp.zeros(
            (4, cfg.num_hidden_layers, 16, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_tp,
    )
    ctrl_b = np.full((3, 16), -1, np.int32)
    for b in range(4):
        ctrl_b[0, b * 4 : (b + 1) * 4] = seqs[b]
        ctrl_b[1, b * 4 : (b + 1) * 4] = [0, 1, 2, 3]
    nxt_b, _, aux_b, lg_b = step(
        jax.device_put(jnp.array(ctrl_b), sp_rep), pt, w_jax, kv_b
    )
    lg_b_full = np.concatenate([np.asarray(lg_b[r]) for r in range(4)], axis=-1)
    lg_a_req0 = np.concatenate([np.asarray(lg_a[r, :4]) for r in range(4)], axis=-1)
    assert np.allclose(lg_a_req0, lg_b_full[:4], atol=1e-5)
    assert np.array_equal(np.asarray(nxt_a[0, :4]), np.asarray(nxt_b[0, :4]))

    refs = _run_ergo_stack_cpu(cfg, ckpt, seqs)
    for b in range(4):
        ref_streams, ref_l = refs[b]
        mk_l = lg_b_full[b * 4 : (b + 1) * 4]
        assert float(np.max(np.abs(mk_l - ref_l))) < 0.25
        for ai, lidx in enumerate(cfg.aux_layers):
            mk_aux_b = np.asarray(aux_b[0, ai, b * 4 : (b + 1) * 4])
            ref_aux_b = ref_streams[lidx]
            rel = float(
                np.linalg.norm(mk_aux_b - ref_aux_b)
                / (np.linalg.norm(ref_aux_b) + 1e-8)
            )
            assert rel < 0.03, f"req={b} aux layer {lidx}: rel={rel:.5f}"
        sorted_ref = np.sort(ref_l, axis=-1)
        clear = (sorted_ref[:, -1] - sorted_ref[:, -2]) > 0.05
        assert np.array_equal(
            np.asarray(nxt_b[0, b * 4 : (b + 1) * 4])[clear],
            np.argmax(ref_l, axis=-1)[clear],
        )

    # Subtest C: uniform_routing + skip_comm + return_expert_hits diagnostic mode.
    step_diag = make_ergo_decode_step(
        mesh,
        cfg,
        T=4,
        max_reqs=4,
        page_size=8,
        comm_mode="flat",
        skip_comm=True,
        uniform_routing=True,
        interpret=pltpu.InterpretParams(detect_races=True),
        return_logits=True,
        return_expert_hits=True,
        k_tile=128,
        n_tile=128,
    )
    kv_c = jax.device_put(
        jnp.zeros(
            (4, cfg.num_hidden_layers, 16, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_tp,
    )
    nxt_c, _, aux_c, lg_c, hits_c = step_diag(
        jax.device_put(jnp.array(ctrl_b), sp_rep), pt, w_jax, kv_c
    )
    jax.block_until_ready((nxt_c, aux_c, lg_c, hits_c))
    assert ipc.races is not None and not ipc.races.races_found
    assert np.all(np.isfinite(np.asarray(aux_c)))
    assert np.all(np.isfinite(np.asarray(lg_c)))
    nxt_c_np = np.asarray(nxt_c)
    assert nxt_c_np.shape == (4, 16)
    assert np.all((nxt_c_np >= 0) & (nxt_c_np < cfg.vocab_size))
    hits_c_np = np.asarray(hits_c)
    er = cfg.num_experts // 4
    expected_uni_hits = min(er, (16 * cfg.num_experts_per_tok) // 4)
    assert hits_c_np.shape == (4, cfg.num_moe_layers)
    assert np.all(hits_c_np == expected_uni_hits)

    # Verify 1-active-row uniform_routing hits strictly [1, 1, 0, 0] per MoE layer
    # (catches hit_acc+1, inactive-row leaks, and uni_ids=0).
    ctrl_1tok = np.full((3, 16), -1, np.int32)
    ctrl_1tok[2, :] = 0
    ctrl_1tok[0, 0] = seqs[0][0]
    ctrl_1tok[1, 0] = 0
    kv_c1 = jax.device_put(
        jnp.zeros(
            (4, cfg.num_hidden_layers, 16, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_tp,
    )
    _, _, _, _, hits_1tok = step_diag(
        jax.device_put(jnp.array(ctrl_1tok), sp_rep), pt, w_jax, kv_c1
    )
    expected_1tok = np.broadcast_to(
        np.array([[1], [1], [0], [0]], dtype=np.int32), (4, cfg.num_moe_layers)
    )
    assert np.array_equal(np.asarray(hits_1tok), expected_1tok)

    # Subtest D: return_expert_hits=True preserves aux parity & sparse bounds/variance.
    step_hits = make_ergo_decode_step(
        mesh,
        cfg,
        T=4,
        max_reqs=4,
        page_size=8,
        hier=0,
        interpret=pltpu.InterpretParams(detect_races=False),
        return_logits=False,
        return_expert_hits=True,
        k_tile=128,
        n_tile=128,
    )
    kv_d = jax.device_put(
        jnp.zeros(
            (4, cfg.num_hidden_layers, 16, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_tp,
    )
    _, _, aux_d, _, hits_d = step_hits(
        jax.device_put(jnp.array(ctrl_b), sp_rep), pt, w_jax, kv_d
    )
    assert np.allclose(np.asarray(aux_d), np.asarray(aux_b), rtol=0.0, atol=0.0)
    hits_d_np = np.asarray(hits_d)
    assert hits_d_np.shape == (4, cfg.num_moe_layers)
    assert np.all((hits_d_np >= 0) & (hits_d_np <= er))
    assert np.all(hits_d_np.sum(axis=0) >= cfg.num_experts_per_tok)

    kv_d_sparse = jax.device_put(
        jnp.zeros(
            (4, cfg.num_hidden_layers, 16, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_tp,
    )
    _, _, _, _, hits_a = step_hits(
        jax.device_put(jnp.array(ctrl_a), sp_rep), pt, w_jax, kv_d_sparse
    )
    hits_a_np = np.asarray(hits_a)
    assert hits_a_np.shape == (4, cfg.num_moe_layers)
    assert np.all((hits_a_np >= 0) & (hits_a_np <= er))
    assert np.all(hits_a_np.sum(axis=0) >= 1)
    assert np.all(hits_a_np.sum(axis=0) <= 4 * cfg.num_experts_per_tok)
    assert np.any(hits_a_np < er)
    assert np.any(hits_a_np[:, :-1] != hits_a_np[:, -1:])

    # Subtest E: R4 multi-pass dispatch (`mr=24, c_tile=8, c_act=20 -> 3 passes`).
    step_r4_mp = make_ergo_decode_step(
        mesh,
        cfg,
        T=4,
        max_reqs=6,
        page_size=8,
        comm_mode="flat",
        interpret=pltpu.InterpretParams(detect_races=True),
        return_logits=True,
        k_tile=128,
        n_tile=128,
    )
    pt_mp = jax.device_put(
        jnp.broadcast_to(jnp.arange(6, dtype=jnp.int32)[:, None], (6, 4)),
        sp_rep,
    )
    kv_mp = jax.device_put(
        jnp.zeros(
            (4, cfg.num_hidden_layers, 6, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_tp,
    )
    ctrl_mp = np.full((3, 24), -1, np.int32)
    for b_i in range(5):
        ctrl_mp[0, b_i * 4 : (b_i + 1) * 4] = seqs[b_i % 4]
        ctrl_mp[1, b_i * 4 : (b_i + 1) * 4] = [0, 1, 2, 3]
    nxt_mp, _, aux_mp, lg_mp = step_r4_mp(
        jax.device_put(jnp.array(ctrl_mp), sp_rep), pt_mp, w_jax, kv_mp
    )
    jax.block_until_ready((nxt_mp, aux_mp, lg_mp))
    assert ipc.races is not None and not ipc.races.races_found
    lg_mp_full = np.concatenate([np.asarray(lg_mp[r, :20]) for r in range(4)], axis=-1)
    for r_i in range(20):
        src_b, src_p = (r_i // 4) % 4, r_i % 4
        assert float(np.max(np.abs(lg_mp_full[r_i] - refs[src_b][1][src_p]))) < 0.25
        rel_mp = float(
            np.linalg.norm(
                np.asarray(aux_mp[0, -1, r_i])
                - refs[src_b][0][cfg.aux_layers[-1]][src_p]
            )
            / (np.linalg.norm(refs[src_b][0][cfg.aux_layers[-1]][src_p]) + 1e-8)
        )
        assert rel_mp < 0.03, f"r4_multipass row={r_i} aux rel={rel_mp:.5f}"
        assert int(nxt_mp[0, r_i]) == int(nxt_b[0, src_b * 4 + src_p])

    # Cross-block c_act=2 (rows 0 & 16) and c_act=1 (row 16) at mr=24 (> row_chunk=8)
    # to cover _run_compact_r5(1|2)'s pl.ds(blk, row_chunk) branches.
    for rows_spec in (
        ((0, seqs[0][0], 0), (16, seqs[1][0], 1)),
        ((16, seqs[2][0], 2),),
    ):
        ctrl_sp = np.full((3, 24), -1, np.int32)
        for r_idx, tok_val, _ in rows_spec:
            ctrl_sp[0, r_idx] = tok_val
            ctrl_sp[1, r_idx] = 0
        kv_sp = jax.device_put(
            jnp.zeros(
                (4, cfg.num_hidden_layers, 6, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
            ),
            sp_tp,
        )
        nxt_sp, _, aux_sp, lg_sp = step_r4_mp(
            jax.device_put(jnp.array(ctrl_sp), sp_rep), pt_mp, w_jax, kv_sp
        )
        jax.block_until_ready((nxt_sp, aux_sp, lg_sp))
        assert ipc.races is not None and not ipc.races.races_found
        lg_sp_full = np.concatenate([np.asarray(lg_sp[r]) for r in range(4)], axis=-1)
        for r_idx, _, ref_idx in rows_spec:
            assert float(np.max(np.abs(lg_sp_full[r_idx] - refs[ref_idx][1][0]))) < 0.25
            rel_sp = float(
                np.linalg.norm(
                    np.asarray(aux_sp[0, -1, r_idx])
                    - refs[ref_idx][0][cfg.aux_layers[-1]][0]
                )
                / (np.linalg.norm(refs[ref_idx][0][cfg.aux_layers[-1]][0]) + 1e-8)
            )
            assert rel_sp < 0.03, f"r5_cross_blk row={r_idx} aux rel={rel_sp:.5f}"
            assert int(nxt_sp[0, r_idx]) == int(nxt_b[0, ref_idx * 4])


def _inproc_tp2_safetensors_and_single_tok() -> None:
    import json
    import tempfile

    import safetensors.numpy as st_np

    cfg = _tiny_cfg(quantization="mxfp4", aux_layers=(4,))
    ckpt = _build_ckpt(cfg, seed=77)
    mesh = make_ergo_tp_mesh(jax.devices("cpu"))
    assert mesh.size == 2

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

        shard0: dict[str, np.ndarray] = {}
        shard1: dict[str, np.ndarray] = {}
        weight_map: dict[str, str] = {}
        import ml_dtypes

        bf16_np = ml_dtypes.bfloat16
        for k, t in ckpt.items():
            if t.dtype == torch.bfloat16:
                arr = t.detach().cpu().float().numpy().astype(bf16_np)
            else:
                arr = t.detach().cpu().numpy()
            if k.startswith("layers.2.") or k.startswith("layers.3."):
                shard1[k] = arr
                weight_map[k] = "model-00002-of-00002.safetensors"
            else:
                shard0[k] = arr
                weight_map[k] = "model-00001-of-00002.safetensors"

        st_np.save_file(
            shard0, os.path.join(tmpdir, "model-00001-of-00002.safetensors")
        )
        st_np.save_file(
            shard1, os.path.join(tmpdir, "model-00002-of-00002.safetensors")
        )
        with open(
            os.path.join(tmpdir, "model.safetensors.index.json"), "w", encoding="utf-8"
        ) as f:
            json.dump({"weight_map": weight_map}, f)

        loaded_cfg = load_ergo_config_from_dir(tmpdir, aux_layers=(4,))
        assert loaded_cfg == cfg

        w_stream = load_ergo_mxfp4_safetensors_sharded(
            tmpdir, mesh, loaded_cfg, num_workers=2
        )
        w_ref = prepare_ergo_weights_from_state(ckpt, loaded_cfg, tp_size=2)
        for key, ref_arr in w_ref.items():
            got = np.asarray(w_stream[key])
            if np.issubdtype(ref_arr.dtype, np.floating):
                np.testing.assert_allclose(
                    got.astype(np.float32),
                    ref_arr.astype(np.float32),
                    rtol=0.0,
                    atol=0.0,
                    err_msg=f"mismatch for {key}",
                )
            else:
                assert np.array_equal(got, ref_arr), f"mismatch for {key}"

    # Verify partial chunk [2 toks, -1, -1] + 2 single-token decode steps.
    seq_full = [12, 45, 78, 199]
    [(ref_streams, ref_logits)] = _run_ergo_stack_cpu(cfg, ckpt, [seq_full])
    step = make_ergo_decode_step(
        mesh,
        cfg,
        T=4,
        max_reqs=1,
        page_size=8,
        hier=0,
        interpret=pltpu.InterpretParams(detect_races=False),
        return_logits=True,
        k_tile=128,
        n_tile=128,
    )
    sp_rep = NamedSharding(mesh, P())
    sp_tp = NamedSharding(mesh, P("tp"))
    kv = jax.device_put(
        jnp.zeros(
            (2, cfg.num_hidden_layers, 8, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_tp,
    )
    pt = jax.device_put(jnp.arange(8, dtype=jnp.int32)[None, :], sp_rep)

    # Step 1: 2-token partial chunk [12, 45, -1, -1] at [0, 1, -1, -1].
    ctrl0 = np.full((3, 8), -1, dtype=np.int32)
    ctrl0[2, :] = 0
    ctrl0[0, :2] = [12, 45]
    ctrl0[1, :2] = [0, 1]
    nxt0, kv, aux0, lg0 = step(jax.device_put(ctrl0, sp_rep), pt, w_stream, kv)
    del nxt0, aux0, lg0

    # Step 2 & 3: single-token decode [78] @ pos=2, [199] @ pos=3.
    mk_logits_tail = []
    for pos, tid in ((2, 78), (3, 199)):
        ctrl_s = np.full((3, 8), -1, dtype=np.int32)
        ctrl_s[2, :] = 0
        ctrl_s[0, 0] = tid
        ctrl_s[1, 0] = pos
        nxt_s, kv, aux_s, lg_s = step(jax.device_put(ctrl_s, sp_rep), pt, w_stream, kv)
        lg_full = np.concatenate([np.asarray(lg_s[r, 0]) for r in range(2)], axis=-1)
        mk_logits_tail.append(lg_full)
        rel = float(
            np.linalg.norm(np.asarray(aux_s[0, 0, 0]) - ref_streams[4][pos])
            / (np.linalg.norm(ref_streams[4][pos]) + 1e-8)
        )
        assert rel < 0.03, f"pos={pos} aux rel={rel:.5f}"
        assert int(nxt_s[0, 0]) == int(np.argmax(lg_full))

    for idx, pos in enumerate((2, 3)):
        assert float(np.max(np.abs(mk_logits_tail[idx] - ref_logits[pos]))) < 0.25


def _run_collective_suite(tp: int, cases: list[tuple[Any, ...]]) -> None:
    """Verify collective modes (`hier_group8`, `hier6`, `rsag`, `skip_comm`) on `tp`."""
    from jax import lax
    from jax.experimental import pallas as pl

    from vllm_torchtpu.kernels.ergo_megakernel.collectives import ErgoAllReduce

    mesh = Mesh(np.array(jax.devices("cpu")), ("tp",))
    sp_tp = NamedSharding(mesh, P("tp"))
    rng = np.random.default_rng(123 + tp)

    def _run_one(
        comm_mode: str,
        s0_rows: int,
        s1_rows: int,
        fold1: int,
        cols: int,
        skip_comm: bool,
        chunk_rows: int | None = None,
    ) -> None:
        x0_np = rng.standard_normal((tp, s0_rows, cols)).astype(np.float32) * 0.25
        x1_np = rng.standard_normal((tp, s1_rows, cols)).astype(np.float32) * 0.25
        # Use distinct inputs on iteration 2 so stale recv/send buffers fail.
        x0_iter2 = x0_np * 2.0 - 0.1
        x1_iter2 = x1_np * 2.0 - 0.1
        if skip_comm:
            ref0 = x0_iter2
            ref1 = x1_iter2
        else:
            sum0 = np.sum(x0_iter2, axis=0)
            sum1 = np.sum(x1_iter2, axis=0)
            ref0 = np.broadcast_to(sum0[None], (tp, s0_rows, cols))
            ref1 = np.broadcast_to(sum1[None], (tp, s1_rows, cols))
        ar_engine = ErgoAllReduce(
            tp=tp,
            comm_mode=comm_mode,
            skip_comm=skip_comm,
            slot0_rows=s0_rows,
            slot1_rows=s1_rows,
            h=cols,
            chunk_rows=chunk_rows,
        )
        assert ar_engine.slot_specs[1].fold_factor == fold1
        scr_specs = ar_engine.scratch_specs()
        scr_names = [n for n, _ in scr_specs]
        scr_shapes = [s for _, s in scr_specs]
        interp = pltpu.InterpretParams(detect_races=True)

        def _body(x0_ref, x1_ref, o0_ref, o1_ref, cb_ref, *scr_refs):
            scr = dict(zip(scr_names, scr_refs))
            me = lax.axis_index("tp")
            if not skip_comm:
                barrier = pltpu.get_barrier_semaphore()
                for off in range(1, tp):
                    pl.semaphore_signal(
                        barrier,
                        1,
                        device_id=(me ^ off,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                pl.semaphore_wait(barrier, tp - 1)
            ar = ar_engine.bind(scr, me)
            cb_ref[...] = jnp.zeros((8, 128), jnp.float32)

            def _mark_r0() -> None:
                cb_ref[...] = cb_ref[...] + jnp.float32(1.0)

            _ = ar.allreduce(0, x0_ref[...], jnp.bool_(True), on_r0_start=_mark_r0)
            _ = ar.allreduce(1, x1_ref[...], jnp.bool_(True), on_r0_start=_mark_r0)
            o0_ref[...] = ar.allreduce(
                0, x0_ref[...] * 2.0 - 0.1, jnp.bool_(False), on_r0_start=_mark_r0
            )
            o1_ref[...] = ar.allreduce(
                1, x1_ref[...] * 2.0 - 0.1, jnp.bool_(False), on_r0_start=_mark_r0
            )
            ar.drain_sends()

        def _per_rank(a0, a1):
            call = pl.pallas_call(
                _body,
                out_shape=(
                    jax.ShapeDtypeStruct((s0_rows, cols), jnp.float32),
                    jax.ShapeDtypeStruct((s1_rows, cols), jnp.float32),
                    jax.ShapeDtypeStruct((8, 128), jnp.float32),
                ),
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ],
                out_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ],
                scratch_shapes=scr_shapes,
                compiler_params=pltpu.CompilerParams(
                    collective_id=None if skip_comm else 0
                ),
                interpret=interp,
            )
            r0, r1, cb = call(a0[0], a1[0])
            return r0[None], r1[None], cb[None]

        fn = jax.jit(
            jax.shard_map(
                _per_rank,
                mesh=mesh,
                in_specs=(P("tp"), P("tp")),
                out_specs=(P("tp"), P("tp"), P("tp")),
                check_vma=False,
            )
        )
        o0, o1, cb_out = fn(
            jax.device_put(jnp.asarray(x0_np), sp_tp),
            jax.device_put(jnp.asarray(x1_np), sp_tp),
        )
        jax.block_until_ready((o0, o1, cb_out))
        assert ipc.races is not None and not ipc.races.races_found
        np.testing.assert_allclose(np.asarray(cb_out), 4.0, atol=0.0)
        for r in range(tp):
            np.testing.assert_allclose(np.asarray(o0[r]), ref0[r], atol=0.05, rtol=0.02)
            np.testing.assert_allclose(np.asarray(o1[r]), ref1[r], atol=0.05, rtol=0.02)

    for case in cases:
        _run_one(*case)


def _inproc_tp16_collectives_modes_and_races() -> None:
    """Verify TP16 `hier_group8` (3-round), `hier6` (5-round), `rsag`, and folding."""
    from vllm_torchtpu.kernels.ergo_megakernel.collectives import ErgoAllReduce

    # Verify per-slot payload mode selection on Ergo TP32 H=8192 without 32 ranks.
    ar_r4 = ErgoAllReduce(tp=32, comm_mode="auto", slot0_rows=8, slot1_rows=4, h=8192)
    assert ar_r4.slot_specs[0].mode == "hier_group8"
    assert ar_r4.slot_specs[0].rows == 8 and ar_r4.slot_specs[0].cols == 8192
    assert ar_r4.slot_specs[1].mode == "hier_group8"
    assert ar_r4.slot_specs[1].rows == 8 and ar_r4.slot_specs[1].cols == 4096

    ar_r16 = ErgoAllReduce(
        tp=32, comm_mode="auto", slot0_rows=32, slot1_rows=16, h=8192
    )
    assert ar_r16.slot_specs[0].mode == "hier6"
    assert ar_r16.slot_specs[1].mode == "hier_group8"

    ar_r128 = ErgoAllReduce(
        tp=32, comm_mode="auto", slot0_rows=256, slot1_rows=128, h=8192, chunk_rows=128
    )
    assert ar_r128.slot_specs[0].mode == "rsag"
    assert ar_r128.slot_specs[0].orig_rows == 128
    assert ar_r128.slot_specs[1].mode == "rsag"
    assert ar_r128.slot_specs[1].orig_rows == 128
    assert (
        ErgoAllReduce.default_chunk_rows(
            tp=32, h=8192, r_tok=128, comm_mode="auto", hier=6
        )
        is None
    )
    assert (
        ErgoAllReduce.default_chunk_rows(
            tp=32, h=8192, r_tok=128, comm_mode="auto", hier=0, rsag=False
        )
        is None
    )
    assert (
        ErgoAllReduce.default_chunk_rows(tp=32, h=8192, r_tok=128, comm_mode="flat")
        is None
    )
    assert (
        ErgoAllReduce.default_chunk_rows(tp=32, h=8192, r_tok=128, comm_mode="auto")
        == 128
    )
    with pytest.raises(ValueError, match="rsag"):
        ErgoAllReduce(
            tp=4, comm_mode="flat", slot0_rows=16, slot1_rows=4, h=256, chunk_rows=8
        )

    _run_collective_suite(
        16,
        [
            ("hier_group8", 8, 4, 2, 2048, False),
            ("hier6", 8, 4, 2, 2048, False),
            ("rsag", 16, 4, 1, 2048, False, 8),
            ("rsag", 8, 4, 2, 4096, False),
        ],
    )


def _inproc_tp8_collectives_and_skip_comm() -> None:
    """Verify TP8 `hier_group8`, `hier6` (`nh=1` + split RS/AG), and `skip_comm`."""
    _run_collective_suite(
        8,
        [
            ("hier_group8", 8, 4, 2, 2048, False),
            ("hier6", 8, 4, 2, 2048, False),
            ("hier_group8", 8, 4, 2, 2048, True),
        ],
    )

    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels.ergo_megakernel.collectives import ErgoAllReduce

    tp, dp_size, mr, row_chunk, h = 8, 4, 16, 8, 1024
    rs_rows = (dp_size + 1) * mr
    ar_engine = ErgoAllReduce(
        tp=tp,
        comm_mode="auto",
        slot0_rows=2 * mr,
        slot1_rows=mr,
        h=h,
        slot0_rs_rows=rs_rows,
    )
    sp0 = ar_engine.slot_specs[0]
    assert sp0.mode == "hier6"
    assert sp0.rs_rows == rs_rows
    assert sp0.zw == h // tp
    mesh = make_ergo_tp_mesh(jax.devices("cpu"))
    sp_tp = jax.sharding.NamedSharding(mesh, P("tp"))
    rng = np.random.default_rng(71)
    emb_np = rng.normal(0.0, 0.25, (tp, 2 * mr, h)).astype(np.float32)
    attn_np = rng.normal(0.0, 0.25, (tp, mr, h)).astype(np.float32)
    rt_np = rng.normal(0.0, 0.25, (tp, dp_size * mr, h)).astype(np.float32)
    sh_np = rng.normal(0.0, 0.25, (tp, mr, h)).astype(np.float32)

    scr_specs = [
        ("z_out", pltpu.VMEM((dp_size, mr, sp0.zw), jnp.bfloat16)),
        *ar_engine.scratch_specs(),
    ]
    scr_names = [n for n, _ in scr_specs]
    scr_shapes = [s for _, s in scr_specs]
    interp = pltpu.InterpretParams(detect_races=True)

    def _body(emb_ref, att_ref, rt_ref, sh_ref, o_emb, o_ag0, o_ag1, *scr_refs):
        scr = dict(zip(scr_names, scr_refs))
        me = lax.axis_index("tp")
        barrier = pltpu.get_barrier_semaphore()
        for off in range(1, tp):
            pl.semaphore_signal(
                barrier,
                1,
                device_id=(me ^ off,),
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(barrier, tp - 1)
        ar = ar_engine.bind(scr, me)
        o_emb[...] = ar.allreduce(0, emb_ref[...], jnp.bool_(True))

        def _step(si: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
            _ = ar.allreduce(1, att_ref[...], si == 0)
            sh_loc = ar.reduce_scatter_to_zrs(
                0,
                rt_ref,
                sh_ref,
                scr["z_out"],
                dp_size=dp_size,
                mr=mr,
                row_chunk=row_chunk,
                prev_rs_full=(si > 0),
            )
            rt_d1 = scr["z_out"][1]
            ag = ar.all_gather(
                0, jnp.concatenate([rt_d1, sh_loc], axis=0), out_dtype=jnp.bfloat16
            ).astype(jnp.float32)
            return jnp.where(si == 0, ag, carry[0]), jnp.where(si == 1, ag, carry[1])

        ag0, ag1 = lax.fori_loop(
            0,
            2,
            _step,
            (
                jnp.zeros((2 * mr, h), jnp.float32),
                jnp.zeros((2 * mr, h), jnp.float32),
            ),
        )
        o_ag0[...] = ag0
        o_ag1[...] = ag1
        ar.drain_sends(rs_full_slots={0})

    def _per_rank(a_e, a_a, a_r, a_s):
        call = pl.pallas_call(
            _body,
            out_shape=(
                jax.ShapeDtypeStruct((2 * mr, h), jnp.float32),
                jax.ShapeDtypeStruct((2 * mr, h), jnp.float32),
                jax.ShapeDtypeStruct((2 * mr, h), jnp.float32),
            ),
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM) for _ in range(4)],
            out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM) for _ in range(3)],
            scratch_shapes=scr_shapes,
            compiler_params=pltpu.CompilerParams(collective_id=0),
            interpret=interp,
        )
        r0, r1, r2 = call(a_e[0], a_a[0], a_r[0], a_s[0])
        return r0[None], r1[None], r2[None]

    fn = jax.jit(
        jax.shard_map(
            _per_rank,
            mesh=mesh,
            in_specs=(P("tp"), P("tp"), P("tp"), P("tp")),
            out_specs=(P("tp"), P("tp"), P("tp")),
            check_vma=False,
        )
    )
    o_e, o_0, o_1 = fn(
        jax.device_put(jnp.asarray(emb_np), sp_tp),
        jax.device_put(jnp.asarray(attn_np), sp_tp),
        jax.device_put(jnp.asarray(rt_np), sp_tp),
        jax.device_put(jnp.asarray(sh_np), sp_tp),
    )
    jax.block_until_ready((o_e, o_0, o_1))
    assert ipc.races is not None and not ipc.races.races_found
    ref_emb = np.sum(emb_np.astype(np.float32), axis=0)
    ref_ag = np.concatenate(
        [
            np.sum(rt_np[:, mr : 2 * mr, :], axis=0),
            np.sum(sh_np, axis=0),
        ],
        axis=0,
    )
    for r in range(tp):
        np.testing.assert_allclose(np.asarray(o_e[r]), ref_emb, atol=0.05, rtol=0.02)
        np.testing.assert_allclose(np.asarray(o_0[r]), ref_ag, atol=0.05, rtol=0.02)
        np.testing.assert_allclose(np.asarray(o_1[r]), ref_ag, atol=0.05, rtol=0.02)


def _inproc_tp8_split_rs_zrs_ag_races() -> None:
    """Verify TP8 split `hier6` routed-RS + `slot=1` RS across aligned & `mr=24`."""
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec as P

    from vllm_torchtpu.kernels.ergo_megakernel.collectives import ErgoAllReduce

    mesh = make_ergo_tp_mesh(jax.devices("cpu"))
    sp_tp = jax.sharding.NamedSharding(mesh, P("tp"))

    def _run_split_case(r_tok: int, mr: int, row_chunk: int, seed: int) -> None:
        tp, dp_size, h = 8, 4, 1024
        rs_rows = dp_size * mr
        ar_engine = ErgoAllReduce(
            tp=tp,
            comm_mode="auto",
            slot0_rows=2 * r_tok,
            slot1_rows=r_tok,
            h=h,
            slot0_rs_rows=rs_rows,
            slot1_allow_fold=False,
        )
        sp0 = ar_engine.slot_specs[0]
        sp1 = ar_engine.slot_specs[1]
        assert sp0.mode == "hier6"
        assert sp0.rs_rows == rs_rows
        assert sp1.mode == "hier_group8"
        assert sp1.fold_factor == 1
        assert sp1.cw == sp0.zw == h // tp
        rng = np.random.default_rng(seed)
        emb_np = rng.normal(0.0, 0.25, (tp, 2 * r_tok, h)).astype(np.float32)
        attn_np = rng.normal(0.0, 0.25, (tp, r_tok, h)).astype(np.float32)
        rt_np = rng.normal(0.0, 0.25, (tp, dp_size * mr, h)).astype(np.float32)
        sh_np = rng.normal(0.0, 0.25, (tp, r_tok, h)).astype(np.float32)

        scr_specs = [
            ("z_out", pltpu.VMEM((dp_size, mr, sp0.zw), jnp.bfloat16)),
            *ar_engine.scratch_specs(),
        ]
        scr_names = [n for n, _ in scr_specs]
        scr_shapes = [s for _, s in scr_specs]
        interp = pltpu.InterpretParams(detect_races=True)

        def _body(emb_ref, att_ref, rt_ref, sh_ref, o_emb, o_ag0, o_ag1, *scr_refs):
            scr = dict(zip(scr_names, scr_refs))
            me = lax.axis_index("tp")
            barrier = pltpu.get_barrier_semaphore()
            for off in range(1, tp):
                pl.semaphore_signal(
                    barrier,
                    1,
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            pl.semaphore_wait(barrier, tp - 1)
            ar = ar_engine.bind(scr, me)
            o_emb[...] = ar.allreduce(0, emb_ref[...], jnp.bool_(True))

            def _step(si: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
                _ = ar.allreduce(1, att_ref[...], si == 0, prev_rs_only=(si > 0))
                sh_half0 = jnp.zeros((r_tok, h // 2), jnp.bfloat16)
                sh_half1 = jnp.zeros((r_tok, h // 2), jnp.bfloat16)

                def _cb0() -> None:
                    nonlocal sh_half0
                    sh_half0 = sh_ref[:, : h // 2].astype(jnp.bfloat16)

                def _cb1() -> None:
                    nonlocal sh_half1
                    sh_half1 = sh_ref[:, h // 2 :].astype(jnp.bfloat16)

                out_none = ar.reduce_scatter_to_zrs(
                    0,
                    rt_ref,
                    None,
                    scr["z_out"],
                    dp_size=dp_size,
                    mr=mr,
                    row_chunk=row_chunk,
                    prev_rs_full=(si > 0),
                    on_r0_start=_cb0,
                    on_r1_start=_cb1,
                )
                assert out_none is None
                sh_in = jnp.concatenate([sh_half0, sh_half1], axis=1)
                sh_loc = ar.reduce_scatter(
                    1, sh_in, match_slot=0, out_dtype=jnp.bfloat16
                )
                # Sample dp=1 on si=0 and dp=3 (last DP slice) on si=1.
                rt_d = lax.cond(
                    si == 0,
                    lambda: scr["z_out"][1][:r_tok],
                    lambda: scr["z_out"][3][:r_tok],
                )
                ag = ar.all_gather(
                    0, jnp.concatenate([rt_d, sh_loc], axis=0), out_dtype=jnp.bfloat16
                ).astype(jnp.float32)
                return (
                    jnp.where(si == 0, ag, carry[0]),
                    jnp.where(si == 1, ag, carry[1]),
                )

            ag0, ag1 = lax.fori_loop(
                0,
                2,
                _step,
                (
                    jnp.zeros((2 * r_tok, h), jnp.float32),
                    jnp.zeros((2 * r_tok, h), jnp.float32),
                ),
            )
            o_ag0[...] = ag0
            o_ag1[...] = ag1
            ar.drain_sends(rs_full_slots={0}, rs_only_slots={1})

        def _per_rank(a_e, a_a, a_r, a_s):
            call = pl.pallas_call(
                _body,
                out_shape=(
                    jax.ShapeDtypeStruct((2 * r_tok, h), jnp.float32),
                    jax.ShapeDtypeStruct((2 * r_tok, h), jnp.float32),
                    jax.ShapeDtypeStruct((2 * r_tok, h), jnp.float32),
                ),
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM) for _ in range(4)],
                out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM) for _ in range(3)],
                scratch_shapes=scr_shapes,
                compiler_params=pltpu.CompilerParams(collective_id=0),
                interpret=interp,
            )
            r0, r1, r2 = call(a_e[0], a_a[0], a_r[0], a_s[0])
            return r0[None], r1[None], r2[None]

        fn = jax.jit(
            jax.shard_map(
                _per_rank,
                mesh=mesh,
                in_specs=(P("tp"), P("tp"), P("tp"), P("tp")),
                out_specs=(P("tp"), P("tp"), P("tp")),
                check_vma=False,
            )
        )
        o_e, o_0, o_1 = fn(
            jax.device_put(jnp.asarray(emb_np), sp_tp),
            jax.device_put(jnp.asarray(attn_np), sp_tp),
            jax.device_put(jnp.asarray(rt_np), sp_tp),
            jax.device_put(jnp.asarray(sh_np), sp_tp),
        )
        jax.block_until_ready((o_e, o_0, o_1))
        assert ipc.races is not None and not ipc.races.races_found
        ref_emb = np.sum(emb_np.astype(np.float32), axis=0)
        ref_ag0 = np.concatenate(
            [
                np.sum(rt_np[:, mr : mr + r_tok, :], axis=0),
                np.sum(sh_np, axis=0),
            ],
            axis=0,
        )
        ref_ag1 = np.concatenate(
            [
                np.sum(rt_np[:, 3 * mr : 3 * mr + r_tok, :], axis=0),
                np.sum(sh_np, axis=0),
            ],
            axis=0,
        )
        for r in range(tp):
            np.testing.assert_allclose(
                np.asarray(o_e[r]), ref_emb, atol=0.05, rtol=0.02
            )
            np.testing.assert_allclose(
                np.asarray(o_0[r]), ref_ag0, atol=0.05, rtol=0.02
            )
            np.testing.assert_allclose(
                np.asarray(o_1[r]), ref_ag1, atol=0.05, rtol=0.02
            )

    _run_split_case(4, 8, 8, 79)
    _run_split_case(24, 24, 8, 83)


def _inproc_tp32_collectives_z_rsag_and_races() -> None:
    """Verify TP32 `hier6` (`z_rsag=True`) and `hier_group8` (`n_hosts=4`)."""
    _run_collective_suite(
        32,
        [
            ("hier_group8", 8, 4, 2, 4096, False),
            ("hier6", 8, 4, 1, 4096, False),
        ],
    )


def _inproc_tp2_wide_tile_r1_r5_parity() -> None:
    """Verify R1 and R5 parity on wide tiles (`n_tile=512 > 256`, `k_chunks=1`)."""
    cfg = _tiny_cfg(
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        moe_intermediate_size=512,
        quantization="mxfp4",
        aux_layers=(0, 4),
    )
    ckpt = _build_ckpt(cfg, seed=19)
    mesh = make_ergo_tp_mesh(jax.devices("cpu"))
    assert mesh.size == 2
    sp_rep = NamedSharding(mesh, P())
    sp_tp = NamedSharding(mesh, P("tp"))
    w_jax = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2), mesh
    )
    seq_tokens = [12, 12, 78, 199, 45, 45]
    [(ref_streams, ref_logits)] = _run_ergo_stack_cpu(cfg, ckpt, [seq_tokens])

    for ent, nbe in ((512, 3), (256, 2)):
        body_outputs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for body in ("r1", "r5"):
            step = make_ergo_decode_step(
                mesh,
                cfg,
                T=4,
                max_reqs=1,
                page_size=8,
                hier=0,
                interpret=pltpu.InterpretParams(detect_races=True),
                return_logits=True,
                k_tile=512,
                n_tile=512,
                expert_k_tile=512,
                expert_n_tile=ent,
                expert_buffer_count=nbe,
                expert_body=body,
            )
            kv = jax.device_put(
                jnp.zeros(
                    (2, cfg.num_hidden_layers, 8, 8, 1, 4, cfg.head_dim),
                    jnp.float8_e4m3fn,
                ),
                sp_tp,
            )
            pt = jax.device_put(jnp.array([[0, 1, 2, 3]], jnp.int32), sp_rep)
            # Step 0: 0 active tokens (`n_hits == 0` guard + zero-race).
            ctrl_empty = np.full((3, 8), -1, dtype=np.int32)
            nxt_e, kv, aux_e, lg_e = step(
                jax.device_put(ctrl_empty, sp_rep), pt, w_jax, kv
            )
            jax.block_until_ready((nxt_e, kv, aux_e, lg_e))
            assert ipc.races is not None and not ipc.races.races_found
            assert np.all(np.asarray(kv) == 0)
            # Step 1: 4 active tokens (`c_act >= 2` + `c_act == 1`).
            ctrl0 = np.full((3, 8), -1, dtype=np.int32)
            ctrl0[2, :] = 0
            ctrl0[0, :4] = seq_tokens[:4]
            ctrl0[1, :4] = [0, 1, 2, 3]
            nxt0, kv, aux0, lg0 = step(jax.device_put(ctrl0, sp_rep), pt, w_jax, kv)
            jax.block_until_ready((nxt0, kv, aux0, lg0))
            assert ipc.races is not None and not ipc.races.races_found
            # Step 2: 2 active tokens.
            ctrl1 = np.full((3, 8), -1, dtype=np.int32)
            ctrl1[2, :] = 0
            ctrl1[0, :2] = seq_tokens[4:6]
            ctrl1[1, :2] = [4, 5]
            nxt1, kv, aux1, lg1 = step(jax.device_put(ctrl1, sp_rep), pt, w_jax, kv)
            jax.block_until_ready((nxt1, kv, aux1, lg1))
            assert ipc.races is not None and not ipc.races.races_found
            mk_aux = np.concatenate(
                [np.asarray(aux0[0, 1, :4]), np.asarray(aux1[0, 1, :2])], axis=0
            )
            mk_lg = np.concatenate(
                [
                    np.concatenate([np.asarray(lg0[r, :4]) for r in range(2)], axis=-1),
                    np.concatenate([np.asarray(lg1[r, :2]) for r in range(2)], axis=-1),
                ],
                axis=0,
            )
            mk_nxt = np.concatenate([np.asarray(nxt0[0, :4]), np.asarray(nxt1[0, :2])])
            rel = float(
                np.linalg.norm(mk_aux - ref_streams[4])
                / (np.linalg.norm(ref_streams[4]) + 1e-8)
            )
            assert rel < 0.03, f"ent={ent} body={body} aux rel={rel:.5f}"
            max_lg_diff = float(np.max(np.abs(mk_lg - ref_logits)))
            assert max_lg_diff < 0.35, (
                f"ent={ent} body={body} logits max_diff={max_lg_diff:.5f}"
            )
            sorted_ref = np.sort(ref_logits, axis=-1)
            clear = (sorted_ref[:, -1] - sorted_ref[:, -2]) > 0.05
            assert np.array_equal(mk_nxt[clear], np.argmax(ref_logits, axis=-1)[clear])
            body_outputs[body] = (mk_aux, mk_lg, mk_nxt)

        aux_r1, lg_r1, nxt_r1 = body_outputs["r1"]
        aux_r5, lg_r5, nxt_r5 = body_outputs["r5"]
        rel_r5_r1 = float(
            np.linalg.norm(aux_r5 - aux_r1) / (np.linalg.norm(aux_r1) + 1e-8)
        )
        assert rel_r5_r1 < 1e-2, f"ent={ent} r5 vs r1 aux rel={rel_r5_r1:.6f}"
        max_r5_r1_lg = float(np.max(np.abs(lg_r5 - lg_r1)))
        assert max_r5_r1_lg < 0.05, (
            f"ent={ent} r5 vs r1 logits max_diff={max_r5_r1_lg:.6f}"
        )
        assert np.array_equal(nxt_r5, nxt_r1)


def _inproc_tp2_per_layer_kv_and_hidden() -> None:
    """Verify `per_layer_kv=True`, `two_page_tables=True`, and `return_hidden=True`
    against the stock model with distinct SWA and global block tables."""
    mesh = Mesh(np.array(jax.devices()), ("tp",))
    sp_rep = NamedSharding(mesh, P())
    sp_kv = NamedSharding(mesh, P(None, None, "tp", None, None))
    cfg = _tiny_cfg(quantization="mxfp4")
    ckpt = _build_ckpt(cfg, seed=77)
    seq_tokens = [12, 45, 78, 199, 3, 210, 88, 5, 17, 63]
    [(ref_streams, ref_logits)] = _run_ergo_stack_cpu(cfg, ckpt, [seq_tokens])
    # Final RMSNorm matches `lm.model.norm(stream, out_dtype=torch.bfloat16)`.
    fnorm_w = ckpt["norm.weight"].float().numpy()
    last_s = ref_streams[-1]
    ref_rms = last_s / np.sqrt(
        np.mean(last_s * last_s, axis=-1, keepdims=True) + cfg.rms_norm_eps
    )
    ref_hidden = (
        torch.from_numpy((ref_rms * fnorm_w).astype(np.float32))
        .to(torch.bfloat16)
        .float()
        .numpy()
    )

    w_jax = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2), mesh
    )
    step = make_ergo_decode_step(
        mesh,
        cfg,
        T=4,
        max_reqs=2,
        page_size=8,
        hier=0,
        interpret=pltpu.InterpretParams(detect_races=True),
        return_logits=True,
        return_hidden=True,
        per_layer_kv=True,
        two_page_tables=True,
        k_tile=128,
        n_tile=128,
    )
    kv_tuple = tuple(
        jax.device_put(jnp.zeros((8, 8, 2, 4, cfg.head_dim), jnp.float8_e4m3fn), sp_kv)
        for _ in range(cfg.num_hidden_layers)
    )
    # Request 0 uses SWA pages [2, 5] and global pages [4, 7]; request 1 is inactive.
    pt_swa = jax.device_put(jnp.array([[2, 5, 0, 0], [3, 6, 0, 0]], jnp.int32), sp_rep)
    pt_gl = jax.device_put(jnp.array([[4, 7, 0, 0], [1, 0, 0, 0]], jnp.int32), sp_rep)

    # Exercise full block [0..3], sub-T block [4..5], and page-crossing [6..9].
    mk_hids, mk_auxs, mk_lgs, mk_nexts = [], [], [], []
    for p_start, p_end in ((0, 4), (4, 6), (6, 10)):
        n_b = p_end - p_start
        ctrl = np.full((3, 8), -1, np.int32)
        ctrl[0, :n_b] = seq_tokens[p_start:p_end]
        ctrl[1, :n_b] = list(range(p_start, p_end))
        nxt, kv_tuple, aux, lg, hid = step(
            jax.device_put(jnp.array(ctrl), sp_rep), pt_swa, pt_gl, w_jax, kv_tuple
        )
        mk_nexts.append(np.asarray(nxt[0, :n_b]))
        mk_auxs.append(np.asarray(aux[0, :, :n_b]))
        mk_lgs.append(
            np.concatenate([np.asarray(lg[r, :n_b]) for r in range(2)], axis=-1)
        )
        mk_hids.append(np.asarray(hid[0, :n_b], dtype=np.float32))

    assert ipc.races is not None and not ipc.races.races_found

    mk_hid_all = np.concatenate(mk_hids, axis=0)
    hid_rel = float(
        np.linalg.norm(mk_hid_all - ref_hidden) / (np.linalg.norm(ref_hidden) + 1e-8)
    )
    assert hid_rel < 0.03, f"hidden rel={hid_rel:.5f}"

    for ai, lidx in enumerate(cfg.aux_layers):
        mk_a = np.concatenate([ax[ai] for ax in mk_auxs], axis=0)
        ref_a = ref_streams[lidx]
        rel = float(np.linalg.norm(mk_a - ref_a) / (np.linalg.norm(ref_a) + 1e-8))
        assert rel < 0.03, f"aux layer {lidx}: rel={rel:.5f}"

    mk_logits = np.concatenate(mk_lgs, axis=0)
    assert float(np.max(np.abs(mk_logits - ref_logits))) < 0.35
    mk_next = np.concatenate(mk_nexts, axis=0)
    sorted_ref = np.sort(ref_logits, axis=-1)
    clear = (sorted_ref[:, -1] - sorted_ref[:, -2]) > 0.05
    assert np.any(clear)
    assert np.array_equal(mk_next[clear], np.argmax(ref_logits, axis=-1)[clear])

    # SWA layers wrote both pages [2, 5]; global layers wrote both pages [4, 7].
    for li, kv_l in enumerate(kv_tuple):
        kv_np = np.asarray(kv_l)
        if cfg.is_local_layer(li):
            assert (
                np.any(kv_np[2] != 0)
                and np.any(kv_np[5] != 0)
                and np.all(kv_np[[0, 1, 3, 4, 6, 7]] == 0)
            )
        else:
            assert (
                np.any(kv_np[4] != 0)
                and np.any(kv_np[7] != 0)
                and np.all(kv_np[[0, 1, 2, 3, 5, 6]] == 0)
            )


def _inproc_tp2_layer_pt_group_parity() -> None:
    """Verify `layer_pt_group` maps each layer to its HMA group rows in a single
    `(G * max_reqs, max_pages)` SMEM page table without aliasing."""
    mesh = Mesh(np.array(jax.devices()), ("tp",))
    sp_rep = NamedSharding(mesh, P())
    sp_kv = NamedSharding(mesh, P(None, None, "tp", None, None))
    cfg = _tiny_cfg(quantization="mxfp4")
    ckpt = _build_ckpt(cfg, seed=77)
    # SWA layers (0, 2) share group 2; SWA layer 1 -> group 0; GL layer 3 -> group 1.
    pt_group = (2, 0, 2, 1)
    seqs = [
        [12, 45, 78, 199, 3, 210, 88, 5, 17, 63],
        [9, 102, 44, 15, 221, 7],
    ]
    refs = _run_ergo_stack_cpu(cfg, ckpt, seqs)
    fnorm_w = ckpt["norm.weight"].float().numpy()

    def _ref_hid(last_s: np.ndarray) -> np.ndarray:
        rms = last_s / np.sqrt(
            np.mean(last_s * last_s, axis=-1, keepdims=True) + cfg.rms_norm_eps
        )
        return (
            torch.from_numpy((rms * fnorm_w).astype(np.float32))
            .to(torch.bfloat16)
            .float()
            .numpy()
        )

    w_jax = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2), mesh
    )
    step = make_ergo_decode_step(
        mesh,
        cfg,
        T=4,
        max_reqs=2,
        page_size=8,
        hier=0,
        interpret=pltpu.InterpretParams(detect_races=True),
        return_logits=True,
        return_hidden=True,
        per_layer_kv=True,
        layer_pt_group=pt_group,
        k_tile=128,
        n_tile=128,
    )
    kv_tuple = tuple(
        jax.device_put(jnp.zeros((8, 8, 2, 4, cfg.head_dim), jnp.float8_e4m3fn), sp_kv)
        for _ in range(cfg.num_hidden_layers)
    )
    # Row layout: [g0_b0, g0_b1, g1_b0, g1_b1, g2_b0, g2_b1].
    # Assigned physical pages per layer (all disjoint across groups on seq0/seq1):
    # - group 0 (layer 1): b0=[1, 4], b1=[6]
    # - group 1 (layer 3): b0=[2, 7], b1=[5]
    # - group 2 (layers 0, 2): b0=[3, 5], b1=[1]
    pt_np = np.array(
        [
            [1, 4, 0, 0],
            [6, 0, 0, 0],
            [2, 7, 0, 0],
            [5, 0, 0, 0],
            [3, 5, 0, 0],
            [1, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    pt_dev = jax.device_put(jnp.array(pt_np), sp_rep)

    # Step 1: b0=[0..3], b1=[0..3]; Step 2: b0=[4..5], b1=[4..5]; Step 3: b0=[6..9].
    b0_hids, b0_auxs, b0_lgs, b0_nexts = [], [], [], []
    b1_hids, b1_auxs, b1_lgs = [], [], []
    for s0, s1 in (((0, 4), (0, 4)), ((4, 6), (4, 6)), ((6, 10), None)):
        ctrl = np.full((3, 8), -1, np.int32)
        n0 = s0[1] - s0[0]
        ctrl[0, :n0] = seqs[0][s0[0] : s0[1]]
        ctrl[1, :n0] = list(range(s0[0], s0[1]))
        if s1 is not None:
            n1 = s1[1] - s1[0]
            ctrl[0, 4 : 4 + n1] = seqs[1][s1[0] : s1[1]]
            ctrl[1, 4 : 4 + n1] = list(range(s1[0], s1[1]))
        nxt, kv_tuple, aux, lg, hid = step(
            jax.device_put(jnp.array(ctrl), sp_rep), pt_dev, w_jax, kv_tuple
        )
        b0_nexts.append(np.asarray(nxt[0, :n0]))
        b0_auxs.append(np.asarray(aux[0, :, :n0]))
        b0_lgs.append(
            np.concatenate([np.asarray(lg[r, :n0]) for r in range(2)], axis=-1)
        )
        b0_hids.append(np.asarray(hid[0, :n0], dtype=np.float32))
        if s1 is not None:
            n1 = s1[1] - s1[0]
            b1_auxs.append(np.asarray(aux[0, :, 4 : 4 + n1]))
            b1_lgs.append(
                np.concatenate(
                    [np.asarray(lg[r, 4 : 4 + n1]) for r in range(2)], axis=-1
                )
            )
            b1_hids.append(np.asarray(hid[0, 4 : 4 + n1], dtype=np.float32))

    assert ipc.races is not None and not ipc.races.races_found

    for b_idx, hids, auxs, lgs in (
        (0, b0_hids, b0_auxs, b0_lgs),
        (1, b1_hids, b1_auxs, b1_lgs),
    ):
        mk_h = np.concatenate(hids, axis=0)
        ref_h = _ref_hid(refs[b_idx][0][-1])
        h_rel = float(np.linalg.norm(mk_h - ref_h) / (np.linalg.norm(ref_h) + 1e-8))
        assert h_rel < 0.03, f"b={b_idx} hidden rel={h_rel:.5f}"
        for ai, lidx in enumerate(cfg.aux_layers):
            mk_a = np.concatenate([ax[ai] for ax in auxs], axis=0)
            ref_a = refs[b_idx][0][lidx]
            rel = float(np.linalg.norm(mk_a - ref_a) / (np.linalg.norm(ref_a) + 1e-8))
            assert rel < 0.03, f"b={b_idx} aux {lidx}: rel={rel:.5f}"
        mk_lg = np.concatenate(lgs, axis=0)
        max_lg_err = float(np.max(np.abs(mk_lg - refs[b_idx][1])))
        assert max_lg_err < 0.35, f"b={b_idx} logits max_err={max_lg_err:.4f}"

    ref0_logits = refs[0][1]
    mk_next = np.concatenate(b0_nexts, axis=0)
    sorted_ref = np.sort(ref0_logits, axis=-1)
    clear = (sorted_ref[:, -1] - sorted_ref[:, -2]) > 0.05
    assert np.any(clear)
    assert np.array_equal(mk_next[clear], np.argmax(ref0_logits, axis=-1)[clear])

    expected_used = {
        0: {1, 3, 5},
        1: {1, 4, 6},
        2: {1, 3, 5},
        3: {2, 5, 7},
    }
    for li, used in expected_used.items():
        kv_np = np.asarray(kv_tuple[li])
        for pg in range(8):
            if pg in used:
                assert np.any(kv_np[pg] != 0), (
                    f"layer {li} page {pg} unexpectedly empty"
                )
            else:
                assert np.all(kv_np[pg] == 0), f"layer {li} page {pg} corrupted"


def _inproc_tp2_sanity_and_margin() -> None:
    """Verify 32-prompt prompt loading, top-2 divergence margin, and aux compare."""
    import json
    import tempfile

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    repo_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts import benchmark_ergo_megakernel_m1b as m1b

    assert len(m1b._R9_GREEDY_32) == 32
    cfg = _tiny_cfg(quantization="mxfp4", aux_layers=(4,))
    ckpt = _build_ckpt(cfg, seed=13)
    mesh = make_ergo_tp_mesh(jax.devices("cpu"))
    assert mesh.size == 2
    w_jax = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2), mesh
    )
    step = make_ergo_decode_step(
        mesh,
        cfg,
        T=4,
        max_reqs=1,
        page_size=8,
        hier=0,
        interpret=pltpu.InterpretParams(detect_races=False),
        return_logits=True,
        k_tile=128,
        n_tile=128,
    )
    pt = jax.device_put(
        jnp.arange(8, dtype=jnp.int32)[None, :], NamedSharding(mesh, P())
    )
    kv = jax.device_put(
        jnp.zeros(
            (2, cfg.num_hidden_layers, 8, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        NamedSharding(mesh, P("tp")),
    )
    ctrl0 = np.full((3, 8), -1, dtype=np.int32)
    ctrl0[2, :] = 0
    ctrl0[0, :3] = [1, 2, 3]
    ctrl0[1, :3] = [0, 1, 2]
    nxt0, kv, aux0, lg0 = step(
        jax.device_put(ctrl0, NamedSharding(mesh, P())), pt, w_jax, kv
    )
    toks_obs = [int(nxt0[0, 2])]
    aux_chunks = [np.asarray(aux0[0, :, :3])]
    lg_chunks = [
        np.concatenate([np.asarray(lg0[r, 2]) for r in range(2)], axis=-1).astype(
            np.float32
        )
    ]
    pos = 3
    for _ in range(3):
        c1 = np.full((3, 8), -1, dtype=np.int32)
        c1[2, :] = 0
        c1[0, 0] = toks_obs[-1]
        c1[1, 0] = pos
        nxt1, kv, aux1, lg1 = step(
            jax.device_put(c1, NamedSharding(mesh, P())), pt, w_jax, kv
        )
        toks_obs.append(int(nxt1[0, 0]))
        aux_chunks.append(np.asarray(aux1[0, :, :1]))
        lg_chunks.append(
            np.concatenate([np.asarray(lg1[r, 0]) for r in range(2)], axis=-1).astype(
                np.float32
            )
        )
        pos += 1

    # Find runner-up at pos=1 so we verify top-2 detection in _run_greedy_sanity.
    lg_p1 = lg_chunks[1]
    top2_p1 = sorted(
        (int(i) for i in np.argpartition(lg_p1, -2)[-2:]),
        key=lambda i: (-float(lg_p1[i]), i),
    )
    assert top2_p1[0] == toks_obs[1]
    runner_up_1 = top2_p1[1]

    vocab = {f"tok{i}": i for i in range(cfg.vocab_size)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="tok0"))
    tok.pre_tokenizer = Whitespace()

    with tempfile.TemporaryDirectory() as tmpdir:
        tok_path = os.path.join(tmpdir, "tokenizer.json")
        tok.save(tok_path)
        aux_path = os.path.join(tmpdir, "stock_aux.npz")
        np.savez(
            aux_path,
            aux_layers=np.array([4], dtype=np.int32),
            aux=np.concatenate(aux_chunks, axis=1),
        )
        # Verify loading 32 prompts with embedded _R9_GREEDY_32 + overrides.
        p_jsonl = os.path.join(tmpdir, "prompts.jsonl")
        with open(p_jsonl, "w", encoding="utf-8") as f:
            for pid in m1b._R9_GREEDY_32:
                f.write(json.dumps({"id": pid, "prompt": "tok1 tok2 tok3"}) + "\n")
        loaded_32 = m1b._load_prompts(p_jsonl, max_prompts=32)
        assert len(loaded_32) == 32
        assert all(p["r9_greedy"] == m1b._R9_GREEDY_32[p["id"]] for p in loaded_32)

        prompts_test = [
            {
                "id": "p_match",
                "prompt": "tok1 tok2 tok3",
                "r9_tokens": [f"tok{t}" for t in toks_obs],
                "r9_greedy": " ".join(f"tok{t}" for t in toks_obs),
            },
            {
                "id": "p_div1",
                "prompt": "tok1 tok2 tok3",
                "r9_tokens": [f"tok{toks_obs[0]}", f"tok{runner_up_1}", "tok0", "tok0"],
                "r9_greedy": f"tok{toks_obs[0]} tok{runner_up_1} tok0 tok0",
            },
            {
                "id": "p_short",
                "prompt": "tok1 tok2 tok3",
                "r9_tokens": [f"tok{t}" for t in toks_obs[:3]],
                "r9_greedy": " ".join(f"tok{t}" for t in toks_obs[:3]),
            },
        ]
        ok, res_l, summary, aux_cmp, kv_out = m1b._run_greedy_sanity(
            mesh,
            cfg,
            w_jax,
            step,
            tok_path,
            prompts_test,
            num_pages=8,
            max_seq_pages=8,
            page_size=8,
            greedy_tokens=4,
            stock_aux_file=aux_path,
        )
        assert ok is True
        assert res_l[0]["first_token_match_r9"] is True
        assert res_l[0]["prefix_token_match_r9"] == 4
        assert res_l[0]["first_divergence"] is None
        assert res_l[1]["first_token_match_r9"] is True
        assert res_l[1]["prefix_token_match_r9"] == 1
        div1 = res_l[1]["first_divergence"]
        assert div1 is not None and div1["pos"] == 1
        assert div1["r9_is_mk_top2"] is True
        assert div1["r9_rank_in_mk"] == 2
        assert (
            abs(div1["top1_top2_margin"] - float(lg_p1[top2_p1[0]] - lg_p1[top2_p1[1]]))
            < 1e-5
        )
        assert res_l[2]["r9_tokens_len"] == 3
        assert res_l[2]["prefix_token_match_r9"] == 3
        assert res_l[2]["first_divergence"] is None
        assert summary["first_token_agree_r9"] == 3
        assert summary["exact_full_match_r9"] == 2
        assert summary["div_r9_is_top2_count"] == 1
        assert aux_cmp["status"] == "ok"
        assert aux_cmp["layers"][0]["rel_l2"] < 1e-6
        del kv_out


def _inproc_dp2_tp2_layout_d_parity_and_races() -> None:
    """Verify Layout D (dp=2, tp_a=2, ep=4) matches ref/Layout A with 0 races."""
    cfg = _tiny_cfg(
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        quantization="mxfp4",
        aux_layers=(0, 1, 4),
    )
    ckpt = _build_ckpt(cfg, seed=19)
    mesh_d = make_ergo_dp_tp_mesh(jax.devices("cpu"), dp_size=2)
    assert mesh_d.shape == {"dp": 2, "tp": 2}
    sp_dp = NamedSharding(mesh_d, P("dp"))
    sp_ep = NamedSharding(mesh_d, P(("dp", "tp")))
    w_d = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2, ep_size=4),
        mesh_d,
    )

    seqs = [
        [10, 20, 30, 40],
        [50, 60, 70, 80],
        [90, 100, 110, 120],
        [130, 140, 150, 160],
    ]
    refs = _run_ergo_stack_cpu(cfg, ckpt, seqs)

    # Case 1: max_reqs=2, T=4 -> mr=8, mr_e=16, active on BOTH DP hosts + step-2 decode.
    step_d8 = make_ergo_decode_step(
        mesh_d,
        cfg,
        T=4,
        max_reqs=2,
        page_size=8,
        comm_mode="flat",
        layout="dp4",
        interpret=pltpu.InterpretParams(detect_races=True),
        return_logits=True,
        return_expert_hits=True,
        k_tile=128,
        n_tile=128,
    )
    pt_d = jax.device_put(
        np.array(
            [
                [[0, 1, 2, 3], [4, 5, 6, 7]],
                [[0, 1, 2, 3], [4, 5, 6, 7]],
            ],
            dtype=np.int32,
        ),
        sp_dp,
    )
    kv_d = jax.device_put(
        jnp.zeros(
            (4, cfg.num_hidden_layers, 8, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_ep,
    )
    ctrl_d1 = np.full((2, 3, 8), -1, np.int32)
    ctrl_d1[0, 0, :4] = seqs[0]
    ctrl_d1[0, 0, 4:8] = seqs[1]
    ctrl_d1[0, 1, :4] = [0, 1, 2, 3]
    ctrl_d1[0, 1, 4:8] = [0, 1, 2, 3]
    ctrl_d1[1, 0, :4] = seqs[2]
    ctrl_d1[1, 0, 4:8] = seqs[3]
    ctrl_d1[1, 1, :4] = [0, 1, 2, 3]
    ctrl_d1[1, 1, 4:8] = [0, 1, 2, 3]
    nxt_d, kv_d, aux_d, lg_d, hits_d = step_d8(
        jax.device_put(jnp.array(ctrl_d1), sp_dp), pt_d, w_d, kv_d
    )
    jax.block_until_ready((nxt_d, kv_d, aux_d, lg_d, hits_d))
    assert ipc.races is not None and not ipc.races.races_found
    assert hits_d.shape == (4, cfg.num_moe_layers)

    for dp_i in range(2):
        # Ranks dp_i*2 .. dp_i*2+1 hold the 2 vocab shards for DP group dp_i.
        lg_dp = np.concatenate(
            [np.asarray(lg_d[dp_i * 2 + tr]) for tr in range(2)], axis=-1
        )
        for req_i in range(2):
            b = dp_i * 2 + req_i
            ref_streams, ref_l = refs[b]
            mk_l = lg_dp[req_i * 4 : (req_i + 1) * 4]
            assert float(np.max(np.abs(mk_l - ref_l))) < 0.25
            for ai, lidx in enumerate(cfg.aux_layers):
                mk_aux = np.asarray(aux_d[dp_i * 2, ai, req_i * 4 : (req_i + 1) * 4])
                ref_aux = ref_streams[lidx]
                rel = float(
                    np.linalg.norm(mk_aux - ref_aux) / (np.linalg.norm(ref_aux) + 1e-8)
                )
                assert rel < 0.03, f"dp={dp_i} req={b} l={lidx} rel={rel:.5f}"
            sorted_ref = np.sort(ref_l, axis=-1)
            clear = (sorted_ref[:, -1] - sorted_ref[:, -2]) > 0.05
            assert np.array_equal(
                np.asarray(nxt_d[dp_i * 2, req_i * 4 : (req_i + 1) * 4])[clear],
                np.argmax(ref_l, axis=-1)[clear],
            )
            assert np.array_equal(
                np.asarray(nxt_d[dp_i * 2, req_i * 4 : (req_i + 1) * 4]),
                np.asarray(nxt_d[dp_i * 2 + 1, req_i * 4 : (req_i + 1) * 4]),
            )

    # Multi-step decode at pos=4 reusing kv_d across both DP groups vs Layout A.
    mesh_a = make_ergo_tp_mesh(jax.devices("cpu"))
    sp_rep_a = NamedSharding(mesh_a, P())
    sp_tp_a = NamedSharding(mesh_a, P("tp"))
    w_a = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=4), mesh_a
    )
    step_a = make_ergo_decode_step(
        mesh_a,
        cfg,
        T=4,
        max_reqs=4,
        page_size=8,
        comm_mode="flat",
        layout="tp",
        interpret=pltpu.InterpretParams(detect_races=False),
        return_logits=True,
        k_tile=128,
        n_tile=128,
    )
    pt_a = jax.device_put(np.arange(16, dtype=np.int32).reshape(4, 4), sp_rep_a)
    kv_a = jax.device_put(
        jnp.zeros(
            (4, cfg.num_hidden_layers, 16, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_tp_a,
    )
    ctrl_a1 = np.full((3, 16), -1, np.int32)
    for b in range(4):
        ctrl_a1[0, b * 4 : (b + 1) * 4] = seqs[b]
        ctrl_a1[1, b * 4 : (b + 1) * 4] = [0, 1, 2, 3]
    nxt_a1, kv_a, _, _ = step_a(
        jax.device_put(jnp.array(ctrl_a1), sp_rep_a), pt_a, w_a, kv_a
    )
    seqs_p4 = [[*s, int(nxt_a1[0, b * 4 + 3])] for b, s in enumerate(seqs)]
    ctrl_a2 = np.full((3, 16), -1, np.int32)
    ctrl_d2 = np.full((2, 3, 8), -1, np.int32)
    for b in range(4):
        ctrl_a2[0, b * 4] = seqs_p4[b][4]
        ctrl_a2[1, b * 4] = 4
        dp_i, req_i = b // 2, b % 2
        ctrl_d2[dp_i, 0, req_i * 4] = seqs_p4[b][4]
        ctrl_d2[dp_i, 1, req_i * 4] = 4
    nxt_a2, _, aux_a2, lg_a2 = step_a(
        jax.device_put(jnp.array(ctrl_a2), sp_rep_a), pt_a, w_a, kv_a
    )
    nxt_d2, _, aux_d2, lg_d2, _ = step_d8(
        jax.device_put(jnp.array(ctrl_d2), sp_dp), pt_d, w_d, kv_d
    )
    jax.block_until_ready((nxt_d2, aux_d2, lg_d2))
    assert ipc.races is not None and not ipc.races.races_found
    for b in range(4):
        dp_i, req_i = b // 2, b % 2
        lg_a_row = np.concatenate(
            [np.asarray(lg_a2[r, b * 4]) for r in range(4)], axis=-1
        )
        lg_d_row = np.concatenate(
            [np.asarray(lg_d2[dp_i * 2 + tr, req_i * 4]) for tr in range(2)], axis=-1
        )
        assert float(np.max(np.abs(lg_d_row - lg_a_row))) < 0.25
        rel_da = float(
            np.linalg.norm(
                np.asarray(aux_d2[dp_i * 2, -1, req_i * 4])
                - np.asarray(aux_a2[0, -1, b * 4])
            )
            / (np.linalg.norm(np.asarray(aux_a2[0, -1, b * 4])) + 1e-8)
        )
        assert rel_da < 0.03, f"step2 b={b} aux_d vs aux_a rel={rel_da:.5f}"
        assert int(nxt_d2[dp_i * 2, req_i * 4]) == int(nxt_a2[0, b * 4])

    # Case 2: mr=24, mr_e=48 (chunks_per_dp=3 > 1) covering idle DP + multi-chunk
    # Z-gather/Z-RS/expert reads (_read_expert_x_chunk, _pack_rs_chunk, _sum_rs_chunk).
    step_d24 = make_ergo_decode_step(
        mesh_d,
        cfg,
        T=4,
        max_reqs=6,
        page_size=8,
        comm_mode="flat",
        layout="dp4",
        interpret=pltpu.InterpretParams(detect_races=True),
        return_logits=True,
        k_tile=128,
        n_tile=128,
    )
    pt_d24 = jax.device_put(
        np.broadcast_to(np.arange(24, dtype=np.int32).reshape(1, 6, 4), (2, 6, 4)),
        sp_dp,
    )
    kv_d24_a = jax.device_put(
        jnp.zeros(
            (4, cfg.num_hidden_layers, 24, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_ep,
    )
    ctrl_idle = np.full((2, 3, 24), -1, np.int32)
    ctrl_idle[0, 0, :4] = seqs[0]
    ctrl_idle[0, 1, :4] = [0, 1, 2, 3]
    ctrl_idle[0, 0, 4:8] = seqs[1]
    ctrl_idle[0, 1, 4:8] = [0, 1, 2, 3]
    nxt_id, kv_id, aux_id, lg_id = step_d24(
        jax.device_put(jnp.array(ctrl_idle), sp_dp), pt_d24, w_d, kv_d24_a
    )
    jax.block_until_ready((nxt_id, kv_id, aux_id, lg_id))
    assert ipc.races is not None and not ipc.races.races_found
    lg_id0 = np.concatenate([np.asarray(lg_id[tr]) for tr in range(2)], axis=-1)
    assert float(np.max(np.abs(lg_id0[:4] - refs[0][1]))) < 0.25
    assert float(np.max(np.abs(lg_id0[4:8] - refs[1][1]))) < 0.25

    # Empty control (`n_hits == 0`, `total_wr_rows == 0`) on DP4 leaves KV unchanged.
    kv_id_before = np.asarray(kv_id).copy()
    nxt_ed, kv_id, aux_ed, lg_ed = step_d24(
        jax.device_put(np.full((2, 3, 24), -1, np.int32), sp_dp), pt_d24, w_d, kv_id
    )
    jax.block_until_ready((nxt_ed, kv_id, aux_ed, lg_ed))
    assert ipc.races is not None and not ipc.races.races_found
    assert np.array_equal(np.asarray(kv_id), kv_id_before)

    kv_d24_b = jax.device_put(
        jnp.zeros(
            (4, cfg.num_hidden_layers, 24, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_ep,
    )
    ctrl_d24 = np.full((2, 3, 24), -1, np.int32)
    # Active slots across all 3 row_chunk=8 blocks on both DP hosts.
    d24_map = (
        (0, 0, 0),
        (0, 1, 1),
        (0, 3, 2),
        (0, 5, 3),
        (1, 0, 1),
        (1, 3, 3),
        (1, 5, 0),
    )
    for dp_i, req_i, ref_i in d24_map:
        r0 = req_i * 4
        ctrl_d24[dp_i, 0, r0 : r0 + 4] = seqs[ref_i]
        ctrl_d24[dp_i, 1, r0 : r0 + 4] = [0, 1, 2, 3]
    nxt_24, _, aux_24, lg_24 = step_d24(
        jax.device_put(jnp.array(ctrl_d24), sp_dp), pt_d24, w_d, kv_d24_b
    )
    jax.block_until_ready((nxt_24, aux_24, lg_24))
    assert ipc.races is not None and not ipc.races.races_found
    for dp_i, req_i, ref_i in d24_map:
        r0 = req_i * 4
        lg_sl = np.concatenate(
            [np.asarray(lg_24[dp_i * 2 + tr, r0 : r0 + 4]) for tr in range(2)],
            axis=-1,
        )
        assert float(np.max(np.abs(lg_sl - refs[ref_i][1]))) < 0.25
        for ai, lidx in enumerate(cfg.aux_layers):
            mk_aux = np.asarray(aux_24[dp_i * 2, ai, r0 : r0 + 4])
            ref_aux = refs[ref_i][0][lidx]
            rel = float(
                np.linalg.norm(mk_aux - ref_aux) / (np.linalg.norm(ref_aux) + 1e-8)
            )
            assert rel < 0.03, f"d24 dp={dp_i} req={req_i} l={lidx} rel={rel:.5f}"

    step_d_skip = make_ergo_decode_step(
        mesh_d,
        cfg,
        T=4,
        max_reqs=2,
        page_size=8,
        comm_mode="flat",
        layout="dp4",
        skip_comm=True,
        uniform_routing=True,
        interpret=pltpu.InterpretParams(detect_races=True),
        return_logits=False,
        return_expert_hits=True,
        k_tile=128,
        n_tile=128,
    )
    kv_sk = jax.device_put(
        jnp.zeros(
            (4, cfg.num_hidden_layers, 8, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_ep,
    )
    nxt_sk, _, aux_sk, _, hits_sk = step_d_skip(
        jax.device_put(jnp.array(ctrl_d1), sp_dp), pt_d, w_d, kv_sk
    )
    jax.block_until_ready((nxt_sk, aux_sk, hits_sk))
    assert ipc.races is not None and not ipc.races.races_found
    assert np.all(np.isfinite(np.asarray(aux_sk)))
    assert np.all(np.asarray(hits_sk) == cfg.num_experts // 4)


def _inproc_dp2_tp2_uniform_skip_comm_hits_parity() -> None:
    """Verify uniform_routing hits parity under skip_comm and sharded DP4 loading."""
    import json
    import tempfile

    import safetensors.torch as st_torch

    cfg = ErgoMegakernelConfig(
        vocab_size=512,
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        local_attention_window=128,
        global_attention_every_n_layers=2,
        num_dense_blocks=1,
        first_dense_intermediate_size=512,
        num_experts=32,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        shared_intermediate_size=256,
        quantization="mxfp4",
        aux_layers=(4,),
    )
    ckpt = _build_ckpt(cfg, seed=23)
    mesh_d = make_ergo_dp_tp_mesh(jax.devices("cpu"), dp_size=2)
    sp_dp = NamedSharding(mesh_d, P("dp"))
    sp_ep = NamedSharding(mesh_d, P(("dp", "tp")))
    w_ref_np = prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2, ep_size=4)
    w_d = shard_weights_on_mesh(w_ref_np, mesh_d)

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
        w_loaded = load_ergo_mxfp4_safetensors_sharded(
            tmpdir, mesh_d, cfg, num_workers=2
        )
        for k, arr_ref in w_d.items():
            assert np.array_equal(
                np.asarray(w_loaded[k]).astype(np.float32),
                np.asarray(arr_ref).astype(np.float32),
            ), f"dp4 safetensors mismatch on {k}"

    pt_u = jax.device_put(np.zeros((2, 1, 4), dtype=np.int32), sp_dp)
    ctrl_u = np.full((2, 3, 8), -1, dtype=np.int32)
    ctrl_u[:, 0, :4] = [10, 20, 30, 40]
    ctrl_u[:, 1, :4] = [0, 1, 2, 3]
    ctrl_dev = jax.device_put(jnp.array(ctrl_u), sp_dp)

    hits_pair: list[np.ndarray] = []
    for sk_flag in (False, True):
        step_u = make_ergo_decode_step(
            mesh_d,
            cfg,
            T=4,
            max_reqs=1,
            page_size=8,
            comm_mode="flat",
            layout="dp4",
            skip_comm=sk_flag,
            uniform_routing=True,
            interpret=pltpu.InterpretParams(detect_races=True),
            return_logits=False,
            return_expert_hits=True,
            k_tile=128,
            n_tile=128,
        )
        kv_u = jax.device_put(
            jnp.zeros(
                (4, cfg.num_hidden_layers, 4, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
            ),
            sp_ep,
        )
        nxt_u, _, aux_u, _, hits_u = step_u(ctrl_dev, pt_u, w_d, kv_u)
        jax.block_until_ready((nxt_u, aux_u, hits_u))
        assert ipc.races is not None and not ipc.races.races_found
        hits_pair.append(np.asarray(hits_u))

    assert np.array_equal(hits_pair[0], hits_pair[1])
    assert np.all(hits_pair[0] == 4)

    # Non-uniform skip_comm on DP4 routes each dp_idx into its own slot without races.
    ctrl_dp1 = np.full((2, 3, 8), -1, dtype=np.int32)
    ctrl_dp1[1, 0, :4] = [10, 20, 30, 40]
    ctrl_dp1[1, 1, :4] = [0, 1, 2, 3]
    ctrl_dp1_dev = jax.device_put(jnp.array(ctrl_dp1), sp_dp)
    aux_nu_pair: list[np.ndarray] = []
    hits_nu_pair: list[np.ndarray] = []
    for eb in ("r1", "r5"):
        step_nu_sk = make_ergo_decode_step(
            mesh_d,
            cfg,
            T=4,
            max_reqs=1,
            page_size=8,
            comm_mode="flat",
            layout="dp4",
            skip_comm=True,
            uniform_routing=False,
            expert_body=eb,
            interpret=pltpu.InterpretParams(detect_races=True),
            return_logits=False,
            return_expert_hits=True,
            k_tile=128,
            n_tile=128,
        )
        kv_nu_sk = jax.device_put(
            jnp.zeros(
                (4, cfg.num_hidden_layers, 4, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
            ),
            sp_ep,
        )
        nxt_s, _, aux_s, _, hits_s = step_nu_sk(ctrl_dp1_dev, pt_u, w_d, kv_nu_sk)
        jax.block_until_ready((nxt_s, aux_s, hits_s))
        assert ipc.races is not None and not ipc.races.races_found
        aux_nu_pair.append(np.asarray(aux_s))
        hits_nu_pair.append(np.asarray(hits_s))

    assert np.all(hits_nu_pair[0][:2] == 0)
    assert np.any(hits_nu_pair[0][2:] > 0)
    assert np.array_equal(hits_nu_pair[0], hits_nu_pair[1])
    assert np.all(np.isfinite(aux_nu_pair[1]))
    aux_r1_dp1 = aux_nu_pair[0][2:, :, :4].astype(np.float32)
    aux_r5_dp1 = aux_nu_pair[1][2:, :, :4].astype(np.float32)
    assert float(np.linalg.norm(aux_r5_dp1)) > 0.0
    rel_l2 = float(
        np.linalg.norm(aux_r5_dp1 - aux_r1_dp1)
        / max(float(np.linalg.norm(aux_r1_dp1)), 1e-6)
    )
    assert rel_l2 < 1e-2, f"non-uniform dp4 skip_comm r5 vs r1 rel_l2={rel_l2}"


def _inproc_dp2_tp2_per_layer_kv_and_hidden() -> None:
    """Verify `layout='dp4'` + `per_layer_kv=True` + `layer_kv_pool` +
    `two_page_tables=True` + `return_hidden=True` with idle DP host and zero races."""
    cfg = _tiny_cfg(
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        quantization="mxfp4",
        aux_layers=(0, 1, 4),
    )
    ckpt = _build_ckpt(cfg, seed=19)
    mesh_d = make_ergo_dp_tp_mesh(jax.devices("cpu"), dp_size=2)
    sp_dp = NamedSharding(mesh_d, P("dp"))
    sp_kv = NamedSharding(mesh_d, P("dp", None, "tp", None, None))
    w_d = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2, ep_size=4),
        mesh_d,
    )
    seqs = [
        [10, 20, 30, 40, 50, 60],
        [50, 60, 70, 80, 90, 100],
    ]
    refs = _run_ergo_stack_cpu(cfg, ckpt, seqs)
    fnorm_w = ckpt["norm.weight"].float().numpy()

    def _ref_hid(last_s: np.ndarray) -> np.ndarray:
        rms = last_s / np.sqrt(
            np.mean(last_s * last_s, axis=-1, keepdims=True) + cfg.rms_norm_eps
        )
        return (
            torch.from_numpy((rms * fnorm_w).astype(np.float32))
            .to(torch.bfloat16)
            .float()
            .numpy()
        )

    step = make_ergo_decode_step(
        mesh_d,
        cfg,
        T=4,
        max_reqs=2,
        page_size=8,
        comm_mode="flat",
        layout="dp4",
        interpret=pltpu.InterpretParams(detect_races=True),
        return_logits=False,
        return_hidden=True,
        per_layer_kv=True,
        layer_kv_pool=(0, 1, 2, 3),
        two_page_tables=True,
        k_tile=128,
        n_tile=128,
    )
    # 1 KV pool per layer (layers 0,1,2 are local SWA; layer 3 is global).
    # Each pool has 8 pages per DP group (16 total along axis 0).
    kv_tuple = tuple(
        jax.device_put(jnp.zeros((16, 8, 2, 4, cfg.head_dim), jnp.float8_e4m3fn), sp_kv)
        for _ in range(cfg.num_hidden_layers)
    )
    pt_swa = jax.device_put(
        np.array(
            [[[2, 5, 0, 0], [3, 6, 0, 0]], [[1, 4, 0, 0], [7, 0, 0, 0]]], np.int32
        ),
        sp_dp,
    )
    pt_gl = jax.device_put(
        np.array(
            [[[4, 7, 0, 0], [1, 2, 0, 0]], [[0, 3, 0, 0], [5, 6, 0, 0]]], np.int32
        ),
        sp_dp,
    )

    # Step 1: DP0 active (req 0), DP1 completely idle (ctrl=-1).
    ctrl1 = np.full((2, 3, 8), -1, np.int32)
    ctrl1[0, 0, :4] = seqs[0][:4]
    ctrl1[0, 1, :4] = [0, 1, 2, 3]
    nxt1, kv_tuple, aux1, _, hid1 = step(
        jax.device_put(jnp.array(ctrl1), sp_dp), pt_swa, pt_gl, w_d, kv_tuple
    )
    jax.block_until_ready((nxt1, aux1, hid1))
    assert ipc.races is not None and not ipc.races.races_found
    for kv_p in kv_tuple:
        kv_np = np.asarray(kv_p)
        # DP1 pages [8..15] must remain bitwise zero while DP1 is idle.
        assert np.all(kv_np[8:] == 0)

    # Step 2: DP0 continues seqs[0] at pos=[4, 5], while DP1 runs seqs[1] at pos=[0..3].
    ctrl2 = np.full((2, 3, 8), -1, np.int32)
    ctrl2[0, 0, :2] = seqs[0][4:6]
    ctrl2[0, 1, :2] = [4, 5]
    ctrl2[1, 0, :4] = seqs[1][:4]
    ctrl2[1, 1, :4] = [0, 1, 2, 3]
    nxt2, kv_tuple, aux2, _, hid2 = step(
        jax.device_put(jnp.array(ctrl2), sp_dp), pt_swa, pt_gl, w_d, kv_tuple
    )
    jax.block_until_ready((nxt2, aux2, hid2))
    assert ipc.races is not None and not ipc.races.races_found

    # Check DP0 hidden across steps 1+2 and DP1 hidden in step 2.
    mk_hid0 = np.concatenate(
        [
            np.asarray(hid1[0, :4], dtype=np.float32),
            np.asarray(hid2[0, :2], dtype=np.float32),
        ],
        axis=0,
    )
    ref_hid0 = _ref_hid(refs[0][0][-1])
    rel0 = float(np.linalg.norm(mk_hid0 - ref_hid0) / (np.linalg.norm(ref_hid0) + 1e-8))
    assert rel0 < 0.03, f"dp0 hidden rel={rel0:.5f}"

    mk_hid1 = np.asarray(hid2[2, :4], dtype=np.float32)
    ref_hid1 = _ref_hid(refs[1][0][-1][:4])
    rel1 = float(np.linalg.norm(mk_hid1 - ref_hid1) / (np.linalg.norm(ref_hid1) + 1e-8))
    assert rel1 < 0.03, f"dp1 hidden rel={rel1:.5f}"

    for ai, lidx in enumerate(cfg.aux_layers):
        mk_a0 = np.concatenate(
            [np.asarray(aux1[0, ai, :4]), np.asarray(aux2[0, ai, :2])], axis=0
        )
        rel_a0 = float(
            np.linalg.norm(mk_a0 - refs[0][0][lidx])
            / (np.linalg.norm(refs[0][0][lidx]) + 1e-8)
        )
        assert rel_a0 < 0.03, f"dp0 aux l={lidx} rel={rel_a0:.5f}"

        mk_a1 = np.asarray(aux2[2, ai, :4])
        rel_a1 = float(
            np.linalg.norm(mk_a1 - refs[1][0][lidx][:4])
            / (np.linalg.norm(refs[1][0][lidx][:4]) + 1e-8)
        )
        assert rel_a1 < 0.03, f"dp1 aux l={lidx} rel={rel_a1:.5f}"

    # Verify SWA pools [0,1,2] vs global pool 3 only populated active request pages.
    for si in range(3):
        kv_swa = np.asarray(kv_tuple[si])
        assert np.any(kv_swa[2, :4] != 0)
        assert np.all(kv_swa[4, :4] == 0)  # global page 4 untouched in SWA pools
        assert np.any(kv_swa[8 + 1, :4] != 0)  # DP1 req 0 SWA page 1
    kv_g = np.asarray(kv_tuple[3])
    assert np.any(kv_g[4, :4] != 0)
    assert np.all(kv_g[2, :4] == 0)  # SWA page 2 untouched in global pool
    assert np.any(kv_g[8 + 0, :4] != 0)  # DP1 req 0 global page 0


def _inproc_dp2_tp2_layer_pt_group_parity() -> None:
    """Verify `layout='dp4'` + `per_layer_kv=True` + `layer_pt_group` with idle DP
    host, disjoint per-group physical pages, and zero races."""
    cfg = _tiny_cfg(
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        quantization="mxfp4",
        aux_layers=(0, 1, 4),
    )
    ckpt = _build_ckpt(cfg, seed=19)
    mesh_d = make_ergo_dp_tp_mesh(jax.devices("cpu"), dp_size=2)
    sp_dp = NamedSharding(mesh_d, P("dp"))
    sp_kv = NamedSharding(mesh_d, P("dp", None, "tp", None, None))
    w_d = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2, ep_size=4),
        mesh_d,
    )
    seqs = [
        [10, 20, 30, 40, 50, 60],
        [50, 60, 70, 80, 90, 100],
    ]
    refs = _run_ergo_stack_cpu(cfg, ckpt, seqs)
    step = make_ergo_decode_step(
        mesh_d,
        cfg,
        T=4,
        max_reqs=2,
        page_size=8,
        comm_mode="flat",
        layout="dp4",
        interpret=pltpu.InterpretParams(detect_races=True),
        return_logits=False,
        return_hidden=True,
        per_layer_kv=True,
        layer_kv_pool=(0, 1, 2, 3),
        layer_pt_group=(2, 0, 2, 1),
        k_tile=128,
        n_tile=128,
    )
    kv_tuple = tuple(
        jax.device_put(jnp.zeros((16, 8, 2, 4, cfg.head_dim), jnp.float8_e4m3fn), sp_kv)
        for _ in range(cfg.num_hidden_layers)
    )
    # Shape: (dp_size=2, G * max_reqs = 6, max_pages=4).
    pt_dp = jax.device_put(
        np.array(
            [
                [
                    [2, 0, 0, 0],
                    [1, 0, 0, 0],
                    [5, 0, 0, 0],
                    [3, 0, 0, 0],
                    [4, 0, 0, 0],
                    [7, 0, 0, 0],
                ],
                [
                    [1, 0, 0, 0],
                    [2, 0, 0, 0],
                    [3, 0, 0, 0],
                    [4, 0, 0, 0],
                    [6, 0, 0, 0],
                    [5, 0, 0, 0],
                ],
            ],
            np.int32,
        ),
        sp_dp,
    )
    ctrl1 = np.full((2, 3, 8), -1, np.int32)
    ctrl1[0, 0, :4] = seqs[0][:4]
    ctrl1[0, 1, :4] = [0, 1, 2, 3]
    nxt1, kv_tuple, aux1, _, hid1 = step(
        jax.device_put(jnp.array(ctrl1), sp_dp), pt_dp, w_d, kv_tuple
    )
    jax.block_until_ready((nxt1, aux1, hid1))
    assert ipc.races is not None and not ipc.races.races_found
    for kv_p in kv_tuple:
        assert np.all(np.asarray(kv_p)[8:] == 0)

    ctrl2 = np.full((2, 3, 8), -1, np.int32)
    ctrl2[0, 0, :2] = seqs[0][4:6]
    ctrl2[0, 1, :2] = [4, 5]
    ctrl2[1, 0, :4] = seqs[1][:4]
    ctrl2[1, 1, :4] = [0, 1, 2, 3]
    nxt2, kv_tuple, aux2, _, hid2 = step(
        jax.device_put(jnp.array(ctrl2), sp_dp), pt_dp, w_d, kv_tuple
    )
    jax.block_until_ready((nxt2, aux2, hid2))
    assert ipc.races is not None and not ipc.races.races_found

    for ai, lidx in enumerate(cfg.aux_layers):
        mk_a0 = np.concatenate(
            [np.asarray(aux1[0, ai, :4]), np.asarray(aux2[0, ai, :2])], axis=0
        )
        rel_a0 = float(
            np.linalg.norm(mk_a0 - refs[0][0][lidx])
            / (np.linalg.norm(refs[0][0][lidx]) + 1e-8)
        )
        assert rel_a0 < 0.03, f"dp0 aux l={lidx} rel={rel_a0:.5f}"
        mk_a1 = np.asarray(aux2[2, ai, :4])
        rel_a1 = float(
            np.linalg.norm(mk_a1 - refs[1][0][lidx][:4])
            / (np.linalg.norm(refs[1][0][lidx][:4]) + 1e-8)
        )
        assert rel_a1 < 0.03, f"dp1 aux l={lidx} rel={rel_a1:.5f}"

    # Verify DP0/DP1 wrote strictly to each layer's assigned group page.
    dp_used = {0: (4, 6), 1: (2, 1), 2: (4, 6), 3: (5, 3)}
    for li, (p0, p1) in dp_used.items():
        kv_np = np.asarray(kv_tuple[li])
        for pg in range(8):
            if pg == p0:
                assert np.any(kv_np[pg, :4] != 0)
            else:
                assert np.all(kv_np[pg] == 0)
            if pg == p1:
                assert np.any(kv_np[8 + pg, :4] != 0)
            else:
                assert np.all(kv_np[8 + pg] == 0)


def _inproc_dp2_tp2_rsag_overlap_parity() -> None:
    """Verify Layout D split `sh_part` RS + Z-RS overlap (`rsag` mode) & zero races."""
    from vllm_torchtpu.kernels.ergo_megakernel.collectives import ErgoAllReduce

    cfg = _tiny_cfg(
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        quantization="mxfp4",
        aux_layers=(0, 1, 4),
    )
    assert not ErgoAllReduce.is_flat_mode(tp=2, h=512, comm_mode="rsag")
    ckpt = _build_ckpt(cfg, seed=29)
    mesh_d = make_ergo_dp_tp_mesh(jax.devices("cpu"), dp_size=2)
    assert mesh_d.shape == {"dp": 2, "tp": 2}
    sp_dp = NamedSharding(mesh_d, P("dp"))
    sp_ep = NamedSharding(mesh_d, P(("dp", "tp")))
    w_d = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2, ep_size=4),
        mesh_d,
    )
    seqs = [
        [10, 20, 30, 40, 50],
        [60, 70, 80, 90, 100],
    ]
    refs = _run_ergo_stack_cpu(cfg, ckpt, seqs)
    interp = pltpu.InterpretParams(detect_races=True)
    step = make_ergo_decode_step(
        mesh_d,
        cfg,
        T=4,
        max_reqs=1,
        page_size=8,
        comm_mode="rsag",
        layout="dp4",
        interpret=interp,
        return_logits=True,
        k_tile=128,
        n_tile=128,
    )
    pt_d = jax.device_put(np.array([[[0, 1, 2, 3]], [[0, 1, 2, 3]]], np.int32), sp_dp)
    kv_d = jax.device_put(
        jnp.zeros(
            (4, cfg.num_hidden_layers, 8, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
        ),
        sp_ep,
    )
    ctrl1 = np.full((2, 3, 8), -1, np.int32)
    ctrl1[0, 0, :4] = seqs[0][:4]
    ctrl1[0, 1, :4] = [0, 1, 2, 3]
    ctrl1[1, 0, :4] = seqs[1][:4]
    ctrl1[1, 1, :4] = [0, 1, 2, 3]
    nxt1, kv_d, aux1, lg1 = step(
        jax.device_put(jnp.array(ctrl1), sp_dp), pt_d, w_d, kv_d
    )
    jax.block_until_ready((nxt1, kv_d, aux1, lg1))
    assert ipc.races is not None and not ipc.races.races_found

    ctrl2 = np.full((2, 3, 8), -1, np.int32)
    ctrl2[0, 0, 0] = seqs[0][4]
    ctrl2[0, 1, 0] = 4
    ctrl2[1, 0, 0] = seqs[1][4]
    ctrl2[1, 1, 0] = 4
    nxt2, kv_d, aux2, lg2 = step(
        jax.device_put(jnp.array(ctrl2), sp_dp), pt_d, w_d, kv_d
    )
    jax.block_until_ready((nxt2, aux2, lg2))
    assert ipc.races is not None and not ipc.races.races_found

    for dp_i in range(2):
        ref_streams, ref_l = refs[dp_i]
        lg_step1 = np.concatenate(
            [np.asarray(lg1[dp_i * 2 + tr]) for tr in range(2)], axis=-1
        )
        assert float(np.max(np.abs(lg_step1[:4] - ref_l[:4]))) < 0.25
        lg_step2 = np.concatenate(
            [np.asarray(lg2[dp_i * 2 + tr]) for tr in range(2)], axis=-1
        )
        assert float(np.max(np.abs(lg_step2[:1] - ref_l[4:5]))) < 0.25
        for ai, lidx in enumerate(cfg.aux_layers):
            mk_a = np.concatenate(
                [
                    np.asarray(aux1[dp_i * 2, ai, :4]),
                    np.asarray(aux2[dp_i * 2, ai, :1]),
                ],
                axis=0,
            )
            rel_a = float(
                np.linalg.norm(mk_a - ref_streams[lidx])
                / (np.linalg.norm(ref_streams[lidx]) + 1e-8)
            )
            assert rel_a < 0.03, f"dp{dp_i} aux l={lidx} rel={rel_a:.5f}"


def _inproc_tp2_kv_burst_and_split_pt_parity() -> None:
    """Verify multi-page NoPE KV burst (`kv_burst_pages=4`), narrow modulo
    `pt_swa`, and wide `pt_gl` with disjoint `layer_pt_group` + `detect_races=True`."""
    mesh = Mesh(np.array(jax.devices()), ("tp",))
    sp_rep = NamedSharding(mesh, P())
    sp_kv = NamedSharding(mesh, P(None, None, "tp", None, None))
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
        aux_layers=(0, 1, 4),
    )
    ckpt = _build_ckpt(cfg, seed=19)
    # Give router logits clear margin so BF16 vs MXFP4 quantization never flips ties.
    for li in range(cfg.num_dense_blocks, cfg.num_hidden_layers):
        ckpt[f"layers.{li}.feed_forward.router_bias"] = (
            torch.linspace(0.8, -0.8, cfg.num_experts, dtype=torch.float32)
            + 0.05 * ckpt[f"layers.{li}.feed_forward.router_bias"]
        )
    w_jax = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2), mesh
    )
    # seq0 advances 44 tokens (pages 0..5 -> wraps modulo 4 in pt_swa, hits
    # n_full=1 + n_tail=1 on global kv_burst_pages=4), while seq1 enters at pos=0.
    seq0 = [((i * 17 + 5) % 240) + 1 for i in range(44)]
    seq1 = [9, 102, 44, 15, 221, 7]
    refs = _run_ergo_stack_cpu(cfg, ckpt, [seq0, seq1])
    fnorm_w = ckpt["norm.weight"].float().numpy()

    def _ref_hid(last_s: np.ndarray) -> np.ndarray:
        rms = last_s / np.sqrt(
            np.mean(last_s * last_s, axis=-1, keepdims=True) + cfg.rms_norm_eps
        )
        return (
            torch.from_numpy((rms * fnorm_w).astype(np.float32))
            .to(torch.bfloat16)
            .float()
            .numpy()
        )

    # Disjoint SWA/GL groups: SWA layers (0,2)->group 2; GL layers 1->0, 3->1.
    # G_swa = 1, G_gl = 2; swa_width = swa_page_table_width(8, 4, 8) = 4 < 16.
    pt_group = (2, 0, 2, 1)
    swa_w = swa_page_table_width(cfg.local_attention_window, 4, 8)
    assert swa_w == 4
    step = make_ergo_decode_step(
        mesh,
        cfg,
        T=4,
        max_reqs=2,
        page_size=8,
        kv_burst_pages=4,
        hier=0,
        interpret=pltpu.InterpretParams(detect_races=True),
        return_logits=True,
        return_hidden=True,
        per_layer_kv=True,
        layer_kv_pool=(0, 1, 2, 3),
        two_page_tables=True,
        layer_pt_group=pt_group,
        k_tile=128,
        n_tile=128,
    )
    kv_tuple = tuple(
        jax.device_put(jnp.zeros((16, 8, 2, 4, cfg.head_dim), jnp.float8_e4m3fn), sp_kv)
        for _ in range(cfg.num_hidden_layers)
    )
    # Wide logical page tables for seq0/seq1 per layer group.
    swa_full_b0 = [2, 5, 9, 12, 1, 7, 14, 3, 6, 10, 4, 8, 11, 13, 15, 0]
    swa_full_b1 = [13, 11, 8, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    pt_gl_np = np.array(
        [
            [3, 7, 11, 15, 2, 6, 10, 14, 1, 5, 9, 13, 0, 4, 8, 12],
            [12, 8, 4, 0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15],
            [14, 10, 6, 2, 15, 11, 7, 3, 12, 8, 4, 0, 13, 9, 5, 1],
            [1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14],
        ],
        dtype=np.int32,
    )
    pt_gl_dev = jax.device_put(jnp.array(pt_gl_np), sp_rep)

    def _pack_swa(pos0: int, pos1: int) -> jax.Array:
        arr = np.zeros((2, swa_w), dtype=np.int32)
        for bi, (p_val, full_row) in enumerate(
            ((pos0, swa_full_b0), (pos1, swa_full_b1))
        ):
            if p_val < 0:
                continue
            s_pg = max(0, p_val - (cfg.local_attention_window - 1)) // 8
            for c in range(swa_w):
                off = (c - s_pg) % swa_w
                arr[bi, c] = full_row[min(s_pg + off, len(full_row) - 1)]
        return jax.device_put(jnp.array(arr), sp_rep)

    b0_hids, b0_auxs, b0_lgs, b0_nexts = [], [], [], []
    b1_hids, b1_auxs, b1_lgs = [], [], []
    # 11 chunks of T=4 for seq0 (0..43); seq1 enters in chunks 9 (0..3) and 10 (4..5).
    for c_idx in range(11):
        p0 = c_idx * 4
        p1 = 0 if c_idx == 9 else (4 if c_idx == 10 else -1)
        ctrl = np.full((3, 8), -1, np.int32)
        ctrl[0, :4] = seq0[p0 : p0 + 4]
        ctrl[1, :4] = list(range(p0, p0 + 4))
        n1 = 0
        if p1 >= 0:
            n1 = 4 if c_idx == 9 else 2
            ctrl[0, 4 : 4 + n1] = seq1[p1 : p1 + n1]
            ctrl[1, 4 : 4 + n1] = list(range(p1, p1 + n1))
        pt_swa_dev = _pack_swa(p0, p1)
        nxt, kv_tuple, aux, lg, hid = step(
            jax.device_put(jnp.array(ctrl), sp_rep),
            pt_swa_dev,
            pt_gl_dev,
            w_jax,
            kv_tuple,
        )
        b0_nexts.append(np.asarray(nxt[0, :4]))
        b0_auxs.append(np.asarray(aux[0, :, :4]))
        b0_lgs.append(
            np.concatenate([np.asarray(lg[r, :4]) for r in range(2)], axis=-1)
        )
        b0_hids.append(np.asarray(hid[0, :4], dtype=np.float32))
        if n1 > 0:
            b1_auxs.append(np.asarray(aux[0, :, 4 : 4 + n1]))
            b1_lgs.append(
                np.concatenate(
                    [np.asarray(lg[r, 4 : 4 + n1]) for r in range(2)], axis=-1
                )
            )
            b1_hids.append(np.asarray(hid[0, 4 : 4 + n1], dtype=np.float32))

    jax.block_until_ready(kv_tuple)
    assert ipc.races is not None and not ipc.races.races_found

    for b_idx, hids, auxs, lgs in (
        (0, b0_hids, b0_auxs, b0_lgs),
        (1, b1_hids, b1_auxs, b1_lgs),
    ):
        mk_h = np.concatenate(hids, axis=0)
        ref_h = _ref_hid(refs[b_idx][0][-1])
        h_rel = float(np.linalg.norm(mk_h - ref_h) / (np.linalg.norm(ref_h) + 1e-8))
        assert h_rel < 0.03, f"burst b={b_idx} hidden rel={h_rel:.5f}"
        for ai, lidx in enumerate(cfg.aux_layers):
            mk_a = np.concatenate([ax[ai] for ax in auxs], axis=0)
            ref_a = refs[b_idx][0][lidx]
            rel = float(np.linalg.norm(mk_a - ref_a) / (np.linalg.norm(ref_a) + 1e-8))
            assert rel < 0.03, f"burst b={b_idx} aux {lidx}: rel={rel:.5f}"
        mk_lg = np.concatenate(lgs, axis=0)
        max_lg_err = float(np.max(np.abs(mk_lg - refs[b_idx][1])))
        assert max_lg_err < 0.35, f"burst b={b_idx} logits max_err={max_lg_err:.4f}"

    ref0_logits = refs[0][1]
    mk_next = np.concatenate(b0_nexts, axis=0)
    sorted_ref = np.sort(ref0_logits, axis=-1)
    clear = (sorted_ref[:, -1] - sorted_ref[:, -2]) > 0.05
    assert np.any(clear)
    assert np.array_equal(mk_next[clear], np.argmax(ref0_logits, axis=-1)[clear])


def _inproc_dp2_tp2_page_size_512_split_pt_parity() -> None:
    """Verify native `page_size=512` + `layout='dp4'` + split `pt_swa`/`pt_gl` +
    `kv_burst_pages=2` (1024-token bursts) with `detect_races=True`."""
    cfg = ErgoMegakernelConfig(
        vocab_size=512,
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        local_attention_window=512,
        global_attention_every_n_layers=2,
        num_dense_blocks=1,
        first_dense_intermediate_size=512,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_intermediate_size=512,
        quantization="mxfp4",
        aux_layers=(0, 1, 4),
    )
    ckpt = _build_ckpt(cfg, seed=29)
    mesh_d = make_ergo_dp_tp_mesh(jax.devices("cpu"), dp_size=2)
    sp_dp = NamedSharding(mesh_d, P("dp"))
    sp_kv = NamedSharding(mesh_d, P("dp", None, "tp", None, None))
    w_d = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2, ep_size=4),
        mesh_d,
    )
    seqs = [
        [10, 20, 30, 40, 50, 60],
        [50, 60, 70, 80, 90, 100],
    ]
    refs = _run_ergo_stack_cpu(cfg, ckpt, seqs)
    swa_w = swa_page_table_width(cfg.local_attention_window, 4, 512)
    assert swa_w == 4
    step = make_ergo_decode_step(
        mesh_d,
        cfg,
        T=4,
        max_reqs=1,
        page_size=512,
        kv_burst_pages=2,
        comm_mode="flat",
        layout="dp4",
        interpret=pltpu.InterpretParams(detect_races=True),
        return_logits=True,
        return_hidden=True,
        per_layer_kv=True,
        layer_kv_pool=(0, 1, 2, 3),
        two_page_tables=True,
        layer_pt_group=(2, 0, 2, 1),
        k_tile=128,
        n_tile=128,
    )
    # 4 pages per DP rank (8 total) of page_size=512 per layer pool.
    kv_tuple = tuple(
        jax.device_put(
            jnp.zeros((8, 512, 2, 4, cfg.head_dim), jnp.float8_e4m3fn), sp_kv
        )
        for _ in range(cfg.num_hidden_layers)
    )
    pt_swa = jax.device_put(
        np.array([[[2, 0, 0, 0]], [[1, 0, 0, 0]]], dtype=np.int32), sp_dp
    )
    pt_gl = jax.device_put(
        np.array(
            [
                [[3, 1, 0, 2, 0, 0, 0, 0], [1, 2, 3, 0, 0, 0, 0, 0]],
                [[0, 3, 2, 1, 0, 0, 0, 0], [2, 1, 0, 3, 0, 0, 0, 0]],
            ],
            dtype=np.int32,
        ),
        sp_dp,
    )
    # Step 1: pos=0..3 on both DP hosts; Step 2: pos=4..5 on both DP hosts.
    ctrl1 = np.full((2, 3, 8), -1, np.int32)
    ctrl1[0, 0, :4] = seqs[0][:4]
    ctrl1[0, 1, :4] = [0, 1, 2, 3]
    ctrl1[1, 0, :4] = seqs[1][:4]
    ctrl1[1, 1, :4] = [0, 1, 2, 3]
    nxt1, kv_tuple, aux1, lg1, hid1 = step(
        jax.device_put(jnp.array(ctrl1), sp_dp), pt_swa, pt_gl, w_d, kv_tuple
    )
    ctrl2 = np.full((2, 3, 8), -1, np.int32)
    ctrl2[0, 0, :2] = seqs[0][4:6]
    ctrl2[0, 1, :2] = [4, 5]
    ctrl2[1, 0, :2] = seqs[1][4:6]
    ctrl2[1, 1, :2] = [4, 5]
    nxt2, kv_tuple, aux2, lg2, hid2 = step(
        jax.device_put(jnp.array(ctrl2), sp_dp), pt_swa, pt_gl, w_d, kv_tuple
    )
    jax.block_until_ready((nxt1, nxt2, aux2, lg2, hid2))
    assert ipc.races is not None and not ipc.races.races_found

    for dp_i in range(2):
        ref_streams, ref_l = refs[dp_i]
        mk_lg = np.concatenate(
            [
                np.concatenate(
                    [np.asarray(lg1[dp_i * 2 + tr, :4]) for tr in range(2)], -1
                ),
                np.concatenate(
                    [np.asarray(lg2[dp_i * 2 + tr, :2]) for tr in range(2)], -1
                ),
            ],
            axis=0,
        )
        assert float(np.max(np.abs(mk_lg - ref_l))) < 0.35
        for ai, lidx in enumerate(cfg.aux_layers):
            mk_a = np.concatenate(
                [
                    np.asarray(aux1[dp_i * 2, ai, :4]),
                    np.asarray(aux2[dp_i * 2, ai, :2]),
                ],
                axis=0,
            )
            rel = float(
                np.linalg.norm(mk_a - ref_streams[lidx])
                / (np.linalg.norm(ref_streams[lidx]) + 1e-8)
            )
            assert rel < 0.03, f"b512 dp={dp_i} l={lidx} rel={rel:.5f}"

    # Verify step at long position p0=1030 (> 2 full pages = 1024 tokens) exercises
    # multi-page 1024-token global burst AND SWA modulo wrap without races or NaNs.
    ctrl_long = np.full((2, 3, 8), -1, np.int32)
    ctrl_long[0, 0, :2] = [11, 22]
    ctrl_long[0, 1, :2] = [1030, 1031]
    nxt_l, kv_tuple, aux_l, lg_l, hid_l = step(
        jax.device_put(jnp.array(ctrl_long), sp_dp), pt_swa, pt_gl, w_d, kv_tuple
    )
    jax.block_until_ready((nxt_l, aux_l, lg_l, hid_l))
    assert ipc.races is not None and not ipc.races.races_found
    assert np.all(np.isfinite(np.asarray(lg_l)))
    assert np.any(
        np.asarray(kv_tuple[0])[0, 6:8] != 0
    )  # DP0 SWA col (1030//512)%4=2->page 0
    assert np.any(np.asarray(kv_tuple[1])[0, 6:8] != 0)  # DP0 GL0 col 2->page 0


def _inproc_tpu7x_mosaic_compile(
    max_reqs: int,
    *,
    T: int = 4,
    page_size: int = 128,
    rsag: bool = False,
    skip_comm: bool = False,
    layout: str = "tp",
    per_layer_kv: bool = False,
    pt_group_count: int = 0,
    split_pt_groups: bool = False,
    gl_pages: int = 72,
    kv_burst_pages: int | None = None,
) -> None:
    from jax.experimental import topologies

    from vllm_torchtpu.kernels.ergo_megakernel import (
        make_ergo_dp_tp_mesh,
        make_ergo_tp_mesh,
    )

    topo = topologies.get_topology_desc("tpu7x_2x2x4")
    is_dp = layout == "dp4"
    dp_size = 4 if is_dp else 1
    mesh = (
        make_ergo_dp_tp_mesh(list(topo.devices), dp_size=4)
        if is_dp
        else make_ergo_tp_mesh(list(topo.devices))
    )
    cfg = ErgoMegakernelConfig(quantization="mxfp4", aux_layers=(64,))
    tp = int(mesh.shape["tp"]) if is_dp else mesh.size
    ep = mesh.size
    mr = ((max_reqs * T + 7) // 8) * 8
    mr_e = mr * dp_size
    ek_tile: int | None = None
    en_tile: int | None = None
    nbe = 3
    k_tile = 1024
    n_tile = 1024
    if is_dp:
        if mr_e >= 32:
            nbe = 2
    elif mr_e >= 64:
        ek_tile = 4096
        en_tile = 512
        nbe = 2
    elif mr_e >= 32:
        nbe = 2
    if split_pt_groups:
        per_layer_kv = True
        swa_layers = [i for i in range(cfg.num_hidden_layers) if cfg.is_local_layer(i)]
        gl_layers = [
            i for i in range(cfg.num_hidden_layers) if not cfg.is_local_layer(i)
        ]
        pt_g = [0] * cfg.num_hidden_layers
        for idx, li in enumerate(swa_layers):
            pt_g[li] = idx // 5
        for idx, li in enumerate(gl_layers):
            pt_g[li] = 10 + (idx // 4)
        layer_pt_group: tuple[int, ...] | None = tuple(pt_g)
        layer_kv_pool: tuple[int, ...] | None = layer_pt_group
        n_kv_pools = max(pt_g) + 1
        use_pt_groups = False
        two_page_tables = True
    else:
        use_pt_groups = pt_group_count > 0
        layer_pt_group = (
            tuple(i % pt_group_count for i in range(cfg.num_hidden_layers))
            if use_pt_groups
            else None
        )
        layer_kv_pool = None
        n_kv_pools = cfg.num_hidden_layers
        two_page_tables = per_layer_kv and not use_pt_groups
    step_fn = make_ergo_decode_step(
        mesh,
        cfg,
        T=T,
        max_reqs=max_reqs,
        page_size=page_size,
        kv_burst_pages=kv_burst_pages,
        hier=0 if rsag else None,
        rsag=rsag,
        interpret=False,
        return_logits=False,
        return_expert_hits=not per_layer_kv,
        return_hidden=per_layer_kv,
        per_layer_kv=per_layer_kv,
        layer_kv_pool=layer_kv_pool,
        two_page_tables=two_page_tables,
        layer_pt_group=layer_pt_group,
        k_tile=k_tile,
        n_tile=n_tile,
        expert_k_tile=ek_tile,
        expert_n_tile=en_tile,
        expert_buffer_count=nbe,
        layout=layout,
        skip_comm=skip_comm,
        vmem_limit_mib=62,
    )
    sp_in = NamedSharding(mesh, P("dp") if is_dp else P())
    sp_nr = NamedSharding(mesh, P("tp"))
    sp_ep = NamedSharding(mesh, P(("dp", "tp")) if is_dp else P("tp"))
    sp_kv = NamedSharding(
        mesh,
        P("dp", None, "tp", None, None) if is_dp else P(None, None, "tp", None, None),
    )
    ctrl_s = jax.ShapeDtypeStruct(
        (dp_size, 3, mr) if is_dp else (3, mr), jnp.int32, sharding=sp_in
    )
    if split_pt_groups:
        swa_w = swa_page_table_width(cfg.local_attention_window, T, page_size)
        pt_swa_s = jax.ShapeDtypeStruct(
            (dp_size, 10 * max_reqs, swa_w) if is_dp else (10 * max_reqs, swa_w),
            jnp.int32,
            sharding=sp_in,
        )
        pt_gl_s = jax.ShapeDtypeStruct(
            (dp_size, 4 * max_reqs, gl_pages) if is_dp else (4 * max_reqs, gl_pages),
            jnp.int32,
            sharding=sp_in,
        )
    else:
        pt_rows = (pt_group_count * max_reqs) if use_pt_groups else max_reqs
        pt_s = jax.ShapeDtypeStruct(
            (dp_size, pt_rows, gl_pages) if is_dp else (pt_rows, gl_pages),
            jnp.int32,
            sharding=sp_in,
        )
    h = cfg.hidden_size
    nh = cfg.num_attention_heads // tp
    qkv_w = (nh + 2) * cfg.head_dim
    l_tot = cfg.num_hidden_layers
    l_dense = cfg.num_dense_blocks
    l_moe = cfg.num_moe_layers
    er = cfg.num_experts // ep
    i_moe = cfg.moe_intermediate_size
    is_r = cfg.shared_intermediate_size // tp
    i_dense_r = cfg.first_dense_intermediate_size // tp
    v_r = cfg.vocab_size // tp
    w_s = {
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
            (tp, l_dense, h, i_dense_r), jnp.bfloat16, sharding=sp_nr
        ),
        "dense_down": jax.ShapeDtypeStruct(
            (tp, l_dense, i_dense_r, h), jnp.bfloat16, sharding=sp_nr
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
            (ep, l_moe, er, h, i_moe), jnp.float4_e2m1fn, sharding=sp_ep
        ),
        "e_down": jax.ShapeDtypeStruct(
            (ep, l_moe, er, i_moe, h), jnp.float4_e2m1fn, sharding=sp_ep
        ),
        "e_up_s": jax.ShapeDtypeStruct(
            (ep, l_moe, er, h // 32, 1, i_moe), jnp.float32, sharding=sp_ep
        ),
        "e_down_s": jax.ShapeDtypeStruct(
            (ep, l_moe, er, i_moe // 32, 1, h), jnp.float32, sharding=sp_ep
        ),
    }
    kv_pages = max(4, max_reqs) * 72
    if per_layer_kv:
        kv_s: Any = tuple(
            jax.ShapeDtypeStruct(
                (dp_size * kv_pages, page_size, tp, 4, cfg.head_dim),
                jnp.float8_e4m3fn,
                sharding=sp_kv,
            )
            for _ in range(n_kv_pools)
        )
        compiled = (
            step_fn.lower(ctrl_s, pt_swa_s, pt_gl_s, w_s, kv_s).compile()
            if split_pt_groups
            else (
                step_fn.lower(ctrl_s, pt_s, w_s, kv_s).compile()
                if use_pt_groups
                else step_fn.lower(ctrl_s, pt_s, pt_s, w_s, kv_s).compile()
            )
        )
        kv_bytes = int(n_kv_pools * kv_pages * page_size * 1 * 4 * cfg.head_dim)
    else:
        kv_s = jax.ShapeDtypeStruct(
            (ep, l_tot, kv_pages, page_size, 1, 4, cfg.head_dim),
            jnp.float8_e4m3fn,
            sharding=sp_ep,
        )
        compiled = step_fn.lower(ctrl_s, pt_s, w_s, kv_s).compile()
        kv_bytes = int(np.prod(kv_s.shape) // ep)
    mem = compiled.memory_analysis()
    assert mem is not None and mem.generated_code_size_in_bytes > 0
    print(
        f"mosaic_compile layout={layout} rh={max_reqs * T} mr={mr} "
        f"b={page_size} gl={gl_pages} "
        f"code_bytes={mem.generated_code_size_in_bytes} "
        f"temp_bytes={mem.temp_size_in_bytes}"
    )
    assert mem.alias_size_in_bytes >= kv_bytes
    assert mem.temp_size_in_bytes < kv_bytes
    hlo_lines = compiled.as_text().splitlines()
    kv_copies = [ln for ln in hlo_lines if "f8e4m3fn[" in ln and " copy(" in ln]
    assert not kv_copies, f"Unexpected KV cache copies in compiled HLO: {kv_copies}"


def _compact_r5_padded_cfg_and_ckpt() -> tuple[
    ErgoMegakernelConfig, dict[str, torch.Tensor]
]:
    cfg = _tiny_cfg(
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        moe_intermediate_size=256,
        quantization="mxfp4",
        aux_layers=(0, 1, 2, 4),
    )
    ckpt = _build_ckpt(cfg, seed=31)
    ckpt["layers.1.feed_forward.gate_kernel"].zero_()
    ckpt["layers.1.feed_forward.router_bias"] = torch.tensor(
        [5.0, -5.0, 4.0, -5.0, -5.0, -5.0, -5.0, -5.0], dtype=torch.float32
    )
    return cfg, ckpt


def _inproc_tp2_compact_r5_padded_parity_and_races() -> None:
    """Verify c_act=1..8 padded r5_swapped and c_act=9 R1 on Layout A."""
    cfg, ckpt = _compact_r5_padded_cfg_and_ckpt()
    mesh = make_ergo_tp_mesh(jax.devices("cpu"))
    assert mesh.size == 2
    sp_rep = NamedSharding(mesh, P())
    sp_tp = NamedSharding(mesh, P("tp"))
    w_jax = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2), mesh
    )
    step = make_ergo_decode_step(
        mesh,
        cfg,
        T=4,
        max_reqs=3,
        page_size=8,
        hier=0,
        layout="tp",
        expert_body="r5",
        interpret=pltpu.InterpretParams(detect_races=True),
        return_logits=True,
        k_tile=128,
        n_tile=128,
    )
    pt = jax.device_put(np.arange(24, dtype=np.int32).reshape(3, 8), sp_rep)
    cases = (
        [[11]],
        [[11, 22]],
        [[11, 22, 33]],
        [[11, 22, 33, 44], [55]],
        [[11, 22, 33, 44], [55, 66]],
        [[11, 22, 33, 44], [55, 66, 77]],
        [[11, 22, 33, 44], [55, 66, 77, 88], [99]],
    )
    for req_seqs in cases:
        refs = _run_ergo_stack_cpu(cfg, ckpt, req_seqs)
        kv = jax.device_put(
            jnp.zeros(
                (2, cfg.num_hidden_layers, 24, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
            ),
            sp_tp,
        )
        ctrl = np.full((3, 16), -1, dtype=np.int32)
        ctrl[2, :] = 0
        for ri, seq in enumerate(req_seqs):
            ctrl[0, ri * 4 : ri * 4 + len(seq)] = seq
            ctrl[1, ri * 4 : ri * 4 + len(seq)] = list(range(len(seq)))
        nxt, kv, aux, lg = step(jax.device_put(ctrl, sp_rep), pt, w_jax, kv)
        jax.block_until_ready((nxt, kv, aux, lg))
        assert ipc.races is not None and not ipc.races.races_found
        lg_full = np.concatenate([np.asarray(lg[r]) for r in range(2)], axis=-1)
        for ri, (ref_streams, ref_l) in enumerate(refs):
            sl = slice(ri * 4, ri * 4 + len(req_seqs[ri]))
            assert float(np.max(np.abs(lg_full[sl] - ref_l))) < 0.25
            for ai, lidx in enumerate(cfg.aux_layers):
                mk_aux = np.asarray(aux[0, ai, sl])
                ref_aux = ref_streams[lidx]
                rel = float(
                    np.linalg.norm(mk_aux - ref_aux) / (np.linalg.norm(ref_aux) + 1e-8)
                )
                assert rel < 0.03, (
                    f"c_act={sum(len(s) for s in req_seqs)} l={lidx} {rel=:.5f}"
                )
            sorted_ref = np.sort(ref_l, axis=-1)
            clear = (sorted_ref[:, -1] - sorted_ref[:, -2]) > 0.05
            assert np.array_equal(
                np.asarray(nxt[0, sl])[clear], np.argmax(ref_l, axis=-1)[clear]
            )


def _inproc_dp2_tp2_compact_r5_padded_parity_and_races() -> None:
    """Verify c_act=2..8 padded r5_swapped and c_act=9 R1 on Layout D."""
    cfg, ckpt = _compact_r5_padded_cfg_and_ckpt()
    mesh = make_ergo_dp_tp_mesh(jax.devices("cpu"), dp_size=2)
    assert mesh.shape == {"dp": 2, "tp": 2}
    sp_dp = NamedSharding(mesh, P("dp"))
    sp_ep = NamedSharding(mesh, P(("dp", "tp")))
    w_d = shard_weights_on_mesh(
        prepare_ergo_weights_from_state(ckpt, cfg, tp_size=2, ep_size=4), mesh
    )
    step = make_ergo_decode_step(
        mesh,
        cfg,
        T=4,
        max_reqs=2,
        page_size=8,
        comm_mode="flat",
        layout="dp4",
        expert_body="r5",
        interpret=pltpu.InterpretParams(detect_races=True),
        return_logits=True,
        k_tile=128,
        n_tile=128,
    )
    pt = jax.device_put(
        np.broadcast_to(
            np.arange(16, dtype=np.int32).reshape(1, 2, 8), (2, 2, 8)
        ).copy(),
        sp_dp,
    )
    dp_cases = (
        ([[10]], [[20]]),
        ([[10, 20, 30]], [[40, 50]]),
        ([[10, 20, 30, 40]], [[50, 60]]),
        ([[10, 20, 30, 40]], [[50, 60, 70]]),
        ([[10, 20, 30, 40], [50]], [[60, 70, 80, 90]]),
    )
    for dp0_reqs, dp1_reqs in dp_cases:
        all_reqs = [*dp0_reqs, *dp1_reqs]
        refs = _run_ergo_stack_cpu(cfg, ckpt, all_reqs)
        kv = jax.device_put(
            jnp.zeros(
                (4, cfg.num_hidden_layers, 16, 8, 1, 4, cfg.head_dim), jnp.float8_e4m3fn
            ),
            sp_ep,
        )
        ctrl = np.full((2, 3, 8), -1, dtype=np.int32)
        ctrl[:, 2, :] = 0
        for dp_i, reqs_i in enumerate((dp0_reqs, dp1_reqs)):
            for ri, seq in enumerate(reqs_i):
                ctrl[dp_i, 0, ri * 4 : ri * 4 + len(seq)] = seq
                ctrl[dp_i, 1, ri * 4 : ri * 4 + len(seq)] = list(range(len(seq)))
        nxt, kv, aux, lg = step(jax.device_put(jnp.array(ctrl), sp_dp), pt, w_d, kv)
        jax.block_until_ready((nxt, kv, aux, lg))
        assert ipc.races is not None and not ipc.races.races_found
        flat_idx = 0
        for dp_i, reqs_i in enumerate((dp0_reqs, dp1_reqs)):
            lg_dp = np.concatenate(
                [np.asarray(lg[dp_i * 2 + tr]) for tr in range(2)], axis=-1
            )
            for ri, seq in enumerate(reqs_i):
                ref_streams, ref_l = refs[flat_idx]
                flat_idx += 1
                sl = slice(ri * 4, ri * 4 + len(seq))
                assert float(np.max(np.abs(lg_dp[sl] - ref_l))) < 0.25
                for ai, lidx in enumerate(cfg.aux_layers):
                    mk_aux = np.asarray(aux[dp_i * 2, ai, sl])
                    ref_aux = ref_streams[lidx]
                    rel = float(
                        np.linalg.norm(mk_aux - ref_aux)
                        / (np.linalg.norm(ref_aux) + 1e-8)
                    )
                    assert rel < 0.03, f"dp={dp_i} ri={ri} l={lidx} {rel=:.5f}"
                sorted_ref = np.sort(ref_l, axis=-1)
                clear = (sorted_ref[:, -1] - sorted_ref[:, -2]) > 0.05
                assert np.array_equal(
                    np.asarray(nxt[dp_i * 2, sl])[clear],
                    np.argmax(ref_l, axis=-1)[clear],
                )


_SUBTESTS = {
    "tp2_multistep_parity": _inproc_tp2_multistep_parity,
    "tp2_per_layer_kv_and_hidden": _inproc_tp2_per_layer_kv_and_hidden,
    "tp2_layer_pt_group_parity": _inproc_tp2_layer_pt_group_parity,
    "tp4_r4_and_r16": _inproc_tp4_r4_sparse_and_r16,
    "tp2_safetensors_and_single_tok": _inproc_tp2_safetensors_and_single_tok,
    "tp8_collectives_and_skip_comm": _inproc_tp8_collectives_and_skip_comm,
    "tp8_split_rs_zrs_ag_races": _inproc_tp8_split_rs_zrs_ag_races,
    "tp16_collectives_modes_and_races": _inproc_tp16_collectives_modes_and_races,
    "tp32_collectives_z_rsag_and_races": _inproc_tp32_collectives_z_rsag_and_races,
    "tp2_wide_tile_r1_r5_parity": _inproc_tp2_wide_tile_r1_r5_parity,
    "tp2_compact_r5_padded": _inproc_tp2_compact_r5_padded_parity_and_races,
    "dp2_tp2_compact_r5_padded": _inproc_dp2_tp2_compact_r5_padded_parity_and_races,
    "tp2_sanity_and_margin": _inproc_tp2_sanity_and_margin,
    "dp2_tp2_layout_d": _inproc_dp2_tp2_layout_d_parity_and_races,
    "dp2_tp2_rsag_overlap": _inproc_dp2_tp2_rsag_overlap_parity,
    "dp2_tp2_uniform_hits": _inproc_dp2_tp2_uniform_skip_comm_hits_parity,
    "dp2_tp2_per_layer_kv_and_hidden": _inproc_dp2_tp2_per_layer_kv_and_hidden,
    "dp2_tp2_layer_pt_group_parity": _inproc_dp2_tp2_layer_pt_group_parity,
    "tp2_kv_burst_and_split_pt": _inproc_tp2_kv_burst_and_split_pt_parity,
    "dp2_tp2_page_size_512_split_pt": _inproc_dp2_tp2_page_size_512_split_pt_parity,
    "tpu7x_mosaic_r4": lambda: _inproc_tpu7x_mosaic_compile(1),
    "tpu7x_mosaic_r16": lambda: _inproc_tpu7x_mosaic_compile(4),
    "tpu7x_mosaic_r32": lambda: _inproc_tpu7x_mosaic_compile(8),
    "tpu7x_mosaic_r64": lambda: _inproc_tpu7x_mosaic_compile(16),
    "tpu7x_mosaic_r128": lambda: _inproc_tpu7x_mosaic_compile(32),
    "tpu7x_mosaic_r128_skip": lambda: _inproc_tpu7x_mosaic_compile(32, skip_comm=True),
    "tpu7x_mosaic_dp4_rh4": lambda: _inproc_tpu7x_mosaic_compile(1, layout="dp4"),
    "tpu7x_mosaic_dp4_rh16": lambda: _inproc_tpu7x_mosaic_compile(4, layout="dp4"),
    "tpu7x_mosaic_dp4_rh32": lambda: _inproc_tpu7x_mosaic_compile(8, layout="dp4"),
    "tpu7x_mosaic_per_layer_r4": lambda: _inproc_tpu7x_mosaic_compile(
        1, per_layer_kv=True
    ),
    "tpu7x_mosaic_per_layer_r16": lambda: _inproc_tpu7x_mosaic_compile(
        4, per_layer_kv=True
    ),
    "tpu7x_mosaic_per_layer_r64": lambda: _inproc_tpu7x_mosaic_compile(
        16, per_layer_kv=True
    ),
    "tpu7x_mosaic_dp4_per_layer_rh4": lambda: _inproc_tpu7x_mosaic_compile(
        1, layout="dp4", per_layer_kv=True
    ),
    "tpu7x_mosaic_dp4_per_layer_rh16": lambda: _inproc_tpu7x_mosaic_compile(
        4, layout="dp4", per_layer_kv=True
    ),
    "tpu7x_mosaic_dp4_per_layer_rh32": lambda: _inproc_tpu7x_mosaic_compile(
        8, layout="dp4", per_layer_kv=True
    ),
    "tpu7x_mosaic_pt_group_r4": lambda: _inproc_tpu7x_mosaic_compile(
        1, per_layer_kv=True, pt_group_count=14
    ),
    "tpu7x_mosaic_dp4_pt_group_rh4": lambda: _inproc_tpu7x_mosaic_compile(
        1, layout="dp4", per_layer_kv=True, pt_group_count=14
    ),
    "tpu7x_mosaic_split_dp4_b128_rh4_1k": lambda: _inproc_tpu7x_mosaic_compile(
        1, layout="dp4", page_size=128, split_pt_groups=True, gl_pages=8
    ),
    "tpu7x_mosaic_split_dp4_b128_rh16_155k": lambda: _inproc_tpu7x_mosaic_compile(
        4, layout="dp4", page_size=128, split_pt_groups=True, gl_pages=1216
    ),
    "tpu7x_mosaic_split_dp4_b128_rh32_155k": lambda: _inproc_tpu7x_mosaic_compile(
        8, layout="dp4", page_size=128, split_pt_groups=True, gl_pages=1216
    ),
    "tpu7x_mosaic_split_dp4_b128_mr40_155k": lambda: _inproc_tpu7x_mosaic_compile(
        8, T=5, layout="dp4", page_size=128, split_pt_groups=True, gl_pages=1216
    ),
    "tpu7x_mosaic_split_dp4_b512_rh4_1k": lambda: _inproc_tpu7x_mosaic_compile(
        1, layout="dp4", page_size=512, split_pt_groups=True, gl_pages=2
    ),
    "tpu7x_mosaic_split_dp4_b512_rh32_1m": lambda: _inproc_tpu7x_mosaic_compile(
        8, layout="dp4", page_size=512, split_pt_groups=True, gl_pages=2048
    ),
    "tpu7x_mosaic_split_dp4_b512_mr40_1m": lambda: _inproc_tpu7x_mosaic_compile(
        8, T=5, layout="dp4", page_size=512, split_pt_groups=True, gl_pages=2048
    ),
    "tpu7x_mosaic_split_tp_b128_r4_1m": lambda: _inproc_tpu7x_mosaic_compile(
        1, layout="tp", page_size=128, split_pt_groups=True, gl_pages=8192
    ),
    "tpu7x_mosaic_split_tp_b512_r16_1m": lambda: _inproc_tpu7x_mosaic_compile(
        4, layout="tp", page_size=512, split_pt_groups=True, gl_pages=2048
    ),
}


def test_env_flag_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_TPU_ERGO_MEGAKERNEL", raising=False)
    assert envs.VLLM_TPU_ERGO_MEGAKERNEL is False
    monkeypatch.setenv("VLLM_TPU_ERGO_MEGAKERNEL", "1")
    assert envs.VLLM_TPU_ERGO_MEGAKERNEL is True
    monkeypatch.setenv("VLLM_TPU_ERGO_MEGAKERNEL", "0")
    assert envs.VLLM_TPU_ERGO_MEGAKERNEL is False


def test_residual_gate_and_mxfp4_packing_parity() -> None:
    rng = torch.Generator().manual_seed(0)
    scale = torch.randn(128, generator=rng)
    gate = ErgoResidualGate(128)
    gate.load_weights([("scale", scale)])
    b_np, r_np = residual_gate_coeffs(scale.numpy())
    np.testing.assert_allclose(b_np, gate.branch_coeff.numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(r_np, gate.residual_coeff.numpy(), rtol=1e-6, atol=1e-6)

    w_q = torch.randint(0, 256, (2, 128, 64), generator=rng, dtype=torch.uint8)
    s_u8 = torch.randint(120, 127, (2, 128, 4), generator=rng, dtype=torch.uint8)
    s_u8[0, 0, 0] = 0
    ref_bf16 = (
        dequantize_mxfp4_packed(w_q, s_u8, out_dtype=torch.bfloat16)
        .transpose(-1, -2)
        .contiguous()
    )
    w_k, s_k = pack_mxfp4_kmajor(w_q.numpy(), s_u8.numpy())
    assert w_k.shape == (2, 128, 128)
    assert s_k.shape == (2, 4, 1, 128)
    assert s_k.dtype == np.float32
    deq = (w_k.astype(np.float32).reshape(2, 4, 32, 128) * s_k).reshape(2, 128, 128)
    np.testing.assert_allclose(deq, ref_bf16.float().numpy(), rtol=1e-2, atol=1e-2)


def test_tp2_multistep_parity_and_race_free() -> None:
    _spawn_cpu_subtest(2, "tp2_multistep_parity")


def test_tp2_per_layer_kv_two_page_tables_and_hidden() -> None:
    _spawn_cpu_subtest(2, "tp2_per_layer_kv_and_hidden")


def test_tp2_layer_pt_group_parity_and_isolation() -> None:
    _spawn_cpu_subtest(2, "tp2_layer_pt_group_parity")


def test_tp4_r4_sparse_and_r16_kv_replication() -> None:
    _spawn_cpu_subtest(4, "tp4_r4_and_r16")


def test_dp2_tp2_layout_d_parity_and_races() -> None:
    _spawn_cpu_subtest(4, "dp2_tp2_layout_d")


def test_dp2_tp2_rsag_overlap_parity() -> None:
    _spawn_cpu_subtest(4, "dp2_tp2_rsag_overlap")


def test_tp8_split_rs_zrs_ag_races() -> None:
    _spawn_cpu_subtest(8, "tp8_split_rs_zrs_ag_races")


def test_dp2_tp2_uniform_skip_comm_hits_parity() -> None:
    _spawn_cpu_subtest(4, "dp2_tp2_uniform_hits")


def test_dp2_tp2_per_layer_kv_and_hidden() -> None:
    _spawn_cpu_subtest(4, "dp2_tp2_per_layer_kv_and_hidden")


def test_dp2_tp2_layer_pt_group_parity() -> None:
    _spawn_cpu_subtest(4, "dp2_tp2_layer_pt_group_parity")


def test_tp2_kv_burst_and_split_pt_parity() -> None:
    _spawn_cpu_subtest(2, "tp2_kv_burst_and_split_pt")


def test_dp2_tp2_page_size_512_split_pt_parity() -> None:
    _spawn_cpu_subtest(4, "dp2_tp2_page_size_512_split_pt")


def test_layer_pt_group_validation() -> None:
    assert swa_page_table_width(512, 4, 128) == 8
    assert swa_page_table_width(512, 8, 128) == 8
    assert swa_page_table_width(512, 4, 512) == 4
    assert swa_page_table_width(8, 4, 8) == 4

    cfg = _tiny_cfg(quantization="mxfp4")
    mesh = AbstractMesh(
        (2,), ("tp",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    with use_abstract_mesh(mesh):
        with pytest.raises(ValueError, match="disjoint SWA and global"):
            make_ergo_decode_step(
                mesh,
                cfg,
                T=4,
                max_reqs=2,
                page_size=8,
                two_page_tables=True,
                layer_pt_group=(0, 1, 1, 0),
                k_tile=128,
                n_tile=128,
            )
        with pytest.raises(ValueError, match="map all 4 layers"):
            make_ergo_decode_step(
                mesh,
                cfg,
                T=4,
                max_reqs=2,
                page_size=8,
                layer_pt_group=(0, 1, 0),
                k_tile=128,
                n_tile=128,
            )
        with pytest.raises(ValueError, match="cover 0\\.\\.2 densely"):
            make_ergo_decode_step(
                mesh,
                cfg,
                T=4,
                max_reqs=2,
                page_size=8,
                layer_pt_group=(0, 2, 0, 2),
                k_tile=128,
                n_tile=128,
            )
        step_split = make_ergo_decode_step(
            mesh,
            cfg,
            T=4,
            max_reqs=2,
            page_size=8,
            two_page_tables=True,
            layer_pt_group=(0, 0, 0, 1),
            k_tile=128,
            n_tile=128,
        )
        sp_rep = NamedSharding(mesh, P())
        sp_tp = NamedSharding(mesh, P("tp"))
        ctrl_s = jax.ShapeDtypeStruct((3, 8), jnp.int32, sharding=sp_rep)
        pt_swa_bad = jax.ShapeDtypeStruct((2, 2), jnp.int32, sharding=sp_rep)
        pt_gl_s = jax.ShapeDtypeStruct((2, 8), jnp.int32, sharding=sp_rep)
        kv_s = jax.ShapeDtypeStruct(
            (2, cfg.num_hidden_layers, 8, 8, 1, 4, cfg.head_dim),
            jnp.float8_e4m3fn,
            sharding=sp_tp,
        )
        w_s = {
            "emb": jax.ShapeDtypeStruct((2, 256, 256), jnp.float32, sharding=sp_tp),
            "lmw": jax.ShapeDtypeStruct((2, 256, 256), jnp.bfloat16, sharding=sp_tp),
            "fnorm": jax.ShapeDtypeStruct((2, 256), jnp.float32, sharding=sp_tp),
            "wqkv": jax.ShapeDtypeStruct(
                (2, 4, 256, 384), jnp.bfloat16, sharding=sp_tp
            ),
            "wo": jax.ShapeDtypeStruct((2, 4, 128, 256), jnp.bfloat16, sharding=sp_tp),
            "smalls": jax.ShapeDtypeStruct((2, 4, 9, 256), jnp.float32, sharding=sp_tp),
            "qk_norms": jax.ShapeDtypeStruct(
                (2, 4, 2, 128), jnp.float32, sharding=sp_tp
            ),
            "dense_up": jax.ShapeDtypeStruct(
                (2, 1, 256, 256), jnp.bfloat16, sharding=sp_tp
            ),
            "dense_down": jax.ShapeDtypeStruct(
                (2, 1, 256, 256), jnp.bfloat16, sharding=sp_tp
            ),
            "sh_up": jax.ShapeDtypeStruct(
                (2, 3, 256, 128), jnp.bfloat16, sharding=sp_tp
            ),
            "sh_down": jax.ShapeDtypeStruct(
                (2, 3, 128, 256), jnp.bfloat16, sharding=sp_tp
            ),
            "router_w": jax.ShapeDtypeStruct(
                (2, 3, 256, 8), jnp.float32, sharding=sp_tp
            ),
            "router_bias": jax.ShapeDtypeStruct((2, 3, 8), jnp.float32, sharding=sp_tp),
            "expert_scale": jax.ShapeDtypeStruct(
                (2, 3, 4, 256), jnp.float32, sharding=sp_tp
            ),
            "e_up": jax.ShapeDtypeStruct(
                (2, 3, 4, 256, 128), jnp.float4_e2m1fn, sharding=sp_tp
            ),
            "e_down": jax.ShapeDtypeStruct(
                (2, 3, 4, 128, 256), jnp.float4_e2m1fn, sharding=sp_tp
            ),
            "e_up_s": jax.ShapeDtypeStruct(
                (2, 3, 4, 8, 1, 128), jnp.float32, sharding=sp_tp
            ),
            "e_down_s": jax.ShapeDtypeStruct(
                (2, 3, 4, 4, 1, 256), jnp.float32, sharding=sp_tp
            ),
        }
        with pytest.raises(ValueError, match="SWA page_table width"):
            step_split.lower(ctrl_s, pt_swa_bad, pt_gl_s, w_s, kv_s)


def test_tp2_safetensors_and_single_tok() -> None:
    _spawn_cpu_subtest(2, "tp2_safetensors_and_single_tok")


def test_tp8_collectives_and_skip_comm() -> None:
    _spawn_cpu_subtest(8, "tp8_collectives_and_skip_comm")


def test_tp16_collectives_modes_and_races() -> None:
    _spawn_cpu_subtest(16, "tp16_collectives_modes_and_races")


def test_tp32_collectives_z_rsag_and_races() -> None:
    _spawn_cpu_subtest(32, "tp32_collectives_z_rsag_and_races")


def test_r1_r5_wide_tile_and_single_k_parity() -> None:
    _spawn_cpu_subtest(2, "tp2_wide_tile_r1_r5_parity")


def test_tp2_compact_r5_padded_rows_parity_and_races() -> None:
    _spawn_cpu_subtest(2, "tp2_compact_r5_padded")


def test_dp2_tp2_compact_r5_padded_rows_parity_and_races() -> None:
    _spawn_cpu_subtest(4, "dp2_tp2_compact_r5_padded")


def test_r5_chunked_dot_rows_parity() -> None:
    """Verify R5 and R5-swapped match R1 dequant dot across rows 1..8."""
    from vllm_torchtpu.kernels.ergo_megakernel.kernel import (
        _dequant_mxfp4_chunked_dot,
        _r5_mxfp4_chunked_dot,
    )

    k_tile, n_tile = 512, 1024
    rng = np.random.default_rng(123)
    w_u8 = rng.integers(0, 256, size=(k_tile, n_tile // 2), dtype=np.uint8)
    w_fp4 = jax.lax.bitcast_convert_type(jnp.asarray(w_u8), jnp.float4_e2m1fn).reshape(
        k_tile, n_tile
    )
    sc_3d = jnp.asarray(
        np.ldexp(
            np.float32(1.0), rng.integers(-6, 1, size=(k_tile // 32, 1, n_tile))
        ).astype(np.float32)
    )
    sc_bf = jnp.broadcast_to(sc_3d.astype(jnp.bfloat16), (k_tile // 32, 32, n_tile))

    for rows in (1, 2, 3, 4, 6, 8):
        x = jnp.asarray(
            rng.normal(0.0, 0.25, size=(rows, k_tile)).astype(np.float32)
        ).astype(jnp.bfloat16)
        ref = np.asarray(_dequant_mxfp4_chunked_dot(x, w_fp4, sc_bf, k_tile, n_tile))
        for swapped in (False, True):
            got = np.asarray(
                _r5_mxfp4_chunked_dot(x, w_fp4, sc_3d, k_tile, n_tile, swapped=swapped)
            )
            rel = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-8))
            assert rel < 1e-4, f"swapped={swapped} rows={rows} rel={rel:.6e}"
            np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_m1b_runner_dry_run_cpu(tmp_path: Any) -> None:
    import json

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    script = os.path.join(repo_root, "scripts", "benchmark_ergo_megakernel_m1b.py")
    out_dir = os.path.join(str(tmp_path), "m1b_dry")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        MALLOC_ARENA_MAX="2",
        PYTHONPATH=f"{os.path.join(repo_root, 'src')}:{repo_root}",
        XLA_FLAGS=f"{_DEVICE_FLAG}=2",
    )
    res = subprocess.run(
        [
            sys.executable or "python3",
            script,
            "--dry-run-cpu",
            "--random-weights",
            "--comm-ablation",
            "--row-buckets",
            "4,32",
            "--out-dir",
            out_dir,
            "--steps",
            "2",
            "--warmup",
            "1",
            "--max-seq-pages",
            "32",
            "--page-size",
            "8",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
    )
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-4000:]
    assert res.stdout.index("[compile]") < res.stdout.index("[load]")
    with open(os.path.join(out_dir, "m1b_results.json"), encoding="utf-8") as f:
        report = json.load(f)
    assert report["status"] == "OK"
    assert report["random_weights"] is True
    assert report["tp_size"] == 2
    assert report["comm_ablation"] is True
    for key in ("r4_mr8_ctx64", "r32_mr32_ctx64"):
        b = report["benchmarks"][key]
        assert b["steps"] == 2.0
        assert b["finite_ok"] == 1.0
        assert 0.0 < b["min_ms"] <= b["p50_ms"] <= b["p99_ms"] <= b["max_ms"]
        eh = b["expert_hits"]
        assert eh["tp"] == 2 and eh["l_moe"] == 3
        assert len(eh["per_layer_busiest_max"]) == 3
        assert eh["skew_ratio"] >= 1.0
        assert report["ablation"]["skip_comm"][key]["finite_ok"] == 1.0
    for v_name in ("uniform_routing", "skip_comm_uniform"):
        b = report["ablation"][v_name]["r4_mr8_ctx64"]
        assert b["steps"] == 2.0
        assert b["finite_ok"] == 1.0
        assert b["expert_hits"]["skew_ratio"] == 1.0


def test_m1b_expert_only_dry_run_cpu(tmp_path: Any) -> None:
    import json

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    script = os.path.join(repo_root, "scripts", "benchmark_ergo_megakernel_m1b.py")
    out_dir = os.path.join(str(tmp_path), "m1b_expert_only_dry")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        MALLOC_ARENA_MAX="2",
        PYTHONPATH=f"{os.path.join(repo_root, 'src')}:{repo_root}",
        XLA_FLAGS=f"{_DEVICE_FLAG}=2",
    )
    res = subprocess.run(
        [
            sys.executable or "python3",
            script,
            "--dry-run-cpu",
            "--expert-only",
            "--out-dir",
            out_dir,
            "--expert-only-rows",
            "1,2,4,8",
            "--expert-only-occupancy",
            "1,2",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
    )
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-4000:]
    with open(os.path.join(out_dir, "m1b_results.json"), encoding="utf-8") as f:
        report = json.load(f)
    assert report["status"] == "OK"
    exp = report["expert_only"]
    assert exp["bodies"] == ["baseline", "r1", "r5"]
    for body in ("baseline", "r1", "r5"):
        for rows in (1, 2, 4, 8):
            for occ in (1, 2):
                c = exp["cases"][f"{body}_r{rows}_occ{occ}"]
                assert c["bytes_per_expert"] > 0
                assert c["us_per_expert"] > 0.0
                assert c["eff_hbm_gbs"] > 0.0
    for pk in ("r5_vs_r1", "r5_vs_r1_r1", "r5_vs_r1_r2"):
        assert exp["parity"][pk]["rel_l2_diff"] < 1e-2


def test_m1b_runner_dp4_dry_run_cpu(tmp_path: Any) -> None:
    import json

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    script = os.path.join(repo_root, "scripts", "benchmark_ergo_megakernel_m1b.py")
    out_dir = os.path.join(str(tmp_path), "m1b_dp4_dry")
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        MALLOC_ARENA_MAX="2",
        PYTHONPATH=f"{os.path.join(repo_root, 'src')}:{repo_root}",
        XLA_FLAGS=f"{_DEVICE_FLAG}=4",
    )
    res = subprocess.run(
        [
            sys.executable or "python3",
            script,
            "--dry-run-cpu",
            "--layout",
            "dp4",
            "--random-weights",
            "--comm-ablation",
            "--row-buckets",
            "4",
            "--out-dir",
            out_dir,
            "--steps",
            "2",
            "--warmup",
            "1",
            "--max-seq-pages",
            "32",
            "--page-size",
            "8",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
    )
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-4000:]
    with open(os.path.join(out_dir, "m1b_results.json"), encoding="utf-8") as f:
        report = json.load(f)
    assert report["status"] == "OK"
    assert report["layout"] == "dp4"
    assert report["dp_size"] == 2
    assert report["tp_a"] == 2
    assert report["ep_size"] == 4
    key = "r4_mr8_ctx64"
    b = report["benchmarks"][key]
    assert b["finite_ok"] == 1.0
    assert b["active_tokens_e"] == b["active_tokens"] * 2.0
    assert b["expert_hits"]["tp"] == 4
    assert report["ablation"]["skip_comm"][key]["finite_ok"] == 1.0
    for v_name in ("uniform_routing", "skip_comm_uniform"):
        bv = report["ablation"][v_name][key]
        assert bv["finite_ok"] == 1.0
        assert bv["expert_hits"]["skew_ratio"] == 1.0


def test_m1b_greedy_sanity_and_divergence_margin() -> None:
    _spawn_cpu_subtest(2, "tp2_sanity_and_margin")


@pytest.mark.parametrize("max_reqs", [1, 4, 8, 16, 32])
def test_tpu7x_2x2x4_full_mosaic_compile(max_reqs: int) -> None:
    tag = f"tpu7x_mosaic_r{max_reqs * 4}"
    out = subprocess.run(
        [sys.executable or "python3", __file__, tag],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]


@pytest.mark.parametrize("max_reqs", [1, 4, 8])
def test_tpu7x_2x2x4_dp4_mosaic_compile(max_reqs: int) -> None:
    tag = f"tpu7x_mosaic_dp4_rh{max_reqs * 4}"
    out = subprocess.run(
        [sys.executable or "python3", __file__, tag],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]


def test_tpu7x_2x2x4_mosaic_r128_skip_compile() -> None:
    out = subprocess.run(
        [sys.executable or "python3", __file__, "tpu7x_mosaic_r128_skip"],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]


@pytest.mark.parametrize("max_reqs", [1, 4, 16])
def test_tpu7x_2x2x4_per_layer_kv_mosaic_compile(max_reqs: int) -> None:
    tag = f"tpu7x_mosaic_per_layer_r{max_reqs * 4}"
    out = subprocess.run(
        [sys.executable or "python3", __file__, tag],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]


@pytest.mark.parametrize("max_reqs", [1, 4, 8])
def test_tpu7x_2x2x4_dp4_per_layer_kv_mosaic_compile(max_reqs: int) -> None:
    tag = f"tpu7x_mosaic_dp4_per_layer_rh{max_reqs * 4}"
    out = subprocess.run(
        [sys.executable or "python3", __file__, tag],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]


@pytest.mark.parametrize(
    "tag",
    ["tpu7x_mosaic_pt_group_r4", "tpu7x_mosaic_dp4_pt_group_rh4"],
)
def test_tpu7x_2x2x4_layer_pt_group_mosaic_compile(tag: str) -> None:
    out = subprocess.run(
        [sys.executable or "python3", __file__, tag],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]


@pytest.mark.parametrize(
    "tag",
    [
        "tpu7x_mosaic_split_dp4_b128_rh4_1k",
        "tpu7x_mosaic_split_dp4_b128_rh16_155k",
        "tpu7x_mosaic_split_dp4_b128_rh32_155k",
        "tpu7x_mosaic_split_dp4_b128_mr40_155k",
        "tpu7x_mosaic_split_dp4_b512_rh4_1k",
        "tpu7x_mosaic_split_dp4_b512_rh32_1m",
        "tpu7x_mosaic_split_dp4_b512_mr40_1m",
        "tpu7x_mosaic_split_tp_b128_r4_1m",
        "tpu7x_mosaic_split_tp_b512_r16_1m",
    ],
)
def test_tpu7x_2x2x4_split_pt_and_burst_mosaic_compile(tag: str) -> None:
    out = subprocess.run(
        [sys.executable or "python3", __file__, tag],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
    )
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]


@pytest.mark.parametrize("tp", [2, 32])
def test_tpu7x_abstract_mesh_lowering(tp: int) -> None:
    cfg = (
        ErgoMegakernelConfig()
        if tp == 32
        else _tiny_cfg(quantization="mxfp4", aux_layers=(0, 1, 4))
    )
    hier = 6 if tp == 32 else 0
    page_size = 128 if tp == 32 else 8
    max_reqs = 4
    t_tok = 4
    mr = 16
    h = cfg.hidden_size
    nh = cfg.num_attention_heads // tp
    qkv_w = (nh + 2) * cfg.head_dim
    l_tot = cfg.num_hidden_layers
    l_dense = cfg.num_dense_blocks
    l_moe = cfg.num_moe_layers
    er = cfg.num_experts // tp
    i_moe = cfg.moe_intermediate_size
    is_r = cfg.shared_intermediate_size // tp
    i_dense_r = cfg.first_dense_intermediate_size // tp
    v_r = cfg.vocab_size // tp

    mesh = AbstractMesh(
        (tp,), ("tp",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    with use_abstract_mesh(mesh):
        step = make_ergo_decode_step(
            mesh,
            cfg,
            T=t_tok,
            max_reqs=max_reqs,
            page_size=page_size,
            hier=hier,
            interpret=False,
            return_logits=False,
            k_tile=1024 if tp == 32 else 128,
            n_tile=1024 if tp == 32 else 128,
        )
        sp_rep = NamedSharding(mesh, P())
        sp_tp = NamedSharding(mesh, P("tp"))
        ctrl_s = jax.ShapeDtypeStruct((3, mr), jnp.int32, sharding=sp_rep)
        pt_s = jax.ShapeDtypeStruct((max_reqs, 32), jnp.int32, sharding=sp_rep)
        w_s = {
            "emb": jax.ShapeDtypeStruct((tp, v_r, h), jnp.float32, sharding=sp_tp),
            "lmw": jax.ShapeDtypeStruct((tp, h, v_r), jnp.bfloat16, sharding=sp_tp),
            "fnorm": jax.ShapeDtypeStruct((tp, h), jnp.float32, sharding=sp_tp),
            "wqkv": jax.ShapeDtypeStruct(
                (tp, l_tot, h, qkv_w), jnp.bfloat16, sharding=sp_tp
            ),
            "wo": jax.ShapeDtypeStruct(
                (tp, l_tot, nh * cfg.head_dim, h), jnp.bfloat16, sharding=sp_tp
            ),
            "smalls": jax.ShapeDtypeStruct(
                (tp, l_tot, 9, h), jnp.float32, sharding=sp_tp
            ),
            "qk_norms": jax.ShapeDtypeStruct(
                (tp, l_tot, 2, cfg.head_dim), jnp.float32, sharding=sp_tp
            ),
            "dense_up": jax.ShapeDtypeStruct(
                (tp, l_dense, h, i_dense_r), jnp.bfloat16, sharding=sp_tp
            ),
            "dense_down": jax.ShapeDtypeStruct(
                (tp, l_dense, i_dense_r, h), jnp.bfloat16, sharding=sp_tp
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
                (tp, l_moe, er, h, i_moe), jnp.float4_e2m1fn, sharding=sp_tp
            ),
            "e_down": jax.ShapeDtypeStruct(
                (tp, l_moe, er, i_moe, h), jnp.float4_e2m1fn, sharding=sp_tp
            ),
            "e_up_s": jax.ShapeDtypeStruct(
                (tp, l_moe, er, h // 32, 1, i_moe), jnp.float32, sharding=sp_tp
            ),
            "e_down_s": jax.ShapeDtypeStruct(
                (tp, l_moe, er, i_moe // 32, 1, h), jnp.float32, sharding=sp_tp
            ),
        }
        kv_s = jax.ShapeDtypeStruct(
            (tp, l_tot, 64, page_size, 1, 4, cfg.head_dim),
            jnp.float8_e4m3fn,
            sharding=sp_tp,
        )
        exp = jax.export.export(step, platforms=["tpu"])(ctrl_s, pt_s, w_s, kv_s)
        mlir = exp.mlir_module()
        assert "tpu_custom_call" in mlir
        if tp == 32:
            step_diag = make_ergo_decode_step(
                mesh,
                cfg,
                T=t_tok,
                max_reqs=max_reqs,
                page_size=page_size,
                hier=hier,
                skip_comm=True,
                uniform_routing=True,
                interpret=False,
                return_logits=False,
                k_tile=1024,
                n_tile=1024,
            )
            exp_d = jax.export.export(step_diag, platforms=["tpu"])(
                ctrl_s, pt_s, w_s, kv_s
            )
            assert "tpu_custom_call" in exp_d.mlir_module()


@pytest.mark.parametrize("max_reqs", [1, 16])
def test_tpu7x_abstract_mesh_lowering_per_layer_kv(max_reqs: int) -> None:
    tp = 32
    cfg = ErgoMegakernelConfig(quantization="mxfp4", aux_layers=(2, 17, 32, 47, 62))
    mr = max(8, max_reqs * 4)
    h = cfg.hidden_size
    nh = cfg.num_attention_heads // tp
    qkv_w = (nh + 2) * cfg.head_dim
    l_tot = cfg.num_hidden_layers
    l_dense = cfg.num_dense_blocks
    l_moe = cfg.num_moe_layers
    er = cfg.num_experts // tp
    i_moe = cfg.moe_intermediate_size
    is_r = cfg.shared_intermediate_size // tp
    i_dense_r = cfg.first_dense_intermediate_size // tp
    v_r = cfg.vocab_size // tp

    mesh = AbstractMesh(
        (tp,), ("tp",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    with use_abstract_mesh(mesh):
        step = make_ergo_decode_step(
            mesh,
            cfg,
            T=4,
            max_reqs=max_reqs,
            page_size=128,
            hier=6,
            interpret=False,
            return_logits=False,
            return_hidden=True,
            per_layer_kv=True,
            two_page_tables=True,
            k_tile=1024,
            n_tile=1024,
        )
        sp_rep = NamedSharding(mesh, P())
        sp_tp = NamedSharding(mesh, P("tp"))
        sp_kv = NamedSharding(mesh, P(None, None, "tp", None, None))
        ctrl_s = jax.ShapeDtypeStruct((3, mr), jnp.int32, sharding=sp_rep)
        pt_s = jax.ShapeDtypeStruct((max_reqs, 32), jnp.int32, sharding=sp_rep)
        w_s = {
            "emb": jax.ShapeDtypeStruct((tp, v_r, h), jnp.float32, sharding=sp_tp),
            "lmw": jax.ShapeDtypeStruct((tp, h, v_r), jnp.bfloat16, sharding=sp_tp),
            "fnorm": jax.ShapeDtypeStruct((tp, h), jnp.float32, sharding=sp_tp),
            "wqkv": jax.ShapeDtypeStruct(
                (tp, l_tot, h, qkv_w), jnp.bfloat16, sharding=sp_tp
            ),
            "wo": jax.ShapeDtypeStruct(
                (tp, l_tot, nh * cfg.head_dim, h), jnp.bfloat16, sharding=sp_tp
            ),
            "smalls": jax.ShapeDtypeStruct(
                (tp, l_tot, 9, h), jnp.float32, sharding=sp_tp
            ),
            "qk_norms": jax.ShapeDtypeStruct(
                (tp, l_tot, 2, cfg.head_dim), jnp.float32, sharding=sp_tp
            ),
            "dense_up": jax.ShapeDtypeStruct(
                (tp, l_dense, h, i_dense_r), jnp.bfloat16, sharding=sp_tp
            ),
            "dense_down": jax.ShapeDtypeStruct(
                (tp, l_dense, i_dense_r, h), jnp.bfloat16, sharding=sp_tp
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
                (tp, l_moe, er, h, i_moe), jnp.float4_e2m1fn, sharding=sp_tp
            ),
            "e_down": jax.ShapeDtypeStruct(
                (tp, l_moe, er, i_moe, h), jnp.float4_e2m1fn, sharding=sp_tp
            ),
            "e_up_s": jax.ShapeDtypeStruct(
                (tp, l_moe, er, h // 32, 1, i_moe), jnp.float32, sharding=sp_tp
            ),
            "e_down_s": jax.ShapeDtypeStruct(
                (tp, l_moe, er, i_moe // 32, 1, h), jnp.float32, sharding=sp_tp
            ),
        }
        kv_s = tuple(
            jax.ShapeDtypeStruct(
                (64, 128, tp, 4, cfg.head_dim), jnp.float8_e4m3fn, sharding=sp_kv
            )
            for _ in range(l_tot)
        )
        exp = jax.export.export(step, platforms=["tpu"])(ctrl_s, pt_s, pt_s, w_s, kv_s)
        mlir = exp.mlir_module()
        assert "tpu_custom_call" in mlir


@pytest.mark.parametrize(("layout", "max_reqs"), [("tp", 1), ("tp", 16), ("dp4", 8)])
def test_tpu7x_abstract_mesh_lowering_layer_pt_group(
    layout: str, max_reqs: int
) -> None:
    cfg = ErgoMegakernelConfig(quantization="mxfp4", aux_layers=(2, 17, 32, 47, 62))
    is_dp = layout == "dp4"
    dp_size = 4 if is_dp else 1
    tp = 8 if is_dp else 32
    ep = 32
    mr = max(8, max_reqs * 4)
    h = cfg.hidden_size
    nh = cfg.num_attention_heads // tp
    qkv_w = (nh + 2) * cfg.head_dim
    l_tot = cfg.num_hidden_layers
    l_dense = cfg.num_dense_blocks
    l_moe = cfg.num_moe_layers
    er = cfg.num_experts // ep
    i_moe = cfg.moe_intermediate_size
    is_r = cfg.shared_intermediate_size // tp
    i_dense_r = cfg.first_dense_intermediate_size // tp
    v_r = cfg.vocab_size // tp
    # 10 SWA groups (size 5, except 48 SWA + 16 GL interleaved -> 14 dense groups).
    n_groups = 14
    layer_pt_group = tuple(i % n_groups for i in range(l_tot))

    mesh = (
        AbstractMesh(
            (4, 8), ("dp", "tp"), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
        )
        if is_dp
        else AbstractMesh(
            (tp,), ("tp",), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
        )
    )
    with use_abstract_mesh(mesh):
        step = make_ergo_decode_step(
            mesh,
            cfg,
            T=4,
            max_reqs=max_reqs,
            page_size=128,
            hier=None if is_dp else 6,
            layout=layout,
            interpret=False,
            return_logits=False,
            return_hidden=True,
            per_layer_kv=True,
            layer_pt_group=layer_pt_group,
            k_tile=1024,
            n_tile=1024,
            expert_n_tile=512 if (is_dp and mr >= 32) else None,
            expert_buffer_count=2 if (is_dp and mr >= 32) else None,
        )
        sp_in = NamedSharding(mesh, P("dp") if is_dp else P())
        sp_nr = NamedSharding(mesh, P("tp"))
        sp_ep = NamedSharding(mesh, P(("dp", "tp")) if is_dp else P("tp"))
        sp_kv = NamedSharding(
            mesh,
            P("dp", None, "tp", None, None)
            if is_dp
            else P(None, None, "tp", None, None),
        )
        ctrl_s = jax.ShapeDtypeStruct(
            (dp_size, 3, mr) if is_dp else (3, mr), jnp.int32, sharding=sp_in
        )
        pt_s = jax.ShapeDtypeStruct(
            (dp_size, n_groups * max_reqs, 32) if is_dp else (n_groups * max_reqs, 32),
            jnp.int32,
            sharding=sp_in,
        )
        w_s = {
            "emb": jax.ShapeDtypeStruct((tp, v_r, h), jnp.float32, sharding=sp_nr),
            "lmw": jax.ShapeDtypeStruct((tp, h, v_r), jnp.bfloat16, sharding=sp_nr),
            "fnorm": jax.ShapeDtypeStruct((tp, h), jnp.float32, sharding=sp_nr),
            "wqkv": jax.ShapeDtypeStruct(
                (tp, l_tot, h, qkv_w), jnp.bfloat16, sharding=sp_nr
            ),
            "wo": jax.ShapeDtypeStruct(
                (tp, l_tot, nh * cfg.head_dim, h), jnp.bfloat16, sharding=sp_nr
            ),
            "smalls": jax.ShapeDtypeStruct(
                (tp, l_tot, 9, h), jnp.float32, sharding=sp_nr
            ),
            "qk_norms": jax.ShapeDtypeStruct(
                (tp, l_tot, 2, cfg.head_dim), jnp.float32, sharding=sp_nr
            ),
            "dense_up": jax.ShapeDtypeStruct(
                (tp, l_dense, h, i_dense_r), jnp.bfloat16, sharding=sp_nr
            ),
            "dense_down": jax.ShapeDtypeStruct(
                (tp, l_dense, i_dense_r, h), jnp.bfloat16, sharding=sp_nr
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
                (ep, l_moe, er, h, i_moe), jnp.float4_e2m1fn, sharding=sp_ep
            ),
            "e_down": jax.ShapeDtypeStruct(
                (ep, l_moe, er, i_moe, h), jnp.float4_e2m1fn, sharding=sp_ep
            ),
            "e_up_s": jax.ShapeDtypeStruct(
                (ep, l_moe, er, h // 32, 1, i_moe), jnp.float32, sharding=sp_ep
            ),
            "e_down_s": jax.ShapeDtypeStruct(
                (ep, l_moe, er, i_moe // 32, 1, h), jnp.float32, sharding=sp_ep
            ),
        }
        kv_s = tuple(
            jax.ShapeDtypeStruct(
                (dp_size * 64, 128, tp, 4, cfg.head_dim),
                jnp.float8_e4m3fn,
                sharding=sp_kv,
            )
            for _ in range(l_tot)
        )
        exp = jax.export.export(step, platforms=["tpu"])(ctrl_s, pt_s, w_s, kv_s)
        mlir = exp.mlir_module()
        assert "tpu_custom_call" in mlir


if __name__ == "__main__":
    _SUBTESTS[sys.argv[1]]()

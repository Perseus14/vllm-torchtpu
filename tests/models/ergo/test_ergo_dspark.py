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
"""CPU unit tests for Amazon-FMR/Ergo + Amazon-FMR/Ergo-dspark wiring."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Qwen3Config
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationConfig, CompilationMode
from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.models import ModelRegistry
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

from vllm_torchtpu.models.ergo.config import ErgoConfig
from vllm_torchtpu.models.vllm import promote_dspark_config, register_models
from vllm_torchtpu.spec_decode.utils import (
    maybe_share_embeddings,
    maybe_share_lm_head,
    normalize_draft_config,
)


@pytest.fixture(scope="module", autouse=True)
def _cpu_platform_without_tpu_device():
    with pytest.MonkeyPatch.context() as patch:
        try:
            torch.device("tpu")
        except RuntimeError:
            from vllm.platforms import current_platform

            patch.setattr(current_platform, "device_name", "cpu")
            patch.setattr(current_platform, "device_type", "cpu")
        yield


class _EagerAttention(nn.Module):
    """Minimal causal/non-causal GQA stand-in for CPU attention."""

    def __init__(self, num_heads, head_size, scale, num_kv_heads, **kwargs):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.window = kwargs.get("per_layer_sliding_window")
        self.layer_name = kwargs.get("prefix", "")

    def forward(self, q, k, v):
        tokens = q.shape[0]
        q = q.reshape(tokens, self.num_heads, self.head_size).transpose(0, 1)
        k = k.reshape(tokens, self.num_kv_heads, self.head_size).transpose(0, 1)
        v = v.reshape(tokens, self.num_kv_heads, self.head_size).transpose(0, 1)
        groups = self.num_heads // self.num_kv_heads
        k, v = k.repeat_interleave(groups, 0), v.repeat_interleave(groups, 0)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.scale
        position = torch.arange(tokens)
        mask = position[None, :] <= position[:, None]
        if self.window is not None:
            mask &= position[:, None] - position[None, :] < self.window
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        return torch.matmul(weights, v).transpose(0, 1).reshape(tokens, -1)


def _draft_hf_config(*, full_size: bool = False) -> Qwen3Config:
    if full_size:
        return Qwen3Config(
            architectures=["Qwen3DSparkModel"],
            vocab_size=262144,
            draft_vocab_size=262144,
            hidden_size=8192,
            intermediate_size=16384,
            hidden_act="silu",
            num_hidden_layers=5,
            num_attention_heads=64,
            num_key_value_heads=8,
            head_dim=128,
            rms_norm_eps=1e-12,
            rope_theta=1000000,
            rope_parameters={"rope_theta": 1000000, "rope_type": "default"},
            sliding_window=32768,
            use_sliding_window=True,
            layer_types=["sliding_attention"] * 5,
            max_position_embeddings=1048576,
            block_size=8,
            tie_word_embeddings=False,
            dtype="bfloat16",
            dflash_config={
                "attention_mode": "gqa",
                "confidence_head_alpha": 1.0,
                "confidence_head_with_markov": True,
                "enable_confidence_head": True,
                "markov_head_type": "vanilla",
                "markov_rank": 256,
                "mask_token_id": 4,
                "projector_type": "dspark",
                "target_layer_ids": [1, 16, 31, 46, 61],
            },
        )
    return Qwen3Config(
        architectures=["Qwen3DSparkModel"],
        vocab_size=96,
        draft_vocab_size=96,
        hidden_size=32,
        intermediate_size=48,
        hidden_act="silu",
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-12,
        rope_theta=1000000,
        rope_parameters={"rope_theta": 1000000, "rope_type": "default"},
        sliding_window=32768,
        use_sliding_window=True,
        layer_types=["sliding_attention", "sliding_attention"],
        max_position_embeddings=128,
        block_size=8,
        tie_word_embeddings=False,
        # Nested-only placement tests promote_dspark_config before init.
        dflash_config={
            "attention_mode": "gqa",
            "confidence_head_alpha": 1.0,
            "confidence_head_with_markov": True,
            "enable_confidence_head": True,
            "markov_head_type": "vanilla",
            "markov_rank": 16,
            "mask_token_id": 4,
            "projector_type": "dspark",
            "target_layer_ids": [1, 3],
        },
    )


def _target_hf_config(*, full_size: bool = False) -> ErgoConfig:
    if full_size:
        return ErgoConfig()
    return ErgoConfig(
        vocab_size=96,
        hidden_size=32,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        global_attention_every_n_layers=4,
        local_attention_window=4,
        num_dense_blocks=1,
        first_dense_intermediate_size=48,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_intermediate_size=24,
    )


def _make_vllm_config(target_hf: ErgoConfig, draft_hf: Qwen3Config) -> VllmConfig:
    cfg = VllmConfig(
        device_config=DeviceConfig("cpu"),
        compilation_config=CompilationConfig(mode=CompilationMode.NONE),
    )
    cfg.model_config = SimpleNamespace(
        hf_config=target_hf,
        hf_text_config=target_hf,
        dtype=torch.bfloat16,
        max_model_len=128,
        quantization=None,
        head_dtype=None,
        get_vocab_size=lambda: target_hf.vocab_size,
        get_hidden_size=lambda: target_hf.hidden_size,
        get_total_num_hidden_layers=lambda: target_hf.num_hidden_layers,
    )
    cfg.parallel_config = SimpleNamespace(
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        tensor_parallel_size=1,
        data_parallel_size=1,
        enable_eplb=False,
        enable_expert_parallel=False,
        expert_placement_strategy="linear",
    )
    cfg.load_config = SimpleNamespace(load_format="safetensors")
    cfg.quant_config = None
    draft_model_config = SimpleNamespace(
        model="Amazon-FMR/Ergo-dspark",
        revision=None,
        hf_config=draft_hf,
        hf_text_config=draft_hf,
        dtype=torch.bfloat16,
        max_model_len=128,
        quantization=None,
        quant_config=None,
        architectures=list(draft_hf.architectures),
        get_vocab_size=lambda: draft_hf.vocab_size,
    )
    cfg.speculative_config = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=8,
        draft_model_config=draft_model_config,
        target_model_config=cfg.model_config,
        speculator_config_class=DSparkSpeculatorConfig,
        dspark_draft_topk=None,
        draft_lm_head_quantization=None,
        enable_adaptive_verification=True,
    )
    return cfg


def test_qwen3_dspark_registration_preserves_dsv4_and_rewrites_qwen3():
    """Qwen3 DSpark resolves to TPUQwen3DSparkForCausalLM without breaking DSV4."""
    from vllm_torchtpu.models.vllm.deepseek_v4.dspark import DSparkDeepseekV4ForCausalLM
    from vllm_torchtpu.models.vllm.qwen3_dspark import TPUQwen3DSparkForCausalLM

    register_models()
    dsv4_cls = ModelRegistry.models["DSparkDraftModel"].load_model_cls()
    qwen3_cls = ModelRegistry.models["Qwen3DSparkModel"].load_model_cls()
    assert dsv4_cls is DSparkDeepseekV4ForCausalLM
    assert qwen3_cls is TPUQwen3DSparkForCausalLM

    hf_cfg = SimpleNamespace(
        architectures=["DSparkDraftModel"],
        model_type="qwen3",
        updates={},
        update=lambda d: setattr(hf_cfg, "architectures", d["architectures"]),
    )
    overridden = SpeculativeConfig.hf_config_override(hf_cfg)
    assert overridden.architectures == ["Qwen3DSparkModel"]


def test_promote_dspark_config_promotes_nested_fields_without_overwriting():
    cfg = Qwen3Config(
        dflash_config={
            "markov_rank": 256,
            "enable_confidence_head": True,
            "confidence_head_with_markov": True,
            "mask_token_id": 4,
            "target_layer_ids": [1, 16, 31, 46, 61],
        },
        eagle_config={"markov_rank": 64},
    )
    promote_dspark_config(cfg)
    assert cfg.markov_rank == 256
    assert cfg.enable_confidence_head is True
    assert cfg.confidence_head_with_markov is True
    normalized = normalize_draft_config(cfg)
    assert normalized["mask_token_id"] == 4
    assert normalized["target_layer_ids"] == [1, 16, 31, 46, 61]

    # Explicit top-level fields win over nested sections.
    explicit = Qwen3Config(markov_rank=128, dflash_config={"markov_rank": 256})
    promote_dspark_config(explicit)
    assert explicit.markov_rank == 128


@torch.inference_mode()
def test_ergo_aux_hidden_states_and_tpu_qwen3_dspark_forward(dist_ctx, monkeypatch):
    """End-to-end target aux states + shared FP32 embed/BF16 lm_head + DSpark heads."""
    from vllm.model_executor.models import qwen3_dflash
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_torchtpu.models.ergo import model as ergo_model
    from vllm_torchtpu.models.vllm.qwen3_dspark import TPUQwen3DSparkForCausalLM

    monkeypatch.setattr(ergo_model, "Attention", _EagerAttention)
    monkeypatch.setattr(qwen3_dflash, "Attention", _EagerAttention)

    target_hf = _target_hf_config(full_size=False)
    draft_hf = _draft_hf_config(full_size=False)
    vllm_cfg = _make_vllm_config(target_hf, draft_hf)

    with (
        set_current_vllm_config(vllm_cfg),
        set_default_torch_dtype(torch.bfloat16),
        torch.inference_mode(False),
    ):
        target = ergo_model.ErgoForCausalLM(vllm_config=vllm_cfg)
        draft = TPUQwen3DSparkForCausalLM(vllm_config=vllm_cfg)

    for name, param in target.named_parameters():
        if param.dtype.is_floating_point:
            param.data.normal_(std=0.02)
    draft_weights = []
    rng = torch.Generator().manual_seed(91)
    hidden, inter, vocab, rank = 32, 48, 96, 16
    q_dim, kv_dim = 4 * 8, 2 * 8
    draft_weights.extend(
        [
            (
                "fc.weight",
                torch.randn(hidden, 2 * hidden, generator=rng).bfloat16() / 8,
            ),
            ("hidden_norm.weight", torch.ones(hidden, dtype=torch.bfloat16)),
            ("norm.weight", torch.ones(hidden, dtype=torch.bfloat16)),
            (
                "confidence_head.proj.weight",
                torch.randn(1, hidden + rank, generator=rng).bfloat16() / 8,
            ),
            ("confidence_head.proj.bias", torch.zeros(1, dtype=torch.bfloat16)),
            (
                "markov_head.markov_w1.weight",
                torch.randn(vocab, rank, generator=rng).bfloat16() / 8,
            ),
            (
                "markov_head.markov_w2.weight",
                torch.randn(vocab, rank, generator=rng).bfloat16() / 8,
            ),
        ]
    )
    for idx in range(draft_hf.num_hidden_layers):
        draft_weights.extend(
            [
                (
                    f"layers.{idx}.input_layernorm.weight",
                    torch.ones(hidden, dtype=torch.bfloat16),
                ),
                (
                    f"layers.{idx}.post_attention_layernorm.weight",
                    torch.ones(hidden, dtype=torch.bfloat16),
                ),
                (
                    f"layers.{idx}.self_attn.q_norm.weight",
                    torch.ones(8, dtype=torch.bfloat16),
                ),
                (
                    f"layers.{idx}.self_attn.k_norm.weight",
                    torch.ones(8, dtype=torch.bfloat16),
                ),
                (
                    f"layers.{idx}.self_attn.q_proj.weight",
                    torch.randn(q_dim, hidden, generator=rng).bfloat16()
                    / math.sqrt(hidden),
                ),
                (
                    f"layers.{idx}.self_attn.k_proj.weight",
                    torch.randn(kv_dim, hidden, generator=rng).bfloat16()
                    / math.sqrt(hidden),
                ),
                (
                    f"layers.{idx}.self_attn.v_proj.weight",
                    torch.randn(kv_dim, hidden, generator=rng).bfloat16()
                    / math.sqrt(hidden),
                ),
                (
                    f"layers.{idx}.self_attn.o_proj.weight",
                    torch.randn(hidden, q_dim, generator=rng).bfloat16()
                    / math.sqrt(q_dim),
                ),
                (
                    f"layers.{idx}.mlp.gate_proj.weight",
                    torch.randn(inter, hidden, generator=rng).bfloat16()
                    / math.sqrt(hidden),
                ),
                (
                    f"layers.{idx}.mlp.up_proj.weight",
                    torch.randn(inter, hidden, generator=rng).bfloat16()
                    / math.sqrt(hidden),
                ),
                (
                    f"layers.{idx}.mlp.down_proj.weight",
                    torch.randn(hidden, inter, generator=rng).bfloat16()
                    / math.sqrt(inter),
                ),
            ]
        )
    draft.load_weights(draft_weights)
    assert draft.has_own_embed_tokens is False
    assert draft.has_own_lm_head is False

    for module in (target, draft):
        for child in module.modules():
            qm = getattr(child, "quant_method", None)
            if qm is not None:
                qm.process_weights_after_loading(child)
    # Exercise TPU _build_context_kv_buffers on flipped [in, out] qkv_proj weights.
    monkeypatch.setattr(qwen3_dflash.current_platform, "is_cpu", lambda: False)
    draft.process_weights_after_loading()

    maybe_share_embeddings(draft, target, tp_layout_matches=True, force_share=False)
    maybe_share_lm_head(
        draft, target, draft_replicated=False, tp_layout_matches=True, force_share=False
    )

    input_ids = torch.tensor([1, 4, 7, 12], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long)
    # Unset aux layers -> plain tensor return.
    plain_out = target(input_ids, positions)
    assert isinstance(plain_out, torch.Tensor) and plain_out.dtype == torch.bfloat16

    with pytest.raises(ValueError, match="Invalid Ergo aux hidden-state layers"):
        target.set_aux_hidden_state_layers((99,))

    target_layers = tuple(i + 1 for i in draft_hf.dflash_config["target_layer_ids"])
    target.set_aux_hidden_state_layers(target_layers)
    out, aux = target(input_ids, positions)
    torch.testing.assert_close(out, plain_out, rtol=0, atol=0)
    assert len(aux) == 2 and all(t.dtype == torch.float32 for t in aux)

    # combine_hidden_states handles FP32 aux hidden states -> BF16.
    combined = draft.combine_hidden_states(torch.cat(aux, dim=-1))
    assert combined.dtype == torch.bfloat16 and combined.shape == (4, hidden)

    # _fused_kv_weight must hold [L * 2 * kv_dim, hidden] matching per-layer K/V.
    assert draft.model._fused_kv_weight is not None
    assert draft.model._fused_kv_weight.shape == (2 * 2 * kv_dim, hidden)
    normed_ctx = draft.model.hidden_norm(combined)
    fused_kv = torch.nn.functional.linear(
        normed_ctx, draft.model._fused_kv_weight, draft.model._fused_kv_bias
    )
    per_layer_kv = torch.cat(
        [
            layer.self_attn.qkv_proj(normed_ctx)[0][:, q_dim:]
            for layer in draft.model.layers
        ],
        dim=-1,
    )
    torch.testing.assert_close(fused_kv, per_layer_kv, rtol=0, atol=1e-5)

    # embed_input_ids shares FP32 Ergo embed_tokens and rounds to BF16.
    embeds = draft.embed_input_ids(input_ids)
    assert embeds.dtype == torch.bfloat16
    draft_hidden = draft.model(input_ids, positions)
    assert draft_hidden.dtype == torch.bfloat16 and draft_hidden.shape == (4, hidden)
    draft_logits = draft.compute_draft_logits(draft_hidden)
    markov_emb = draft.markov_embed(input_ids)
    markov_bias = draft.markov_bias(markov_emb)
    conf = draft.compute_confidence(draft_hidden, markov_emb)
    assert draft_logits.shape == (4, vocab)
    assert markov_bias.shape == (4, vocab)
    assert conf.shape == (4,) and ((conf >= 0) & (conf <= 1)).all()


def test_released_ergo_dspark_tensors_map_onto_model(dist_ctx, monkeypatch):
    """All 62 tensors of Amazon-FMR/Ergo-dspark map cleanly on meta device."""
    from vllm.model_executor.models import qwen3_dflash
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_torchtpu.models.vllm.qwen3_dspark import TPUQwen3DSparkForCausalLM

    monkeypatch.setattr(qwen3_dflash, "Attention", _EagerAttention)
    target_hf = _target_hf_config(full_size=True)
    draft_hf = _draft_hf_config(full_size=True)
    vllm_cfg = _make_vllm_config(target_hf, draft_hf)

    with (
        set_current_vllm_config(vllm_cfg),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("meta"),
    ):
        draft = TPUQwen3DSparkForCausalLM(vllm_config=vllm_cfg)

    released_shapes = {
        "fc.weight": (8192, 40960),
        "hidden_norm.weight": (8192,),
        "norm.weight": (8192,),
        "confidence_head.proj.weight": (1, 8448),
        "confidence_head.proj.bias": (1,),
        "markov_head.markov_w1.weight": (262144, 256),
        "markov_head.markov_w2.weight": (262144, 256),
    }
    for i in range(5):
        released_shapes |= {
            f"layers.{i}.input_layernorm.weight": (8192,),
            f"layers.{i}.post_attention_layernorm.weight": (8192,),
            f"layers.{i}.self_attn.q_norm.weight": (128,),
            f"layers.{i}.self_attn.k_norm.weight": (128,),
            f"layers.{i}.self_attn.q_proj.weight": (8192, 8192),
            f"layers.{i}.self_attn.k_proj.weight": (1024, 8192),
            f"layers.{i}.self_attn.v_proj.weight": (1024, 8192),
            f"layers.{i}.self_attn.o_proj.weight": (8192, 8192),
            f"layers.{i}.mlp.gate_proj.weight": (16384, 8192),
            f"layers.{i}.mlp.up_proj.weight": (16384, 8192),
            f"layers.{i}.mlp.down_proj.weight": (8192, 16384),
        }
    assert len(released_shapes) == 62

    # Check every checkpoint tensor routes to a parameter with matching shape.
    params = dict(draft.named_parameters())
    assert draft.model.fc.weight.shape == (8192, 40960)
    assert draft.model.confidence_head is not None
    assert draft.model.confidence_head.proj.weight.shape == (1, 8448)
    assert draft.model.markov_head.markov_w2.weight.shape == (262144, 256)
    for name, shape in released_shapes.items():
        mapped = draft.model.hf_to_vllm_mapper._map_name_with_shard(f"model.{name}")
        if mapped is not None:
            param_name, shard_id = mapped
            assert param_name in params, f"{name} -> {param_name} missing"
            if shard_id in ("q", 0, 1):
                continue
        else:
            param_name = f"model.{name}"
            assert param_name in params, f"{name} -> {param_name} missing"
            assert params[param_name].shape == shape, (name, params[param_name].shape)


def test_tpu_qwen3_dspark_sets_compile_prefix_before_wrapper_init(
    dist_ctx, monkeypatch, caplog
):
    """TPUQwen3DSparkModel sets self.prefix before super().__init__."""
    import logging

    from vllm.model_executor.models import qwen3_dflash
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_torchtpu import _patch_vllm_compile_prefix_isolation
    from vllm_torchtpu.models.vllm.qwen3_dspark import TPUQwen3DSparkForCausalLM

    _patch_vllm_compile_prefix_isolation()
    monkeypatch.setattr(qwen3_dflash, "Attention", _EagerAttention)

    target_hf = _target_hf_config(full_size=False)
    draft_hf = _draft_hf_config(full_size=False)
    vllm_cfg = _make_vllm_config(target_hf, draft_hf)
    vllm_cfg.compilation_config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        custom_ops=["none"],
    )

    with (
        caplog.at_level(logging.WARNING),
        set_current_vllm_config(vllm_cfg),
        set_default_torch_dtype(torch.bfloat16),
    ):
        draft = TPUQwen3DSparkForCausalLM(vllm_config=vllm_cfg, prefix="draft_head")

    assert draft.model.prefix == "draft_head.model"
    assert draft.model._compile_prefix == "draft_head.model"
    assert not any("compile_prefix isolation" in rec.message for rec in caplog.records)


@torch.inference_mode()
def test_ergo_dspark_end_to_end_parity_against_reference(dist_ctx, monkeypatch):
    """Ergo aux hidden states/logits match HF reference and DSpark matches upstream."""
    import copy

    from vllm.model_executor.models import qwen3_dflash
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
    from vllm.utils.torch_utils import set_default_torch_dtype

    from tests.models.ergo import reference
    from vllm_torchtpu.models.ergo import model as ergo_model
    from vllm_torchtpu.models.vllm.qwen3_dspark import TPUQwen3DSparkForCausalLM

    monkeypatch.setattr(ergo_model, "Attention", _EagerAttention)
    monkeypatch.setattr(qwen3_dflash, "Attention", _EagerAttention)

    target_hf = _target_hf_config(full_size=False)
    draft_hf = _draft_hf_config(full_size=False)
    vllm_cfg = _make_vllm_config(target_hf, draft_hf)

    draft_hf_upstream = copy.deepcopy(draft_hf)
    promote_dspark_config(draft_hf_upstream)
    vllm_cfg_upstream = copy.copy(vllm_cfg)
    vllm_cfg_upstream.speculative_config = copy.copy(vllm_cfg.speculative_config)
    vllm_cfg_upstream.speculative_config.draft_model_config = copy.copy(
        vllm_cfg.speculative_config.draft_model_config
    )
    vllm_cfg_upstream.speculative_config.draft_model_config.hf_config = (
        draft_hf_upstream
    )

    with (
        set_current_vllm_config(vllm_cfg),
        set_default_torch_dtype(torch.bfloat16),
        torch.inference_mode(False),
    ):
        target = ergo_model.ErgoForCausalLM(vllm_config=vllm_cfg)
        draft_tpu = TPUQwen3DSparkForCausalLM(vllm_config=vllm_cfg)
    with (
        set_current_vllm_config(vllm_cfg_upstream),
        set_default_torch_dtype(torch.bfloat16),
        torch.inference_mode(False),
    ):
        draft_upstream = Qwen3DSparkForCausalLM(vllm_config=vllm_cfg_upstream)

    torch.manual_seed(123)
    for param in target.parameters():
        if param.dtype.is_floating_point:
            param.data.normal_(std=0.02)

    vocab_size = target_hf.vocab_size
    ckpt_target: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": target.model.embed_tokens.weight[:vocab_size]
        .detach()
        .clone(),
        "norm.weight": target.model.norm.weight.detach().clone(),
        "output.weight": target.lm_head.weight[:vocab_size].detach().clone(),
    }
    for l_idx, layer in enumerate(target.model.layers):
        px = f"layers.{l_idx}"
        ckpt_target[f"{px}.attention_norm.weight"] = (
            layer.attention_norm.weight.detach().clone()
        )
        ckpt_target[f"{px}.attention.wqkv.weight"] = (
            layer.attention.wqkv.weight.detach().clone()
        )
        ckpt_target[f"{px}.attention.wo.weight"] = (
            layer.attention.wo.weight.detach().clone()
        )
        ckpt_target[f"{px}.attention.q_norm.weight"] = (
            layer.attention.q_norm.weight.detach().clone()
        )
        ckpt_target[f"{px}.attention.k_norm.weight"] = (
            layer.attention.k_norm.weight.detach().clone()
        )
        ckpt_target[f"{px}.post_attention_norm.weight"] = (
            layer.post_attention_norm.weight.detach().clone()
        )
        ckpt_target[f"{px}.post_attention_residual.scale"] = (
            layer.post_attention_residual.scale.detach().clone()
        )
        layer.post_attention_residual._refresh_coeffs()
        ckpt_target[f"{px}.ffn_norm.weight"] = layer.ffn_norm.weight.detach().clone()
        ckpt_target[f"{px}.post_ffn_norm.weight"] = (
            layer.post_ffn_norm.weight.detach().clone()
        )
        ckpt_target[f"{px}.post_ffn_residual.scale"] = (
            layer.post_ffn_residual.scale.detach().clone()
        )
        layer.post_ffn_residual._refresh_coeffs()
        ff = layer.feed_forward
        if l_idx < target_hf.num_dense_blocks:
            ckpt_target[f"{px}.feed_forward.up.weight"] = ff.up.weight.detach().clone()
            ckpt_target[f"{px}.feed_forward.down.weight"] = (
                ff.down.weight.detach().clone()
            )
        else:
            ckpt_target[f"{px}.feed_forward.gate_kernel"] = (
                ff.gate.weight.detach().t().clone()
            )
            ckpt_target[f"{px}.feed_forward.router_bias"] = (
                ff.gate.e_score_correction_bias.detach().clone()
            )
            ckpt_target[f"{px}.feed_forward.up_proj"] = (
                ff.experts.up_proj.detach().clone()
            )
            ckpt_target[f"{px}.feed_forward.down_proj"] = (
                ff.experts.down_proj.detach().clone()
            )
            ckpt_target[f"{px}.feed_forward.expert_output_norm.scale"] = (
                ff.expert_output_norm.scale.detach().clone()
            )
            ckpt_target[f"{px}.feed_forward.shared_up_proj"] = (
                ff.shared_up_proj.weight.detach().t().clone()
            )
            ckpt_target[f"{px}.feed_forward.shared_down_proj"] = (
                ff.shared_down_proj.weight.detach().t().clone()
            )
            ckpt_target[f"{px}.feed_forward.shared_expert_output_norm.scale"] = (
                ff.shared_expert_output_norm.scale.detach().clone()
            )

    draft_weights = _tiny_draft_weights(draft_hf)
    draft_tpu.load_weights(draft_weights)
    draft_upstream.load_weights(draft_weights)
    for mod in (target, draft_tpu, draft_upstream):
        for child in mod.modules():
            qm = getattr(child, "quant_method", None)
            if qm is not None:
                qm.process_weights_after_loading(child)
    monkeypatch.setattr(qwen3_dflash.current_platform, "is_cpu", lambda: False)
    draft_tpu.process_weights_after_loading()
    draft_upstream.process_weights_after_loading()

    for draft_mod in (draft_tpu, draft_upstream):
        maybe_share_embeddings(
            draft_mod, target, tp_layout_matches=True, force_share=False
        )
        maybe_share_lm_head(
            draft_mod,
            target,
            draft_replicated=False,
            tp_layout_matches=True,
            force_share=False,
        )

    input_ids = torch.tensor([1, 5, 17, 4, 42, 7], dtype=torch.long)
    positions = torch.arange(len(input_ids), dtype=torch.long)
    target_layer_ids = draft_hf.dflash_config["target_layer_ids"]
    target.set_aux_hidden_state_layers(tuple(i + 1 for i in target_layer_ids))

    t_hidden, t_aux = target(input_ids, positions)
    t_logits = target.compute_logits(t_hidden)
    ref_streams = reference.reference_hidden_states(target_hf, ckpt_target, input_ids)
    ref_logits = reference.reference_logits(target_hf, ckpt_target, input_ids)
    torch.testing.assert_close(t_logits, ref_logits, rtol=0, atol=1e-4)
    for idx, tid in enumerate(target_layer_ids):
        torch.testing.assert_close(t_aux[idx], ref_streams[tid + 1], rtol=0, atol=1e-6)

    ctx_cat = torch.cat(t_aux, dim=-1)
    comb_tpu = draft_tpu.combine_hidden_states(ctx_cat)
    comb_up = draft_upstream.combine_hidden_states(ctx_cat)
    torch.testing.assert_close(comb_tpu, comb_up, rtol=0, atol=0)

    norm_ctx_tpu = draft_tpu.model.hidden_norm(comb_tpu)
    norm_ctx_up = draft_upstream.model.hidden_norm(comb_up)
    kv_tpu = torch.nn.functional.linear(
        norm_ctx_tpu,
        draft_tpu.model._fused_kv_weight,
        draft_tpu.model._fused_kv_bias,
    )
    kv_up = torch.nn.functional.linear(
        norm_ctx_up,
        draft_upstream.model._fused_kv_weight,
        draft_upstream.model._fused_kv_bias,
    )
    torch.testing.assert_close(kv_tpu, kv_up, rtol=0, atol=1e-5)

    q_ids = torch.tensor([42, 4, 4, 4, 4, 4, 4, 4], dtype=torch.long)
    q_pos = torch.arange(6, 14, dtype=torch.long)
    q_embeds_tpu = draft_tpu.embed_input_ids(q_ids)
    q_embeds_up = draft_upstream.embed_input_ids(q_ids).to(torch.bfloat16)
    torch.testing.assert_close(q_embeds_tpu, q_embeds_up, rtol=0, atol=0)

    h_tpu = draft_tpu.forward(q_ids, q_pos)
    h_up = draft_upstream.forward(q_ids, q_pos, inputs_embeds=q_embeds_up)
    torch.testing.assert_close(h_tpu, h_up, rtol=0, atol=0)

    l_tpu = draft_tpu.compute_draft_logits(h_tpu)
    l_up = draft_upstream.compute_draft_logits(h_up)
    torch.testing.assert_close(l_tpu, l_up, rtol=0, atol=0)

    m_tpu = draft_tpu.markov_bias(draft_tpu.markov_embed(q_ids))
    m_up = draft_upstream.markov_bias(draft_upstream.markov_embed(q_ids))
    torch.testing.assert_close(m_tpu, m_up, rtol=0, atol=0)

    c_tpu = draft_tpu.compute_confidence(h_tpu, draft_tpu.markov_embed(q_ids))
    c_up = draft_upstream.compute_confidence(h_up, draft_upstream.markov_embed(q_ids))
    torch.testing.assert_close(c_tpu, c_up, rtol=0, atol=0)


def _tiny_draft_weights(draft_hf: Qwen3Config) -> list[tuple[str, torch.Tensor]]:
    """Deterministic tiny DSpark draft weights matching `_draft_hf_config()`."""
    rng = torch.Generator().manual_seed(91)
    hidden, inter, vocab, rank = 32, 48, 96, 16
    q_dim, kv_dim = 4 * 8, 2 * 8
    draft_weights = [
        ("fc.weight", torch.randn(hidden, 2 * hidden, generator=rng).bfloat16() / 8),
        ("hidden_norm.weight", torch.ones(hidden, dtype=torch.bfloat16)),
        ("norm.weight", torch.ones(hidden, dtype=torch.bfloat16)),
        (
            "confidence_head.proj.weight",
            torch.randn(1, hidden + rank, generator=rng).bfloat16() / 8,
        ),
        ("confidence_head.proj.bias", torch.zeros(1, dtype=torch.bfloat16)),
        (
            "markov_head.markov_w1.weight",
            torch.randn(vocab, rank, generator=rng).bfloat16() / 8,
        ),
        (
            "markov_head.markov_w2.weight",
            torch.randn(vocab, rank, generator=rng).bfloat16() / 8,
        ),
    ]
    for idx in range(draft_hf.num_hidden_layers):
        draft_weights.extend(
            [
                (
                    f"layers.{idx}.input_layernorm.weight",
                    torch.ones(hidden, dtype=torch.bfloat16),
                ),
                (
                    f"layers.{idx}.post_attention_layernorm.weight",
                    torch.ones(hidden, dtype=torch.bfloat16),
                ),
                (
                    f"layers.{idx}.self_attn.q_norm.weight",
                    torch.ones(8, dtype=torch.bfloat16),
                ),
                (
                    f"layers.{idx}.self_attn.k_norm.weight",
                    torch.ones(8, dtype=torch.bfloat16),
                ),
                (
                    f"layers.{idx}.self_attn.q_proj.weight",
                    torch.randn(q_dim, hidden, generator=rng).bfloat16()
                    / math.sqrt(hidden),
                ),
                (
                    f"layers.{idx}.self_attn.k_proj.weight",
                    torch.randn(kv_dim, hidden, generator=rng).bfloat16()
                    / math.sqrt(hidden),
                ),
                (
                    f"layers.{idx}.self_attn.v_proj.weight",
                    torch.randn(kv_dim, hidden, generator=rng).bfloat16()
                    / math.sqrt(hidden),
                ),
                (
                    f"layers.{idx}.self_attn.o_proj.weight",
                    torch.randn(hidden, q_dim, generator=rng).bfloat16()
                    / math.sqrt(q_dim),
                ),
                (
                    f"layers.{idx}.mlp.gate_proj.weight",
                    torch.randn(inter, hidden, generator=rng).bfloat16()
                    / math.sqrt(hidden),
                ),
                (
                    f"layers.{idx}.mlp.up_proj.weight",
                    torch.randn(inter, hidden, generator=rng).bfloat16()
                    / math.sqrt(hidden),
                ),
                (
                    f"layers.{idx}.mlp.down_proj.weight",
                    torch.randn(hidden, inter, generator=rng).bfloat16()
                    / math.sqrt(inter),
                ),
            ]
        )
    return draft_weights


@pytest.mark.parametrize("verify_k", [3, 7])
@torch.inference_mode()
def test_ergo_dspark_draft_at_8_verify_first_k_matches_full_block(
    dist_ctx, monkeypatch, verify_k
):
    """Running Ergo-dspark at its trained block=8 via VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE
    for K=3/7 produces exact prefixes of K=8 for both drafted tokens and confidences."""
    from vllm.model_executor.models import qwen3_dflash
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_torchtpu import envs
    from vllm_torchtpu.models.ergo import model as ergo_model
    from vllm_torchtpu.models.vllm.qwen3_dspark import TPUQwen3DSparkForCausalLM
    from vllm_torchtpu.spec_decode.dspark import DSparkProposer

    class _NonCausalEagerAttention(_EagerAttention):
        """Bidirectional attention within the DSpark query block."""

        def forward(self, q, k, v):
            tokens = q.shape[0]
            q = q.reshape(tokens, self.num_heads, self.head_size).transpose(0, 1)
            k = k.reshape(tokens, self.num_kv_heads, self.head_size).transpose(0, 1)
            v = v.reshape(tokens, self.num_kv_heads, self.head_size).transpose(0, 1)
            groups = self.num_heads // self.num_kv_heads
            k, v = k.repeat_interleave(groups, 0), v.repeat_interleave(groups, 0)
            scores = torch.matmul(q, k.transpose(1, 2)) * self.scale
            weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            return torch.matmul(weights, v).transpose(0, 1).reshape(tokens, -1)

    monkeypatch.setattr(ergo_model, "Attention", _EagerAttention)
    monkeypatch.setattr(qwen3_dflash, "Attention", _NonCausalEagerAttention)

    target_hf = _target_hf_config(full_size=False)
    draft_hf = _draft_hf_config(full_size=False)
    vllm_cfg_8 = _make_vllm_config(target_hf, draft_hf)
    vllm_cfg_8.compilation_config.static_forward_context = {}
    vllm_cfg_8.compilation_config.fast_moe_cold_start = False
    vllm_cfg_8.speculative_config.draft_tensor_parallel_size = 1
    vllm_cfg_8.speculative_config.draft_sample_method = "greedy"

    with (
        set_current_vllm_config(vllm_cfg_8),
        set_default_torch_dtype(torch.bfloat16),
        torch.inference_mode(False),
    ):
        target = ergo_model.ErgoForCausalLM(vllm_config=vllm_cfg_8)
        draft_tpu = TPUQwen3DSparkForCausalLM(vllm_config=vllm_cfg_8)

    target_gen = torch.Generator().manual_seed(123)
    for param in target.parameters():
        if param.dtype.is_floating_point:
            param.data.normal_(std=0.02, generator=target_gen)

    draft_tpu.load_weights(_tiny_draft_weights(draft_hf))
    for child in draft_tpu.modules():
        qm = getattr(child, "quant_method", None)
        if qm is not None:
            qm.process_weights_after_loading(child)
    monkeypatch.setattr(qwen3_dflash.current_platform, "is_cpu", lambda: False)
    draft_tpu.process_weights_after_loading()
    maybe_share_embeddings(draft_tpu, target, tp_layout_matches=True, force_share=False)
    maybe_share_lm_head(
        draft_tpu,
        target,
        draft_replicated=False,
        tp_layout_matches=True,
        force_share=False,
    )

    runner = SimpleNamespace(device=torch.device("cpu"))
    p_8 = DSparkProposer(runner=runner, vllm_config=vllm_cfg_8)
    p_8.draft_model = draft_tpu
    p_8.use_confidence_head = True
    assert p_8.block_size == 8

    monkeypatch.setattr(envs, "VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE", 8)
    vllm_cfg_k = _make_vllm_config(target_hf, draft_hf)
    vllm_cfg_k.speculative_config.num_speculative_tokens = verify_k
    vllm_cfg_k.speculative_config.draft_tensor_parallel_size = 1
    vllm_cfg_k.speculative_config.draft_sample_method = "greedy"
    vllm_cfg_k.compilation_config.static_forward_context = {}
    vllm_cfg_k.compilation_config.fast_moe_cold_start = False
    p_k = DSparkProposer(runner=runner, vllm_config=vllm_cfg_k)
    p_k.draft_model = draft_tpu
    p_k.use_confidence_head = True
    assert p_k.block_size == 8

    q_ids = torch.tensor([42, 4, 4, 4, 4, 4, 4, 4], dtype=torch.int32)
    q_pos = torch.arange(6, 14, dtype=torch.int32)
    forward = DSparkProposer._dflash_forward_and_sample.__wrapped__

    drafts_8, conf_8 = forward(p_8, q_ids, q_pos, p_8.block_size)
    drafts_k, conf_k = forward(p_k, q_ids, q_pos, p_k.block_size)
    assert drafts_k.shape == (1, verify_k)
    assert conf_k.shape == (1, verify_k)
    assert torch.equal(drafts_k, drafts_8[:, :verify_k])
    assert torch.equal(conf_k, conf_8[:, :verify_k])


@torch.inference_mode()
def test_ergo_aux_states_bf16_flag_sp_and_non_sp_dspark_parity(dist_ctx, monkeypatch):
    """VLLM_TPU_ERGO_AUX_STATES_BF16 casts before SP gather, guarantees
    contiguous outputs, matches default DSpark projections, and stays compile-hashed.
    """
    from vllm.model_executor.models import qwen3_dflash
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_torchtpu import envs
    from vllm_torchtpu.compilation import tpu_compiler
    from vllm_torchtpu.layers.adapter import dense_sequence_parallel
    from vllm_torchtpu.models.ergo import model as ergo_model
    from vllm_torchtpu.models.vllm.qwen3_dspark import TPUQwen3DSparkForCausalLM

    assert envs.VLLM_TPU_ERGO_AUX_STATES_BF16 is False
    assert "VLLM_TPU_ERGO_AUX_STATES_BF16" not in tpu_compiler._TPU_COMPILE_ENV_IGNORED

    # 1) _all_gather_aux_states: casts before cat/AG and returns contiguous tensors.
    seen_ag_dtypes: list[torch.dtype] = []

    def fake_ag(shard: torch.Tensor, num_tokens: int) -> torch.Tensor:
        seen_ag_dtypes.append(shard.dtype)
        return torch.cat([shard, shard + 0.5], dim=0)[:num_tokens]

    monkeypatch.setattr(dense_sequence_parallel, "all_gather_tokens", fake_ag)
    s0 = torch.randn(4, 16, dtype=torch.float32)
    s1 = torch.randn(4, 16, dtype=torch.float32)

    out_f32_multi = ergo_model._all_gather_aux_states([s0, s1], 8, out_dtype=None)
    assert [t.dtype for t in out_f32_multi] == [torch.float32, torch.float32]
    assert not out_f32_multi[0].is_contiguous()

    seen_ag_dtypes.clear()
    out_bf16_single = ergo_model._all_gather_aux_states(
        [s0], 8, out_dtype=torch.bfloat16
    )
    out_bf16_multi = ergo_model._all_gather_aux_states(
        [s0, s1], 8, out_dtype=torch.bfloat16
    )
    assert seen_ag_dtypes == [torch.bfloat16, torch.bfloat16]
    assert all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in out_bf16_single)
    assert all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in out_bf16_multi)

    # 2) Non-SP ErgoForCausalLM + TPUQwen3DSparkForCausalLM parity vs float32 path.
    monkeypatch.setattr(ergo_model, "Attention", _EagerAttention)
    monkeypatch.setattr(qwen3_dflash, "Attention", _EagerAttention)
    target_hf = _target_hf_config(full_size=False)
    draft_hf = _draft_hf_config(full_size=False)
    vllm_cfg = _make_vllm_config(target_hf, draft_hf)
    with (
        set_current_vllm_config(vllm_cfg),
        set_default_torch_dtype(torch.bfloat16),
        torch.inference_mode(False),
    ):
        target = ergo_model.ErgoForCausalLM(vllm_config=vllm_cfg)
        draft = TPUQwen3DSparkForCausalLM(vllm_config=vllm_cfg)
    for param in target.parameters():
        if param.dtype.is_floating_point:
            param.data.normal_(std=0.02)
    draft.load_weights(_tiny_draft_weights(draft_hf))
    for mod in (target, draft):
        for child in mod.modules():
            qm = getattr(child, "quant_method", None)
            if qm is not None:
                qm.process_weights_after_loading(child)
    monkeypatch.setattr(qwen3_dflash.current_platform, "is_cpu", lambda: False)
    draft.process_weights_after_loading()
    target_layers = tuple(i + 1 for i in draft_hf.dflash_config["target_layer_ids"])
    target.set_aux_hidden_state_layers(target_layers)

    input_ids = torch.tensor([1, 4, 7, 12], dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long)

    assert target.aux_hidden_state_dtype == torch.float32
    out_off, aux_off = target(input_ids, positions)
    assert all(t.dtype == torch.float32 for t in aux_off)
    comb_off = draft.combine_hidden_states(torch.cat(aux_off, dim=-1))

    monkeypatch.setattr(envs, "VLLM_TPU_ERGO_AUX_STATES_BF16", True)
    assert target.aux_hidden_state_dtype == torch.bfloat16
    out_on, aux_on = target(input_ids, positions)
    torch.testing.assert_close(out_on, out_off, rtol=0, atol=0)
    assert len(aux_on) == len(aux_off)
    assert all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in aux_on)
    comb_on = draft.combine_hidden_states(torch.cat(aux_on, dim=-1))
    torch.testing.assert_close(comb_on, comb_off, rtol=0, atol=0)

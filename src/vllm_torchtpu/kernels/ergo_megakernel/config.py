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
"""Configuration and geometry checks for the Ergo Pallas decode/verify megakernel."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ErgoMegakernelConfig:
    """Static architecture parameters for the Ergo TP=EP megakernel."""

    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    global_attention_every_n_layers: int = 4
    local_attention_window: int = 512
    global_attention_scale: float | None = None
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-12
    num_dense_blocks: int = 1
    first_dense_intermediate_size: int = 32768
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    moe_routed_scaling_factor: float = math.sqrt(8.0)
    quantization: str | None = "mxfp4"
    aux_layers: tuple[int, ...] = ()

    @property
    def num_moe_layers(self) -> int:
        return self.num_hidden_layers - self.num_dense_blocks

    def is_local_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.global_attention_every_n_layers != 0

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx >= self.num_dense_blocks

    def validate(
        self, tp_size: int, page_size: int, ep_size: int | None = None
    ) -> None:
        """Validate divisibility and TPU Mosaic tiling invariants."""
        eff_ep = tp_size if ep_size is None else ep_size
        if tp_size <= 0 or (tp_size & (tp_size - 1)) != 0:
            raise ValueError(f"tp_size must be a positive power of two, got {tp_size}")
        if eff_ep <= 0 or (eff_ep & (eff_ep - 1)) != 0 or eff_ep < tp_size:
            raise ValueError(
                f"ep_size ({eff_ep}) must be a power of two >= tp_size ({tp_size})"
            )
        if self.hidden_size % 128 != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be a multiple of 128"
            )
        if self.head_dim != 128:
            raise ValueError(
                f"M1a megakernel requires head_dim=128, got {self.head_dim}"
            )
        if self.num_attention_heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) not divisible by "
                f"tp_size ({tp_size})"
            )
        if not (
            self.num_key_value_heads <= tp_size
            and tp_size % self.num_key_value_heads == 0
        ):
            raise ValueError(
                f"M1a expects nkv_per_rank == 1 (num_key_value_heads="
                f"{self.num_key_value_heads} must divide tp_size={tp_size})"
            )
        if self.num_dense_blocks < 0 or self.num_dense_blocks > self.num_hidden_layers:
            raise ValueError(f"invalid num_dense_blocks={self.num_dense_blocks}")
        if self.num_dense_blocks > 0 and (
            (self.first_dense_intermediate_size // tp_size) % 128 != 0
            or self.first_dense_intermediate_size % tp_size != 0
        ):
            raise ValueError(
                "first_dense_intermediate_size // tp_size must be a positive "
                "multiple of 128"
            )
        if (self.shared_intermediate_size // tp_size) % 128 != 0 or (
            self.shared_intermediate_size % tp_size != 0
        ):
            raise ValueError(
                "shared_intermediate_size // tp_size must be a positive multiple of 128"
            )
        if self.moe_intermediate_size % 128 != 0:
            raise ValueError(
                f"moe_intermediate_size ({self.moe_intermediate_size}) must be a "
                "multiple of 128"
            )
        if self.num_experts % eff_ep != 0:
            raise ValueError(
                f"num_experts ({self.num_experts}) must be divisible by "
                f"ep_size={eff_ep}"
            )
        if (self.vocab_size // tp_size) % 128 != 0 or self.vocab_size % tp_size != 0:
            raise ValueError(
                f"vocab_size // tp_size ({self.vocab_size} // {tp_size}) must be a "
                "multiple of 128"
            )
        if page_size <= 0 or page_size % 8 != 0:
            raise ValueError(
                f"page_size ({page_size}) must be a positive multiple of 8"
            )
        if self.quantization not in (None, "mxfp4"):
            raise ValueError(f"unsupported quantization {self.quantization!r}")
        for idx in self.aux_layers:
            if idx < 0 or idx > self.num_hidden_layers:
                raise ValueError(
                    f"aux layer index {idx} out of range [0, {self.num_hidden_layers}]"
                )

    @classmethod
    def from_ergo_config(
        cls,
        hf_cfg: Any,
        *,
        quantization: str | None = "mxfp4",
        aux_layers: tuple[int, ...] = (),
    ) -> ErgoMegakernelConfig:
        return cls(
            vocab_size=int(hf_cfg.vocab_size),
            hidden_size=int(hf_cfg.hidden_size),
            num_hidden_layers=int(hf_cfg.num_hidden_layers),
            num_attention_heads=int(hf_cfg.num_attention_heads),
            num_key_value_heads=int(hf_cfg.num_key_value_heads),
            head_dim=int(hf_cfg.head_dim),
            global_attention_every_n_layers=int(hf_cfg.global_attention_every_n_layers),
            local_attention_window=int(hf_cfg.local_attention_window),
            global_attention_scale=(
                None
                if hf_cfg.global_attention_scale is None
                else float(hf_cfg.global_attention_scale)
            ),
            rope_theta=float(hf_cfg.rope_theta),
            rms_norm_eps=float(hf_cfg.rms_norm_eps),
            num_dense_blocks=int(hf_cfg.num_dense_blocks),
            first_dense_intermediate_size=int(hf_cfg.first_dense_intermediate_size),
            num_experts=int(hf_cfg.num_experts),
            num_experts_per_tok=int(hf_cfg.num_experts_per_tok),
            moe_intermediate_size=int(hf_cfg.moe_intermediate_size),
            shared_intermediate_size=int(hf_cfg.shared_intermediate_size),
            moe_routed_scaling_factor=float(hf_cfg.moe_routed_scaling_factor),
            quantization=quantization,
            aux_layers=tuple(int(i) for i in aux_layers),
        )

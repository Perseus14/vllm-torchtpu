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
"""TPU adapter for Qwen3-backbone DSpark draft models (e.g. Amazon-FMR/Ergo-dspark)."""

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_dflash import _reads_raw_weights
from vllm.model_executor.models.qwen3_dspark import (
    Qwen3DSparkForCausalLM,
    Qwen3DSparkModel,
)
from vllm.model_executor.utils import refill_derived

from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.models.vllm import promote_dspark_config


class TPUQwen3DSparkModel(Qwen3DSparkModel):
    """Qwen3 DSpark backbone that adapts nested configs and TPU layouts."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        assert vllm_config.speculative_config is not None
        promote_dspark_config(
            vllm_config.speculative_config.draft_model_config.hf_config
        )
        # @support_torch_compile keys the on-disk compile cache on self.prefix
        # during super().__init__.
        self.prefix = prefix
        super().__init__(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=prefix,
        )

    def _build_context_kv_buffers(
        self,
        layers_attn: list[nn.Module],
        has_bias: bool,
    ) -> None:
        super()._build_context_kv_buffers(layers_attn, has_bias)
        # VllmUnquantizedLinearMethod transposes weights to [in, out] and sets
        # WEIGHT_FLIPPED_ATTR; slice K/V columns and transpose back to [out, in]
        # for F.linear in DFlashProposer._tpu_precompute_and_update_kv_cache.
        if (
            layers_attn
            and _reads_raw_weights([a.qkv_proj for a in layers_attn])
            and any(
                getattr(a.qkv_proj, WEIGHT_FLIPPED_ATTR, False) for a in layers_attn
            )
        ):
            kv_weights = [
                a.qkv_proj.weight[:, a.q_size :].t()
                if getattr(a.qkv_proj, WEIGHT_FLIPPED_ATTR, False)
                else a.qkv_proj.weight[a.q_size :]
                for a in layers_attn
            ]
            refill_derived(
                self, "_fused_kv_weight", torch.cat(kv_weights, dim=0).contiguous()
            )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Target models with FP32 residual streams (e.g. Ergo) share an FP32
        # embed_tokens; round back to the draft backbone dtype before layer 0.
        return super().embed_input_ids(input_ids).to(self.norm.weight.dtype)


class TPUQwen3DSparkForCausalLM(Qwen3DSparkForCausalLM):
    """TPU registration for ``Qwen3DSparkModel``."""

    model_cls = TPUQwen3DSparkModel

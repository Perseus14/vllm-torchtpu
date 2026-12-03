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
from collections.abc import Mapping

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_torchtpu.gqa_head_padding import update_gqa_head_padding_config

_KIMI_MODEL = "vllm_torchtpu.models.vllm.kimi_k3:KimiLinearForCausalLM"
_KIMI_K3_MODEL = "vllm_torchtpu.models.vllm.kimi_k3:KimiK3ForConditionalGeneration"
_DSV4_MODEL = "vllm_torchtpu.models.vllm.deepseek_v4:DeepseekV4ForCausalLM"
_K3_DSPARK_MODEL = "vllm_torchtpu.models.vllm.kimi_k3:K3DSparkForCausalLM"
_DSV4_DSPARK_MODEL = (
    "vllm_torchtpu.models.vllm.deepseek_v4.dspark:DSparkDeepseekV4ForCausalLM"
)
_QWEN3_DSPARK_MODEL = "vllm_torchtpu.models.vllm.qwen3_dspark:TPUQwen3DSparkForCausalLM"
_QWEN35_MTP_MODEL = "vllm_torchtpu.models.vllm.qwen3_5_mtp:Qwen3_5MTP"
_QWEN35_MOE_MTP_MODEL = "vllm_torchtpu.models.vllm.qwen3_5_mtp:Qwen3_5MoeMTP"
_QWEN4_EXP_MODEL = "vllm_torchtpu.models.qwen4_exp.model:Qwen4ExpForCausalLM"

_PROMOTED_DSPARK_KEYS = (
    "markov_rank",
    "enable_confidence_head",
    "confidence_head_with_markov",
    "dspark_draft_topk",
)


def promote_dspark_config(hf_config) -> None:
    """Promote nested ``dflash_config`` / ``eagle_config`` DSpark fields to top level.

    Upstream ``Qwen3DSparkModel`` reads ``markov_rank``,
    ``enable_confidence_head``, and ``confidence_head_with_markov`` directly
    from ``hf_config``, whereas checkpoints such as ``Amazon-FMR/Ergo-dspark``
    nest them inside ``dflash_config``.
    """
    for section_name in ("dflash_config", "eagle_config"):
        section = getattr(hf_config, section_name, None)
        if section is None:
            continue
        for key in _PROMOTED_DSPARK_KEYS:
            if getattr(hf_config, key, None) is not None:
                continue
            value = (
                section.get(key)
                if isinstance(section, Mapping)
                else getattr(section, key, None)
            )
            if value is not None:
                setattr(hf_config, key, value)


class _TPUQwen3DSparkConfig(VerifyAndUpdateConfig):
    """Promote nested DSpark fields during model-config validation."""

    @staticmethod
    def verify_and_update_model_config(model_config) -> None:
        promote_dspark_config(model_config.hf_config)


class _TPUKimiK3Config(VerifyAndUpdateConfig):
    """Keep K3 MXFP4 checkpoints on TPU's packed-weight loader."""


class _TPUQwen2Config(VerifyAndUpdateConfig):
    """Pad Qwen2 GQA query heads per KV group when heads % tp_size != 0."""

    @staticmethod
    def verify_and_update_config(vllm_config) -> None:
        update_gqa_head_padding_config(
            vllm_config.model_config,
            vllm_config.parallel_config,
        )


def register_models() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    from vllm_torchtpu.models.qwen4_exp.config import TPUQwen4ExpConfig

    ModelRegistry.register_model("KimiLinearForCausalLM", _KIMI_MODEL)
    ModelRegistry.register_model("KimiK3ForConditionalGeneration", _KIMI_K3_MODEL)
    ModelRegistry.register_model("DeepseekV4ForCausalLM", _DSV4_MODEL)
    ModelRegistry.register_model("K3DSparkModel", _K3_DSPARK_MODEL)
    ModelRegistry.register_model("DSparkDraftModel", _DSV4_DSPARK_MODEL)
    ModelRegistry.register_model("Qwen3DSparkModel", _QWEN3_DSPARK_MODEL)
    # The Qwen3.5 MTP drafts, so a pipeline-parallel producer can load them.
    ModelRegistry.register_model("Qwen3_5MTP", _QWEN35_MTP_MODEL)
    ModelRegistry.register_model("Qwen3_5MoeMTP", _QWEN35_MOE_MTP_MODEL)
    ModelRegistry.register_model("Qwen4ExpForCausalLM", _QWEN4_EXP_MODEL)
    # The released checkpoint declares the vision-language arch; serve it with
    # the text-only model.
    ModelRegistry.register_model("Qwen4ExpForConditionalGeneration", _QWEN4_EXP_MODEL)
    MODELS_CONFIG_MAP["KimiK3ForConditionalGeneration"] = _TPUKimiK3Config
    MODELS_CONFIG_MAP["Qwen3DSparkModel"] = _TPUQwen3DSparkConfig
    MODELS_CONFIG_MAP["Qwen4ExpForCausalLM"] = TPUQwen4ExpConfig
    MODELS_CONFIG_MAP["Qwen4ExpForConditionalGeneration"] = TPUQwen4ExpConfig
    MODELS_CONFIG_MAP["Qwen2ForCausalLM"] = _TPUQwen2Config

    # The released checkpoints declare MuseSparkForConditionalGeneration; TPU
    # serves their text model.
    for architecture in ("MuseSparkForCausalLM", "MuseSparkForConditionalGeneration"):
        ModelRegistry.register_model(
            architecture,
            "vllm_torchtpu.models.vllm.muse_spark.model:MuseSparkForCausalLM",
        )

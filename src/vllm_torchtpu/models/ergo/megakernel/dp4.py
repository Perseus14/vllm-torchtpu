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
"""Ergo TPU7x Layout-D (`TP8 x DP4 + EP32`) megakernel plugin specification
(stdlib-only at import)."""

from __future__ import annotations

from vllm_torchtpu.megakernel.core.runtime.contract import (
    DOMAIN_KERNEL_MESH,
    FEATURE_AUX_HIDDEN_STATES,
    FEATURE_PREFIX_CACHING,
    FEATURE_SPEC_DECODE,
    PAR_DP,
    PAR_DP_LOCKSTEP,
    PAR_EP_IN_TP,
    PAR_EP_WIDER_THAN_TP,
    PAR_TP,
    TpuMonoSpec,
)

_DECLINE_CODES = (
    "ergo_unsupported_config",
    "ergo_weights_unavailable",
    "multi_kv_group_unsupported",
)

SPEC = TpuMonoSpec(
    name="ergo_dp4",
    version="0.1",
    create=".adapter:create_dp4",
    chips=("TPU7x",),
    tp_sizes=(8,),
    parallelism=frozenset(
        {
            PAR_TP,
            PAR_EP_IN_TP,
            PAR_DP,
            PAR_DP_LOCKSTEP,
            PAR_EP_WIDER_THAN_TP,
        }
    ),
    features=frozenset(
        {
            FEATURE_AUX_HIDDEN_STATES,
            FEATURE_SPEC_DECODE,
            FEATURE_PREFIX_CACHING,
        }
    ),
    requires={"kv_cache_dtype": "fp8", "block_size": "128|512"},
    numerics="approx",
    collective_domain=DOMAIN_KERNEL_MESH,
    decline_codes=_DECLINE_CODES,
)

__all__ = ["SPEC"]

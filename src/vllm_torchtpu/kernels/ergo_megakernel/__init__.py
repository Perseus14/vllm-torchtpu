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
"""TP32+EP32 Pallas decode/verify megakernel for Amazon-FMR/Ergo."""

from .config import ErgoMegakernelConfig
from .kernel import make_ergo_decode_step, swa_page_table_width
from .weights import (
    load_ergo_config_from_dir,
    load_ergo_mxfp4_safetensors_sharded,
    load_host_rank_arrays,
    make_ergo_dp_tp_mesh,
    make_ergo_tp_mesh,
    pack_mxfp4_kmajor,
    prepare_ergo_weights_from_state,
    residual_gate_coeffs,
    shard_weights_on_mesh,
)

__all__ = [
    "ErgoMegakernelConfig",
    "load_ergo_config_from_dir",
    "load_ergo_mxfp4_safetensors_sharded",
    "load_host_rank_arrays",
    "make_ergo_decode_step",
    "make_ergo_dp_tp_mesh",
    "make_ergo_tp_mesh",
    "pack_mxfp4_kmajor",
    "prepare_ergo_weights_from_state",
    "residual_gate_coeffs",
    "shard_weights_on_mesh",
    "swa_page_table_width",
]

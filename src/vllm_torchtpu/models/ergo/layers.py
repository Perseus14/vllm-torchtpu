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
"""Ergo norms, residual gate and activation.

Reference: transformers v5.25.0 ``models/ergo/modeling_ergo.py``
(``ErgoRMSNorm``, ``ErgoExpertNorm``, ``ErgoResidualGate``, ``ACT2FN["relu2"]``).
Modules keep the checkpoint's parameter names.
"""

import torch
from torch import nn


def relu2(x: torch.Tensor) -> torch.Tensor:
    """The non-gated MLP activation of every Ergo MLP: ``relu(x) ** 2``."""
    return torch.square(torch.relu(x))


def _rms_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


class ErgoRMSNorm(nn.Module):
    """RMSNorm computed and scaled in FP32, rounded once to ``out_dtype``."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(
            torch.empty(hidden_size, dtype=torch.float32), requires_grad=False
        )

    def forward(
        self, x: torch.Tensor, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        y = _rms_normalize(x, self.eps) * self.weight.float()
        return y.to(out_dtype or x.dtype)


class ErgoSharedExpertNorm(nn.Module):
    """The shared expert's output RMSNorm; its weight is stored as ``scale``."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(
            torch.empty(hidden_size, dtype=torch.float32), requires_grad=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (_rms_normalize(x, self.eps) * self.scale.float()).to(x.dtype)


class ErgoExpertOutputNorm(nn.Module):
    """RMSNorm of each routed expert's output, with one weight row per expert."""

    def __init__(self, num_experts: int, hidden_size: int, eps: float):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(
            torch.empty(num_experts, hidden_size, dtype=torch.float32),
            requires_grad=False,
        )

    def forward(self, rows: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        """Normalizes ``rows [tokens, top_k, hidden]`` of the global ``expert_ids``.

        An all-zero row (an expert another EP rank owns) stays zero.
        """
        scale = self.scale.float()[expert_ids.long()]
        return (_rms_normalize(rows, self.eps) * scale).to(rows.dtype)


class ErgoResidualGate(nn.Module):
    """``sigmoid(s) * branch + sqrt(1 - sigmoid(s) ** 2) * residual`` in FP32."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.scale = nn.Parameter(
            torch.empty(hidden_size, dtype=torch.float32), requires_grad=False
        )

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        scale = self.scale.float()
        branch_gate = scale.sigmoid()
        # 1 - sigmoid(s) ** 2 == (1 + sigmoid(s)) * sigmoid(-s), which keeps its
        # precision where sigmoid(s) rounds to 1. The reference writes the
        # second factor as exp(-softplus(s)).
        residual_gate = torch.sqrt((1.0 + branch_gate) * torch.sigmoid(-scale))
        return branch_gate * branch + residual_gate * residual

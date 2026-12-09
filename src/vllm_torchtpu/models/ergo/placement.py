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
"""Static per-layer expert-to-slot permutation loader for Ergo EP."""

from __future__ import annotations

import functools
import json
import subprocess
from dataclasses import dataclass
from typing import Any

import vllm_torchtpu.envs as envs

_GCS_READ_TIMEOUT_S = 60


@dataclass(frozen=True)
class ErgoEpPlacement:
    """Validated ``(num_moe_layers, num_experts)`` logical-slot bijection table."""

    expert_to_slot: tuple[tuple[int, ...], ...]
    slot_to_expert: tuple[tuple[int, ...], ...]
    num_moe_layers: int
    num_experts: int
    ep_size: int | None = None

    def rank_expert_order(
        self, moe_layer_idx: int, ep_size: int, ep_rank: int
    ) -> tuple[int, ...]:
        """Return the checkpoint expert ids owned by ``ep_rank`` in slot order."""
        if not (0 <= moe_layer_idx < self.num_moe_layers):
            raise ValueError(
                f"Ergo placement has {self.num_moe_layers} MoE layers; "
                f"got moe_layer_idx={moe_layer_idx}"
            )
        if ep_size <= 0 or self.num_experts % ep_size != 0:
            raise ValueError(
                f"num_experts ({self.num_experts}) must be divisible "
                f"by ep_size ({ep_size})"
            )
        if self.ep_size is not None and ep_size != self.ep_size:
            raise ValueError(
                f"Ergo EP placement expects ep_size={self.ep_size}, got {ep_size}"
            )
        if not (0 <= ep_rank < ep_size):
            raise ValueError(f"ep_rank ({ep_rank}) out of range [0, {ep_size})")
        e_local = self.num_experts // ep_size
        start = ep_rank * e_local
        return self.slot_to_expert[moe_layer_idx][start : start + e_local]


def _read_placement_text(uri: str) -> str:
    if uri.startswith("gs://"):
        try:
            return subprocess.run(
                ["gcloud", "storage", "cat", uri],
                check=True,
                capture_output=True,
                text=True,
                timeout=_GCS_READ_TIMEOUT_S,
            ).stdout
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"VLLM_TPU_ERGO_EP_PLACEMENT_PATH={uri} requires the gcloud CLI; "
                "copy the table to a local path"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"VLLM_TPU_ERGO_EP_PLACEMENT_PATH={uri}: gcloud storage cat timed "
                f"out after {_GCS_READ_TIMEOUT_S}s"
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"VLLM_TPU_ERGO_EP_PLACEMENT_PATH={uri}: gcloud storage cat failed: "
                f"{exc.stderr.strip()}"
            ) from exc
    with open(uri, encoding="utf-8") as f:
        return f.read()


def parse_ergo_ep_placement(raw: Any, source: str = "<memory>") -> ErgoEpPlacement:
    """Validate a raw JSON payload and construct an ``ErgoEpPlacement``."""
    ep_size: int | None = None
    if isinstance(raw, dict):
        if raw.get("ep_rank_order_applied", False):
            raise ValueError(
                f"Ergo placement {source}: ep_rank_order_applied=true is not "
                "supported (expected logical_ep_slot coordinates)"
            )
        table = raw.get("expert_to_slot")
        if table is None:
            raise ValueError(f"Ergo placement {source}: missing 'expert_to_slot' field")
        raw_ep = raw.get("ep_size")
        if raw_ep is not None:
            ep_size = int(raw_ep)
    else:
        table = raw

    if not isinstance(table, (list, tuple)) or not table:
        raise ValueError(
            f"Ergo placement {source}: 'expert_to_slot' must be a non-empty 2-D list"
        )
    num_moe_layers = len(table)
    first_row = table[0]
    if not isinstance(first_row, (list, tuple)) or not first_row:
        raise ValueError(
            f"Ergo placement {source}: layer 0 must be a non-empty integer list"
        )
    num_experts = len(first_row)

    if isinstance(raw, dict):
        if (
            raw.get("num_moe_layers") is not None
            and int(raw["num_moe_layers"]) != num_moe_layers
        ):
            raise ValueError(
                f"Ergo placement {source}: "
                f"num_moe_layers={raw['num_moe_layers']} "
                f"does not match len(expert_to_slot)={num_moe_layers}"
            )
        if (
            raw.get("num_experts") is not None
            and int(raw["num_experts"]) != num_experts
        ):
            raise ValueError(
                f"Ergo placement {source}: num_experts={raw['num_experts']} "
                f"does not match row length {num_experts}"
            )
        if ep_size is not None and (ep_size <= 0 or num_experts % ep_size != 0):
            raise ValueError(
                f"Ergo placement {source}: num_experts={num_experts} not divisible "
                f"by ep_size={ep_size}"
            )
        if (
            raw.get("experts_per_rank") is not None
            and ep_size is not None
            and int(raw["experts_per_rank"]) * ep_size != num_experts
        ):
            raise ValueError(
                f"Ergo placement {source}: experts_per_rank="
                f"{raw['experts_per_rank']} inconsistent with "
                f"{ep_size=} and {num_experts=}"
            )

    expected_ids = list(range(num_experts))
    expert_to_slot_rows: list[tuple[int, ...]] = []
    slot_to_expert_rows: list[tuple[int, ...]] = []
    for layer_idx, row in enumerate(table):
        if not isinstance(row, (list, tuple)) or len(row) != num_experts:
            raise ValueError(
                f"Ergo placement {source}: layer {layer_idx} length does not match "
                f"num_experts={num_experts}"
            )
        ints = tuple(int(v) for v in row)
        if sorted(ints) != expected_ids:
            raise ValueError(
                f"Ergo placement {source}: layer {layer_idx} must permute "
                f"range({num_experts}) exactly once"
            )
        inv = [0] * num_experts
        for global_id, logical_slot in enumerate(ints):
            inv[logical_slot] = global_id
        expert_to_slot_rows.append(ints)
        slot_to_expert_rows.append(tuple(inv))

    return ErgoEpPlacement(
        expert_to_slot=tuple(expert_to_slot_rows),
        slot_to_expert=tuple(slot_to_expert_rows),
        num_moe_layers=num_moe_layers,
        num_experts=num_experts,
        ep_size=ep_size,
    )


@functools.lru_cache(maxsize=8)
def _load_cached(path: str) -> ErgoEpPlacement:
    raw = json.loads(_read_placement_text(path))
    return parse_ergo_ep_placement(raw, source=path)


def clear_ergo_ep_placement_cache() -> None:
    """Clear cached Ergo EP placement tables (for unit tests)."""
    _load_cached.cache_clear()


def load_ergo_ep_placement(path: str | None = None) -> ErgoEpPlacement | None:
    """Load and validate the configured Ergo EP placement JSON, or None."""
    resolved = envs.VLLM_TPU_ERGO_EP_PLACEMENT_PATH if path is None else path
    if not resolved:
        return None
    return _load_cached(resolved)

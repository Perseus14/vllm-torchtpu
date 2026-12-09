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
    """Validated per-layer logical-slot placement table (v1 or v2 replicas)."""

    expert_to_slot: tuple[tuple[int, ...], ...]
    slot_to_expert: tuple[tuple[int, ...], ...]
    num_moe_layers: int
    num_experts: int
    ep_size: int | None = None
    expert_to_slot_copies: tuple[tuple[tuple[int, ...], ...], ...] | None = None
    num_slots_per_layer: tuple[int, ...] | None = None

    def num_slots_for_layer(self, moe_layer_idx: int) -> int:
        """Return total logical EP slots for ``moe_layer_idx``."""
        if not (0 <= moe_layer_idx < self.num_moe_layers):
            raise ValueError(
                f"Ergo placement has {self.num_moe_layers} MoE layers; "
                f"got moe_layer_idx={moe_layer_idx}"
            )
        if self.num_slots_per_layer is not None:
            return self.num_slots_per_layer[moe_layer_idx]
        return len(self.slot_to_expert[moe_layer_idx])

    def slot_table_for_layer(self, moe_layer_idx: int) -> tuple[tuple[int, ...], ...]:
        """Return ``(num_copies, num_experts)`` logical-slot map for a layer."""
        if not (0 <= moe_layer_idx < self.num_moe_layers):
            raise ValueError(
                f"Ergo placement has {self.num_moe_layers} MoE layers; "
                f"got moe_layer_idx={moe_layer_idx}"
            )
        if self.expert_to_slot_copies is not None:
            return self.expert_to_slot_copies[moe_layer_idx]
        return (self.expert_to_slot[moe_layer_idx],)

    def rank_expert_order(
        self, moe_layer_idx: int, ep_size: int, ep_rank: int
    ) -> tuple[int, ...]:
        """Return the checkpoint expert ids owned by ``ep_rank`` in slot order."""
        num_slots = self.num_slots_for_layer(moe_layer_idx)
        if ep_size <= 0 or num_slots % ep_size != 0:
            raise ValueError(
                f"num_slots ({num_slots}) must be divisible by ep_size ({ep_size})"
            )
        if self.ep_size is not None and ep_size != self.ep_size:
            raise ValueError(
                f"Ergo EP placement expects ep_size={self.ep_size}, got {ep_size}"
            )
        if not (0 <= ep_rank < ep_size):
            raise ValueError(f"ep_rank ({ep_rank}) out of range [0, {ep_size})")
        e_local = num_slots // ep_size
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


def _validate_layer_counts(
    raw: dict[str, Any],
    source: str,
    num_moe_layers: int,
    num_experts: int,
    ep_size: int | None,
) -> None:
    if (
        raw.get("num_moe_layers") is not None
        and int(raw["num_moe_layers"]) != num_moe_layers
    ):
        raise ValueError(
            f"Ergo placement {source}: "
            f"num_moe_layers={raw['num_moe_layers']} "
            f"does not match len(expert_to_slot)={num_moe_layers}"
        )
    if raw.get("num_experts") is not None and int(raw["num_experts"]) != num_experts:
        raise ValueError(
            f"Ergo placement {source}: num_experts={raw['num_experts']} "
            f"does not match row length {num_experts}"
        )
    if ep_size is not None and ep_size <= 0:
        raise ValueError(f"Ergo placement {source}: ep_size must be > 0, got {ep_size}")


def _parse_v1_placement(
    raw: Any, table: Any, ep_size: int | None, source: str
) -> ErgoEpPlacement:
    num_moe_layers = len(table)
    first_row = table[0]
    if not isinstance(first_row, (list, tuple)) or not first_row:
        raise ValueError(
            f"Ergo placement {source}: layer 0 must be a non-empty integer list"
        )
    num_experts = len(first_row)
    if isinstance(raw, dict):
        _validate_layer_counts(raw, source, num_moe_layers, num_experts, ep_size)
        if ep_size is not None and num_experts % ep_size != 0:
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
        num_slots_per_layer=(num_experts,) * num_moe_layers,
    )


def _parse_v2_placement(
    raw: dict[str, Any], table: Any, ep_size: int | None, source: str
) -> ErgoEpPlacement:
    if ep_size is None or ep_size <= 0:
        raise ValueError(
            f"Ergo placement {source}: schema_version=2 requires positive ep_size"
        )
    num_moe_layers = len(table)
    first_layer = table[0]
    if (
        not isinstance(first_layer, (list, tuple))
        or not first_layer
        or not isinstance(first_layer[0], (list, tuple))
        or not first_layer[0]
    ):
        raise ValueError(
            f"Ergo placement {source}: schema_version=2 'expert_to_slot' must "
            "have shape (num_moe_layers, num_copies, num_experts)"
        )
    num_copies = len(first_layer)
    num_experts = len(first_layer[0])
    _validate_layer_counts(raw, source, num_moe_layers, num_experts, ep_size)

    raw_s2e = raw.get("slot_to_expert")
    if not isinstance(raw_s2e, (list, tuple)) or len(raw_s2e) != num_moe_layers:
        raise ValueError(
            f"Ergo placement {source}: schema_version=2 requires 'slot_to_expert' "
            f"of length {num_moe_layers}"
        )
    epr_per_layer = raw.get("experts_per_rank_per_layer")
    if epr_per_layer is not None and len(epr_per_layer) != num_moe_layers:
        raise ValueError(
            f"Ergo placement {source}: experts_per_rank_per_layer length "
            f"{len(epr_per_layer)} != {num_moe_layers}"
        )
    slots_per_layer_meta = raw.get("num_slots_per_layer")
    if slots_per_layer_meta is not None and len(slots_per_layer_meta) != num_moe_layers:
        raise ValueError(
            f"Ergo placement {source}: num_slots_per_layer length "
            f"{len(slots_per_layer_meta)} != {num_moe_layers}"
        )

    copy0_rows: list[tuple[int, ...]] = []
    copies_rows: list[tuple[tuple[int, ...], ...]] = []
    s2e_rows: list[tuple[int, ...]] = []
    num_slots_rows: list[int] = []
    for layer_idx in range(num_moe_layers):
        e2s_layer = table[layer_idx]
        if not isinstance(e2s_layer, (list, tuple)) or len(e2s_layer) != num_copies:
            raise ValueError(
                f"Ergo placement {source}: layer {layer_idx} copy count "
                f"does not match {num_copies}"
            )
        parsed_copies: list[tuple[int, ...]] = []
        for c_idx, copy_row in enumerate(e2s_layer):
            if not isinstance(copy_row, (list, tuple)) or len(copy_row) != num_experts:
                raise ValueError(
                    f"Ergo placement {source}: layer {layer_idx} copy {c_idx} "
                    f"length does not match num_experts={num_experts}"
                )
            parsed_copies.append(tuple(int(v) for v in copy_row))

        s2e_row = tuple(int(v) for v in raw_s2e[layer_idx])
        num_slots = len(s2e_row)
        if num_slots < num_experts or num_slots % ep_size != 0:
            raise ValueError(
                f"Ergo placement {source}: layer {layer_idx} num_slots={num_slots} "
                f"must be >= {num_experts} and divisible by ep_size={ep_size}"
            )
        e_local = num_slots // ep_size
        if (
            slots_per_layer_meta is not None
            and int(slots_per_layer_meta[layer_idx]) != num_slots
        ):
            raise ValueError(
                f"Ergo placement {source}: layer {layer_idx} num_slots_per_layer "
                f"mismatch ({slots_per_layer_meta[layer_idx]} != {num_slots})"
            )
        if epr_per_layer is not None and int(epr_per_layer[layer_idx]) != e_local:
            raise ValueError(
                f"Ergo placement {source}: layer {layer_idx} "
                f"experts_per_rank_per_layer mismatch "
                f"({epr_per_layer[layer_idx]} != {e_local})"
            )

        slots_by_expert: list[list[int]] = [[] for _ in range(num_experts)]
        for slot_idx, global_id in enumerate(s2e_row):
            if not (0 <= global_id < num_experts):
                raise ValueError(
                    f"Ergo placement {source}: layer {layer_idx} slot {slot_idx} "
                    f"expert {global_id} out of range [0, {num_experts})"
                )
            slots_by_expert[global_id].append(slot_idx)
        for rank in range(ep_size):
            rank_slice = s2e_row[rank * e_local : (rank + 1) * e_local]
            if len(set(rank_slice)) != e_local:
                raise ValueError(
                    f"Ergo placement {source}: layer {layer_idx} rank {rank} "
                    "contains duplicate expert copies"
                )
        for global_id in range(num_experts):
            owned_slots = slots_by_expert[global_id]
            if not (1 <= len(owned_slots) <= num_copies):
                raise ValueError(
                    f"Ergo placement {source}: layer {layer_idx} expert {global_id} "
                    f"has {len(owned_slots)} slots, expected 1..{num_copies}"
                )
            assigned = [parsed_copies[c][global_id] for c in range(num_copies)]
            for slot_idx in assigned:
                if not (0 <= slot_idx < num_slots) or s2e_row[slot_idx] != global_id:
                    raise ValueError(
                        f"Ergo placement {source}: layer {layer_idx} expert "
                        f"{global_id} slot {slot_idx} inconsistent with slot_to_expert"
                    )
            if set(assigned) != set(owned_slots):
                raise ValueError(
                    f"Ergo placement {source}: layer {layer_idx} expert {global_id} "
                    f"copies {assigned} do not cover all owned slots {owned_slots}"
                )

        copy0_rows.append(parsed_copies[0])
        copies_rows.append(tuple(parsed_copies))
        s2e_rows.append(s2e_row)
        num_slots_rows.append(num_slots)

    return ErgoEpPlacement(
        expert_to_slot=tuple(copy0_rows),
        slot_to_expert=tuple(s2e_rows),
        num_moe_layers=num_moe_layers,
        num_experts=num_experts,
        ep_size=ep_size,
        expert_to_slot_copies=tuple(copies_rows),
        num_slots_per_layer=tuple(num_slots_rows),
    )


def parse_ergo_ep_placement(raw: Any, source: str = "<memory>") -> ErgoEpPlacement:
    """Validate a raw JSON payload and construct an ``ErgoEpPlacement``."""
    ep_size: int | None = None
    schema_version: int | None = None
    if isinstance(raw, dict):
        if raw.get("ep_rank_order_applied", False):
            raise ValueError(
                f"Ergo placement {source}: ep_rank_order_applied=true is not "
                "supported (expected logical_ep_slot coordinates)"
            )
        raw_sv = raw.get("schema_version")
        if raw_sv is not None:
            schema_version = int(raw_sv)
            if schema_version not in (1, 2):
                raise ValueError(
                    f"Ergo placement {source}: unsupported "
                    f"schema_version={schema_version}"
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
            f"Ergo placement {source}: 'expert_to_slot' must be a non-empty list"
        )
    if schema_version == 2 or (isinstance(raw, dict) and "slot_to_expert" in raw):
        assert isinstance(raw, dict)
        return _parse_v2_placement(raw, table, ep_size, source)
    return _parse_v1_placement(raw, table, ep_size, source)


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

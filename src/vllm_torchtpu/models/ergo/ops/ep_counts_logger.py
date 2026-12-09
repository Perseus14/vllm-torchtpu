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
"""Debug-only capture and disk dump of Ergo EP all-to-all routing counts."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.ep_mesh import ep_rank_order
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.ergo.ops.ep_all_to_all import build_expert_to_slot_map

logger = init_logger(__name__)

ERGO_EP_LOG_COUNTS_NUM_TOKENS = 1024
ERGO_EP_LOG_COUNTS_MAX_STEPS = 50
_LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.")
_WARMUP_REQ_PREFIX = "__"


def _has_warmup_request(req_ids: Sequence[str] | None) -> bool:
    return bool(req_ids) and any(
        str(rid).startswith(_WARMUP_REQ_PREFIX) for rid in req_ids
    )


def _parse_layer_id(prefix: str, fallback: int) -> int:
    match = _LAYER_IDX_RE.search(prefix)
    return int(match.group(1)) if match is not None else fallback


class EpCountsCapturer:
    """Collects per-layer ``all_counts`` from compiled forwards and dumps them."""

    def __init__(
        self,
        layer_ids: Sequence[int],
        *,
        ep_size: int,
        num_experts: int,
        ep_rank_order_tuple: tuple[int, ...] | None,
        expert_to_slot: tuple[int, ...],
        dp_rank: int,
        ep_rank: int,
        tp_rank: int,
        out_dir: str | Path | None = None,
        max_steps: int = ERGO_EP_LOG_COUNTS_MAX_STEPS,
        target_tokens: int = ERGO_EP_LOG_COUNTS_NUM_TOKENS,
    ) -> None:
        if not layer_ids:
            raise ValueError("EpCountsCapturer requires at least one layer_id")
        self.layer_ids = tuple(layer_ids)
        self._first_layer_id = self.layer_ids[0]
        self._slot_by_layer = {lid: idx for idx, lid in enumerate(self.layer_ids)}
        self.ep_size = ep_size
        self.num_experts = num_experts
        self.ep_rank_order = ep_rank_order_tuple
        self.expert_to_slot = tuple(expert_to_slot)
        self._inv_slot_map = np.argsort(np.asarray(self.expert_to_slot, dtype=np.int64))
        self.dp_rank = dp_rank
        self.ep_rank = ep_rank
        self.tp_rank = tp_rank
        self._explicit_out_dir = Path(out_dir) if out_dir is not None else None
        self.max_steps = max_steps
        self.target_tokens = target_tokens

        self.counts_buffer: torch.Tensor | None = None
        self._written_layer_ids: tuple[int, ...] = ()
        self._steps_logged = 0

    def _resolve_out_dir(self) -> Path:
        if self._explicit_out_dir is not None:
            return self._explicit_out_dir
        configured = envs.VLLM_TPU_ERGO_EP_LOG_COUNTS_DIR
        return Path(configured) if configured else Path("results")

    def is_enabled(self) -> bool:
        """Whether debug EP routing-counts capture is enabled."""
        return bool(envs.VLLM_TPU_ERGO_EP_LOG_COUNTS)

    def capture(self, layer_id: int, all_counts: torch.Tensor) -> None:
        """Record one MoE layer's ``(ep_size, num_experts)`` ``all_counts`` tensor."""
        if layer_id == self._first_layer_id:
            self.counts_buffer = torch.zeros(
                (len(self.layer_ids), self.ep_size, self.num_experts),
                dtype=torch.int32,
                device=all_counts.device,
            )
            self._written_layer_ids = ()
        assert self.counts_buffer is not None
        self.counts_buffer[self._slot_by_layer[layer_id]] = all_counts.to(torch.int32)
        self._written_layer_ids = (*self._written_layer_ids, layer_id)

    def reset_forward(self) -> None:
        """Clear any buffered counts (e.g. after warmup/dummy forwards)."""
        self.counts_buffer = None
        self._written_layer_ids = ()

    def take_forward_counts(self) -> torch.Tensor | None:
        """Return and clear the buffered ``(layers, ep_size, num_experts)`` tensor."""
        written, buf = self._written_layer_ids, self.counts_buffer
        self._written_layer_ids = ()
        self.counts_buffer = None
        if buf is None or not written:
            return None
        if len(written) != len(self.layer_ids) or tuple(written) != self.layer_ids:
            raise RuntimeError(
                f"EP counts capture recorded layers {written}, "
                f"expected {self.layer_ids}"
            )
        return buf

    def maybe_dump_step(
        self,
        num_tokens: int,
        *,
        num_valid_tokens: int | None = None,
        num_reqs: int | None = None,
        req_ids: Sequence[str] | None = None,
    ) -> Path | None:
        """Fetch the forward's counts and dump one step record when enabled."""
        buf = self.take_forward_counts()
        if (
            not envs.VLLM_TPU_ERGO_EP_LOG_COUNTS
            or num_tokens != self.target_tokens
            or buf is None
            or self._steps_logged >= self.max_steps
            or self.tp_rank != 0
            or _has_warmup_request(req_ids)
        ):
            return None

        arr = buf.detach().to("cpu").numpy().astype(np.int32, copy=False)
        del buf

        num_layers = arr.shape[0]
        e_local = self.num_experts // self.ep_size
        all_counts_by_expert = arr[:, :, self._inv_slot_map]
        core_matrix = arr.reshape(num_layers, self.ep_size, self.ep_size, e_local).sum(
            axis=3, dtype=np.int32
        )
        send_rows_per_core = core_matrix.sum(axis=2, dtype=np.int32)
        recv_rows_per_core = core_matrix.sum(axis=1, dtype=np.int32)
        expert_counts = all_counts_by_expert.sum(axis=1, dtype=np.int32)

        step = self._steps_logged
        out_dir = self._resolve_out_dir()
        stem = f"ep_counts_dp{self.dp_rank}_ep{self.ep_rank:02d}"
        steps_dir = out_dir / f"{stem}_steps"
        steps_dir.mkdir(parents=True, exist_ok=True)

        npz_rel = f"{stem}_steps/step_{step:03d}.npz"
        np.savez_compressed(
            out_dir / npz_rel,
            all_counts=arr,
            all_counts_by_expert=all_counts_by_expert,
            core_matrix=core_matrix,
            send_rows_per_core=send_rows_per_core,
            recv_rows_per_core=recv_rows_per_core,
            expert_counts=expert_counts,
            layer_ids=np.asarray(self.layer_ids, dtype=np.int32),
            ep_rank_order=np.asarray(
                self.ep_rank_order
                if self.ep_rank_order is not None
                else tuple(range(self.ep_size)),
                dtype=np.int32,
            ),
            expert_to_slot=np.asarray(self.expert_to_slot, dtype=np.int32),
        )

        jsonl_path = out_dir / f"{stem}.jsonl"
        record: dict[str, Any] = {
            "step": step,
            "dp_rank": self.dp_rank,
            "ep_rank": self.ep_rank,
            "tp_rank": self.tp_rank,
            "ep_size": self.ep_size,
            "num_experts": self.num_experts,
            "num_tokens": num_tokens,
            "num_valid_tokens": num_valid_tokens,
            "num_reqs": num_reqs,
            "req_ids": list(req_ids) if req_ids is not None else None,
            "layer_ids": list(self.layer_ids),
            "ep_rank_order": (
                list(self.ep_rank_order)
                if self.ep_rank_order is not None
                else list(range(self.ep_size))
            ),
            "expert_to_slot": list(self.expert_to_slot),
            "send_rows_per_core": send_rows_per_core.tolist(),
            "recv_rows_per_core": recv_rows_per_core.tolist(),
            "expert_counts": expert_counts.tolist(),
            "npz_file": npz_rel,
        }
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record))
            f.write("\n")
            f.flush()

        self._steps_logged += 1
        if step == 0 or self._steps_logged == self.max_steps:
            logger.info(
                "Logged Ergo EP counts step %d/%d (dp=%d, ep=%d) -> %s",
                self._steps_logged,
                self.max_steps,
                self.dp_rank,
                self.ep_rank,
                jsonl_path,
            )
        return jsonl_path


def install_ep_counts_capturer(
    model: torch.nn.Module,
    *,
    out_dir: str | Path | None = None,
    max_steps: int = ERGO_EP_LOG_COUNTS_MAX_STEPS,
    target_tokens: int = ERGO_EP_LOG_COUNTS_NUM_TOKENS,
    use_cpu_identity_slots: bool = False,
) -> EpCountsCapturer | None:
    """Bind an ``EpCountsCapturer`` onto all ``ErgoMoE`` modules using EP A2A."""
    if not envs.VLLM_TPU_ERGO_EP_LOG_COUNTS:
        return None
    from vllm_torchtpu.models.ergo.moe import ErgoMoE

    moe_modules = [
        module
        for module in model.modules()
        if isinstance(module, ErgoMoE) and module.use_ep_all_to_all
    ]
    if not moe_modules:
        return None

    first = moe_modules[0]
    ep_size = first.ep_size
    num_experts = first.experts.num_experts
    if use_cpu_identity_slots or first.experts.up_proj.device.type != "tpu":
        order = None
    else:
        order = ep_rank_order()
    slot_map = build_expert_to_slot_map(ep_size, num_experts, order)
    dp_rank = first.dp_group.rank_in_group if first.dp_group is not None else 0
    tp_rank = first.tp_rank
    ep_rank = first.ep_rank

    layer_ids: list[int] = []
    seen: set[int] = set()
    for idx, mod in enumerate(moe_modules):
        lid = _parse_layer_id(mod.prefix, idx)
        if lid in seen:
            lid = idx
        seen.add(lid)
        layer_ids.append(lid)

    capturer = EpCountsCapturer(
        layer_ids,
        ep_size=ep_size,
        num_experts=num_experts,
        ep_rank_order_tuple=order,
        expert_to_slot=slot_map,
        dp_rank=dp_rank,
        ep_rank=ep_rank,
        tp_rank=tp_rank,
        out_dir=out_dir,
        max_steps=max_steps,
        target_tokens=target_tokens,
    )
    for mod, lid in zip(moe_modules, layer_ids, strict=True):
        mod.set_ep_counts_capturer(capturer, lid)
    logger.info(
        "Installed Ergo EP counts capturer | layers=%d | ep=%d | experts=%d | dp=%d",
        len(layer_ids),
        ep_size,
        num_experts,
        dp_rank,
    )
    return capturer

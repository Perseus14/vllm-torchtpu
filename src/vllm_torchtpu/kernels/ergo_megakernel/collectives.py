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
"""Per-slot TPU ICI all-reduce primitives for the Ergo decode megakernel."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.megakernel.core.ops import BF16, F32, round_bf16, round_up

_HIER_GROUP8_MAX_BYTES = 256 * 1024


@dataclass(frozen=True)
class SlotCommSpec:
    """Shape and collective algorithm configuration for one all-reduce slot."""

    slot: int
    tp: int
    mode: str  # "flat", "rsag", "hier_group8", "hier6"
    orig_rows: int
    orig_cols: int
    rows: int
    cols: int
    group_size: int
    n_hosts: int
    cw: int
    qw: int
    zw: int
    hc2: int
    n_rounds: int
    n_peers: int
    fold_factor: int = 1
    pad_orig_rows: bool = False
    rs_rows: int = 0

    def scratch_specs(self, prefix: str) -> list[tuple[str, Any]]:
        """Return VMEM and DMA semaphore specs for this slot."""
        if self.tp <= 1:
            return []
        rs_r = self.rs_rows if self.rs_rows > 0 else self.rows
        if self.mode == "hier_group8":
            specs: list[tuple[str, Any]] = [
                (
                    f"{prefix}send",
                    pltpu.VMEM((self.group_size, rs_r, self.cw), BF16),
                ),
                (
                    f"{prefix}recv",
                    pltpu.VMEM((self.group_size, rs_r, self.cw), BF16),
                ),
                (f"{prefix}ag_send", pltpu.VMEM((self.rows, self.cw), BF16)),
                (
                    f"{prefix}ag_recv",
                    pltpu.VMEM((self.group_size, self.rows, self.cw), BF16),
                ),
            ]
            if self.n_hosts > 1:
                specs.extend(
                    [
                        (
                            f"{prefix}ih_recv",
                            pltpu.VMEM((self.n_hosts, self.rows, self.cw), BF16),
                        ),
                        (f"{prefix}s2_send", pltpu.VMEM((self.rows, self.cw), BF16)),
                    ]
                )
        elif self.mode == "hier6":
            specs = [
                (f"{prefix}send", pltpu.VMEM((2, rs_r, self.hc2), BF16)),
                (f"{prefix}recv", pltpu.VMEM((2, rs_r, self.hc2), BF16)),
                (f"{prefix}ag_send", pltpu.VMEM((rs_r, self.hc2), BF16)),
                (f"{prefix}ag_recv", pltpu.VMEM((4, rs_r, self.qw), BF16)),
                (f"{prefix}s2_send", pltpu.VMEM((self.rows, self.hc2), BF16)),
                (f"{prefix}s2_recv", pltpu.VMEM((2, self.rows, self.hc2), BF16)),
            ]
            if self.n_hosts == 2:
                specs.extend(
                    [
                        (f"{prefix}z_send", pltpu.VMEM((self.rows, self.qw), BF16)),
                        (
                            f"{prefix}z_recv",
                            pltpu.VMEM((2, self.rows, self.qw), BF16),
                        ),
                    ]
                )
            elif self.n_hosts > 2:
                specs.extend(
                    [
                        (f"{prefix}z_send", pltpu.VMEM((self.rows, self.qw), BF16)),
                        (
                            f"{prefix}z_recv",
                            pltpu.VMEM((self.n_hosts, self.rows, self.zw), BF16),
                        ),
                        (f"{prefix}z_out", pltpu.VMEM((self.rows, self.qw), BF16)),
                    ]
                )
        elif self.mode == "rsag":
            specs = [
                (f"{prefix}send", pltpu.VMEM((self.tp, rs_r, self.cw), BF16)),
                (f"{prefix}recv", pltpu.VMEM((self.tp, rs_r, self.cw), BF16)),
                (f"{prefix}ag_send", pltpu.VMEM((self.rows, self.cw), BF16)),
                (f"{prefix}ag_recv", pltpu.VMEM((self.tp, self.rows, self.cw), BF16)),
            ]
        else:
            specs = [
                (f"{prefix}send", pltpu.VMEM((rs_r, self.cols), BF16)),
                (f"{prefix}recv", pltpu.VMEM((self.tp, rs_r, self.cols), BF16)),
            ]
        specs.extend(
            [
                (
                    f"{prefix}ssem",
                    pltpu.SemaphoreType.DMA((self.n_rounds, self.n_peers)),
                ),
                (
                    f"{prefix}rsem",
                    pltpu.SemaphoreType.DMA((self.n_rounds, self.n_peers)),
                ),
            ]
        )
        return specs


def resolve_comm_mode(
    tp: int, h: int, hier: int | None, rsag: bool, comm_mode: str = "auto"
) -> str:
    """Resolve top-level mode (`auto`, `hier_group8`, `hier6`, `rsag`, `flat`)."""
    if tp <= 1:
        return "flat"
    if comm_mode != "auto":
        if comm_mode not in ("hier_group8", "hier6", "rsag", "flat"):
            raise ValueError(f"unsupported Ergo comm_mode: {comm_mode!r}")
        return comm_mode
    if hier is None:
        if rsag:
            return "rsag" if h % (tp * 128) == 0 else "flat"
        return "auto"
    if hier == 6:
        return "hier6"
    if hier == 0:
        return "rsag" if rsag else "flat"
    raise ValueError(f"unsupported Ergo collective mode: hier={hier}, rsag={rsag}")


def _choose_fold_shape(rows: int, h: int, align: int) -> tuple[int, int, int, bool]:
    """Return `(eff_rows, eff_cols, fold_factor, pad_orig_rows)`."""
    if rows % 8 == 0:
        return rows, h, 1, False
    n_fold_max = h // align
    for k in range(2, n_fold_max + 1):
        if n_fold_max % k == 0 and (rows * k) % 8 == 0:
            return rows * k, h // k, k, False
    eff_rows = round_up(rows, 8)
    return eff_rows, h, 1, eff_rows != rows


def make_slot_spec(
    *,
    slot: int,
    tp: int,
    rows: int,
    h: int,
    mode: str,
    rs_rows: int = 0,
    allow_fold: bool = True,
) -> SlotCommSpec:
    """Build `SlotCommSpec` with per-slot mode selection and live-row packing."""
    if rs_rows < 0:
        raise ValueError(f"rs_rows={rs_rows} must be non-negative")
    if rs_rows > 0 and rs_rows % 8 != 0:
        raise ValueError(f"rs_rows={rs_rows} must be a multiple of 8")
    if tp <= 1:
        eff_rows = round_up(rows, 8)
        eff_rs = max(rs_rows, eff_rows) if rs_rows > 0 else 0
        return SlotCommSpec(
            slot=slot,
            tp=tp,
            mode="flat",
            orig_rows=rows,
            orig_cols=h,
            rows=eff_rows,
            cols=h,
            group_size=1,
            n_hosts=1,
            cw=h,
            qw=h,
            zw=h,
            hc2=h // 2,
            n_rounds=1,
            n_peers=1,
            fold_factor=1,
            pad_orig_rows=eff_rows != rows,
            rs_rows=eff_rs,
        )

    payload_bytes = rows * h * 2
    hier6_align = (8 if tp <= 16 else tp) * 128
    group_size = 8 if tp >= 8 else tp
    g8_align = group_size * 128

    if mode == "auto":
        if rs_rows > 0 and tp == 8 and h % hier6_align == 0:
            eff_mode = "hier6"
        elif tp in (8, 16, 32):
            if payload_bytes <= _HIER_GROUP8_MAX_BYTES and h % g8_align == 0:
                eff_mode = "hier_group8"
            elif payload_bytes > 2 * 1024 * 1024 and h % (tp * 128) == 0:
                eff_mode = "rsag"
            elif h % hier6_align == 0:
                eff_mode = "hier6"
            elif h % g8_align == 0:
                eff_mode = "hier_group8"
            else:
                eff_mode = "flat"
        elif h % (tp * 128) == 0:
            eff_mode = "rsag"
        else:
            eff_mode = "flat"
    else:
        eff_mode = mode

    def _shape_for_mode(align: int) -> tuple[int, int, int, bool]:
        if rs_rows > 0 or not allow_fold:
            er_val = round_up(rows, 8)
            return er_val, h, 1, er_val != rows
        return _choose_fold_shape(rows, h, align)

    if eff_mode == "hier_group8":
        if h % g8_align != 0:
            raise ValueError(
                f"hier_group8 requires h={h} divisible by {g8_align} (tp={tp})"
            )
        eff_rows, eff_cols, fold_factor, pad_orig = _shape_for_mode(g8_align)
        n_hosts = tp // group_size
        if rs_rows > 0 and n_hosts > 1:
            raise ValueError(f"split rs_rows requires single-host tp<=8, got tp={tp}")
        eff_rs = max(rs_rows, eff_rows) if rs_rows > 0 else 0
        n_rounds = 3 if n_hosts > 1 else 2
        n_peers = max(group_size - 1, n_hosts - 1)
        cw = eff_cols // group_size
        return SlotCommSpec(
            slot=slot,
            tp=tp,
            mode="hier_group8",
            orig_rows=rows,
            orig_cols=h,
            rows=eff_rows,
            cols=eff_cols,
            group_size=group_size,
            n_hosts=n_hosts,
            cw=cw,
            qw=cw,
            zw=eff_cols // tp,
            hc2=eff_cols // 2,
            n_rounds=n_rounds,
            n_peers=n_peers,
            fold_factor=fold_factor,
            pad_orig_rows=pad_orig,
            rs_rows=eff_rs,
        )

    if eff_mode == "hier6":
        if tp not in (8, 16, 32) or h % hier6_align != 0:
            raise ValueError(
                f"hier6 requires tp in (8, 16, 32) and h={h} divisible by {hier6_align}"
            )
        eff_rows, eff_cols, fold_factor, pad_orig = _shape_for_mode(hier6_align)
        n_hosts = tp // 8
        if rs_rows > 0 and n_hosts > 1:
            raise ValueError(f"split rs_rows requires single-host tp<=8, got tp={tp}")
        eff_rs = max(rs_rows, eff_rows) if rs_rows > 0 else 0
        n_rounds = 4 if n_hosts == 1 else (5 if n_hosts == 2 else 6)
        hc2 = eff_cols // 2
        qw = eff_cols // 8
        zw = qw if n_hosts <= 2 else (eff_cols // tp)
        return SlotCommSpec(
            slot=slot,
            tp=tp,
            mode="hier6",
            orig_rows=rows,
            orig_cols=h,
            rows=eff_rows,
            cols=eff_cols,
            group_size=8,
            n_hosts=n_hosts,
            cw=zw,
            qw=qw,
            zw=zw,
            hc2=hc2,
            n_rounds=n_rounds,
            n_peers=3 if n_hosts <= 4 else max(3, n_hosts - 1),
            fold_factor=fold_factor,
            pad_orig_rows=pad_orig,
            rs_rows=eff_rs,
        )

    if eff_mode == "rsag":
        rs_align = tp * 128
        if h % rs_align != 0:
            raise ValueError(f"rsag requires h={h} divisible by {rs_align}")
        eff_rows, eff_cols, fold_factor, pad_orig = _shape_for_mode(rs_align)
        eff_rs = max(rs_rows, eff_rows) if rs_rows > 0 else 0
        return SlotCommSpec(
            slot=slot,
            tp=tp,
            mode="rsag",
            orig_rows=rows,
            orig_cols=h,
            rows=eff_rows,
            cols=eff_cols,
            group_size=tp,
            n_hosts=1,
            cw=eff_cols // tp,
            qw=eff_cols // tp,
            zw=eff_cols // tp,
            hc2=eff_cols // 2,
            n_rounds=2,
            n_peers=max(tp - 1, 1),
            fold_factor=fold_factor,
            pad_orig_rows=pad_orig,
            rs_rows=eff_rs,
        )

    eff_rows = round_up(rows, 8)
    eff_rs = max(rs_rows, eff_rows) if rs_rows > 0 else 0
    return SlotCommSpec(
        slot=slot,
        tp=tp,
        mode="flat",
        orig_rows=rows,
        orig_cols=h,
        rows=eff_rows,
        cols=h,
        group_size=tp,
        n_hosts=1,
        cw=h,
        qw=h,
        zw=h,
        hc2=h // 2,
        n_rounds=1,
        n_peers=max(tp - 1, 1),
        fold_factor=1,
        pad_orig_rows=eff_rows != rows,
        rs_rows=eff_rs,
    )


class ErgoAllReduce:
    """Per-slot collective engine with payload-based mode selection.

    Contract: callers must strictly alternate between slot ``0`` and slot ``1``
    so each intervening all-reduce on the other slot barriers all peers before
    ``slot`` receive buffers are overwritten, and every rank must invoke all
    used slots unconditionally before ``drain_sends()`` exits.
    """

    @staticmethod
    def is_flat_mode(
        *,
        tp: int,
        h: int,
        hier: int | None = None,
        rsag: bool = False,
        comm_mode: str = "auto",
    ) -> bool:
        """Return True if slot 0 resolves to `flat` (no `all_gather` barrier)."""
        if tp <= 1:
            return True
        resolved = resolve_comm_mode(tp, h, hier, rsag, comm_mode)
        if resolved == "flat":
            return True
        if resolved == "auto":
            if tp in (8, 16, 32):
                group_align = min(8, tp) * 128
                hier6_align = (8 if tp <= 16 else tp) * 128
                return h % group_align != 0 and h % hier6_align != 0
            return h % (tp * 128) != 0
        return False

    @staticmethod
    def default_chunk_rows(
        *,
        tp: int,
        h: int,
        r_tok: int,
        comm_mode: str = "auto",
        hier: int | None = None,
        rsag: bool = False,
        skip_comm: bool = False,
    ) -> int | None:
        """Return automatic collective chunk row cap for large decode buckets."""
        resolved = resolve_comm_mode(tp, h, hier, rsag, comm_mode)
        if (
            r_tok > 64
            and not skip_comm
            and tp > 1
            and resolved in ("auto", "rsag")
            and h % (tp * 128) == 0
        ):
            return 128
        return None

    def __init__(
        self,
        *,
        tp: int,
        hier: int | None = None,
        rsag: bool = False,
        comm_mode: str = "auto",
        skip_comm: bool = False,
        slot0_rows: int,
        slot1_rows: int,
        h: int,
        chunk_rows: int | None = None,
        slot0_rs_rows: int | None = None,
        slot1_allow_fold: bool = True,
    ):
        self.tp = tp
        self.skip_comm = bool(skip_comm)
        self.mode = resolve_comm_mode(tp, h, hier, rsag, comm_mode)
        self.h = h
        self.chunk_rows = chunk_rows
        if chunk_rows is not None and chunk_rows <= 0:
            raise ValueError(f"chunk_rows={chunk_rows} must be positive")
        if slot0_rs_rows is not None and slot0_rs_rows > 0:
            if tp > 8:
                raise ValueError(
                    f"slot0_rs_rows={slot0_rs_rows} requires tp <= 8, got tp={tp}"
                )
            if chunk_rows is not None:
                raise ValueError("slot0_rs_rows cannot be combined with chunk_rows")
        s0_rows = min(slot0_rows, chunk_rows) if chunk_rows is not None else slot0_rows
        s1_rows = min(slot1_rows, chunk_rows) if chunk_rows is not None else slot1_rows
        # Keep both slots in rsag when payloads exceed hier6's VMEM budget.
        s0_mode = (
            "rsag"
            if (
                self.mode == "auto"
                and tp >= 8
                and h % (tp * 128) == 0
                and slot0_rows * h * 2 > 2 * 1024 * 1024
                and not (slot0_rs_rows is not None and slot0_rs_rows > 0)
            )
            else self.mode
        )
        s1_mode = (
            s0_mode
            if s0_mode == "rsag" and slot1_rows * h * 2 >= 2 * 1024 * 1024
            else self.mode
        )
        s0 = make_slot_spec(
            slot=0,
            tp=tp,
            rows=s0_rows,
            h=h,
            mode=s0_mode,
            rs_rows=slot0_rs_rows or 0,
        )
        s1 = make_slot_spec(
            slot=1,
            tp=tp,
            rows=s1_rows,
            h=h,
            mode=s1_mode,
            allow_fold=slot1_allow_fold,
        )
        for sp_chk, max_r in ((s0, slot0_rows), (s1, slot1_rows)):
            if sp_chk.orig_rows < max_r and sp_chk.tp > 1 and not self.skip_comm:
                if max_r % sp_chk.orig_rows != 0:
                    raise ValueError(
                        f"slot rows {max_r} not divisible by "
                        f"chunk_rows={sp_chk.orig_rows}"
                    )
                if sp_chk.mode != "rsag":
                    raise ValueError(
                        "chunked allreduce requires 'rsag' mode "
                        "(strict all-to-all barrier across chunks), "
                        f"got {sp_chk.mode!r}"
                    )
        self.slot_specs: dict[int, SlotCommSpec] = {0: s0, 1: s1}
        self._scr_specs = [
            *s0.scratch_specs("ar0_"),
            *s1.scratch_specs("ar1_"),
        ]

    def scratch_specs(self) -> list[tuple[str, Any]]:
        """Return scratch entries for `pallas_call(..., scratch_shapes=...)`."""
        return list(self._scr_specs)

    def bind(
        self, scr: dict[str, Any], me: Any, *, dp_idx: Any = None
    ) -> _BoundErgoAllReduce:
        """Bind scratch refs inside `kernel_body`."""
        return _BoundErgoAllReduce(parent=self, scr=scr, me=me, dp_idx=dp_idx)


class _BoundErgoAllReduce:
    """In-kernel bound collective runner."""

    def __init__(
        self,
        *,
        parent: ErgoAllReduce,
        scr: dict[str, Any],
        me: Any,
        dp_idx: Any = None,
    ):
        self.parent = parent
        self.scr = scr
        self.me = me
        self.dp_idx = dp_idx
        self._used_slots: set[int] = set()

    def _dev_id(self, peer_tp: Any) -> tuple[Any, ...]:
        if self.dp_idx is None:
            return (peer_tp,)
        return (self.dp_idx, peer_tp)

    def _slot_descs(
        self, sp: SlotCommSpec, rnd_i: int, *, rs_full: bool = False
    ) -> list[Any]:
        p = f"ar{sp.slot}_"
        scr, me = self.scr, self.me
        ssem, rsem = scr[f"{p}ssem"], scr[f"{p}rsem"]
        slice_rs = sp.rs_rows > sp.rows and not rs_full

        if sp.mode == "hier_group8":
            group_size, n_hosts = sp.group_size, sp.n_hosts
            local_rank = lax.rem(me, group_size)
            host_idx = me // group_size
            if rnd_i == 0:
                return [
                    pltpu.make_async_remote_copy(
                        src_ref=(
                            scr[f"{p}send"].at[local_rank ^ off, pl.ds(0, sp.rows)]
                            if slice_rs
                            else scr[f"{p}send"].at[local_rank ^ off]
                        ),
                        dst_ref=(
                            scr[f"{p}recv"].at[local_rank, pl.ds(0, sp.rows)]
                            if slice_rs
                            else scr[f"{p}recv"].at[local_rank]
                        ),
                        send_sem=ssem.at[0, off - 1],
                        recv_sem=rsem.at[0, off - 1],
                        device_id=self._dev_id(me ^ off),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                    for off in range(1, group_size)
                ]
            if n_hosts > 1 and rnd_i == 1:
                return [
                    pltpu.make_async_remote_copy(
                        src_ref=scr[f"{p}ag_send"],
                        dst_ref=scr[f"{p}ih_recv"].at[host_idx],
                        send_sem=ssem.at[1, hx - 1],
                        recv_sem=rsem.at[1, hx - 1],
                        device_id=self._dev_id(me ^ (hx * group_size)),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                    for hx in range(1, n_hosts)
                ]
            src_ref = scr[f"{p}s2_send"] if n_hosts > 1 else scr[f"{p}ag_send"]
            return [
                pltpu.make_async_remote_copy(
                    src_ref=src_ref,
                    dst_ref=scr[f"{p}ag_recv"].at[local_rank],
                    send_sem=ssem.at[rnd_i, off - 1],
                    recv_sem=rsem.at[rnd_i, off - 1],
                    device_id=self._dev_id(me ^ off),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for off in range(1, group_size)
            ]

        if sp.mode == "hier6":
            nh, qw, zw = sp.n_hosts, sp.qw, sp.zw
            z_rsag = nh > 2
            c_idx = lax.rem(me, 2)
            chip = lax.rem(me // 2, 4)
            hi = me // 8
            xy_ag_rnd = 2 if nh == 1 else (3 if nh == 2 else 4)
            if rnd_i == 0:
                return [
                    pltpu.make_async_remote_copy(
                        src_ref=(
                            scr[f"{p}send"].at[1 - c_idx, pl.ds(0, sp.rows)]
                            if slice_rs
                            else scr[f"{p}send"].at[1 - c_idx]
                        ),
                        dst_ref=(
                            scr[f"{p}recv"].at[c_idx, pl.ds(0, sp.rows)]
                            if slice_rs
                            else scr[f"{p}recv"].at[c_idx]
                        ),
                        send_sem=ssem.at[0, 0],
                        recv_sem=rsem.at[0, 0],
                        device_id=self._dev_id(me ^ 1),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                ]
            if rnd_i == 1:
                out = []
                for i, off in enumerate((2, 4, 6)):
                    peer = me ^ off
                    p_chip = lax.rem(peer // 2, 4)
                    lo = pl.multiple_of(p_chip * qw, qw)
                    out.append(
                        pltpu.make_async_remote_copy(
                            src_ref=(
                                scr[f"{p}ag_send"].at[pl.ds(0, sp.rows), pl.ds(lo, qw)]
                                if slice_rs
                                else scr[f"{p}ag_send"].at[:, pl.ds(lo, qw)]
                            ),
                            dst_ref=(
                                scr[f"{p}ag_recv"].at[chip, pl.ds(0, sp.rows)]
                                if slice_rs
                                else scr[f"{p}ag_recv"].at[chip]
                            ),
                            send_sem=ssem.at[1, i],
                            recv_sem=rsem.at[1, i],
                            device_id=self._dev_id(peer),
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                    )
                return out
            if nh > 1 and rnd_i == 2:
                if not z_rsag:
                    return [
                        pltpu.make_async_remote_copy(
                            src_ref=scr[f"{p}z_send"],
                            dst_ref=scr[f"{p}z_recv"].at[hi],
                            send_sem=ssem.at[2, 0],
                            recv_sem=rsem.at[2, 0],
                            device_id=self._dev_id(me ^ 8),
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                    ]
                out = []
                for hx in range(1, nh):
                    p_hi = hi ^ hx
                    lo = pl.multiple_of(p_hi * zw, zw)
                    out.append(
                        pltpu.make_async_remote_copy(
                            src_ref=scr[f"{p}z_send"].at[:, pl.ds(lo, zw)],
                            dst_ref=scr[f"{p}z_recv"].at[hi],
                            send_sem=ssem.at[2, hx - 1],
                            recv_sem=rsem.at[2, hx - 1],
                            device_id=self._dev_id(me ^ (hx * 8)),
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                    )
                return out
            if z_rsag and rnd_i == 3:
                lo = pl.multiple_of(hi * zw, zw)
                return [
                    pltpu.make_async_remote_copy(
                        src_ref=scr[f"{p}z_out"].at[:, pl.ds(lo, zw)],
                        dst_ref=scr[f"{p}z_out"].at[:, pl.ds(lo, zw)],
                        send_sem=ssem.at[3, hx - 1],
                        recv_sem=rsem.at[3, hx - 1],
                        device_id=self._dev_id(me ^ (hx * 8)),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                    for hx in range(1, nh)
                ]
            if rnd_i == xy_ag_rnd:
                lo = pl.multiple_of(chip * qw, qw)
                return [
                    pltpu.make_async_remote_copy(
                        src_ref=scr[f"{p}s2_send"].at[:, pl.ds(lo, qw)],
                        dst_ref=scr[f"{p}s2_send"].at[:, pl.ds(lo, qw)],
                        send_sem=ssem.at[xy_ag_rnd, i],
                        recv_sem=rsem.at[xy_ag_rnd, i],
                        device_id=self._dev_id(me ^ off),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                    for i, off in enumerate((2, 4, 6))
                ]
            last_rnd = xy_ag_rnd + 1
            return [
                pltpu.make_async_remote_copy(
                    src_ref=scr[f"{p}s2_send"],
                    dst_ref=scr[f"{p}s2_recv"].at[c_idx],
                    send_sem=ssem.at[last_rnd, 0],
                    recv_sem=rsem.at[last_rnd, 0],
                    device_id=self._dev_id(me ^ 1),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            ]

        if sp.mode == "rsag":
            if rnd_i == 0:
                return [
                    pltpu.make_async_remote_copy(
                        src_ref=(
                            scr[f"{p}send"].at[me ^ off, pl.ds(0, sp.rows)]
                            if slice_rs
                            else scr[f"{p}send"].at[me ^ off]
                        ),
                        dst_ref=(
                            scr[f"{p}recv"].at[me, pl.ds(0, sp.rows)]
                            if slice_rs
                            else scr[f"{p}recv"].at[me]
                        ),
                        send_sem=ssem.at[0, off - 1],
                        recv_sem=rsem.at[0, off - 1],
                        device_id=self._dev_id(me ^ off),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                    for off in range(1, sp.tp)
                ]
            return [
                pltpu.make_async_remote_copy(
                    src_ref=scr[f"{p}ag_send"],
                    dst_ref=scr[f"{p}ag_recv"].at[me],
                    send_sem=ssem.at[1, off - 1],
                    recv_sem=rsem.at[1, off - 1],
                    device_id=self._dev_id(me ^ off),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for off in range(1, sp.tp)
            ]

        return [
            pltpu.make_async_remote_copy(
                src_ref=(
                    scr[f"{p}send"].at[pl.ds(0, sp.rows)]
                    if slice_rs
                    else scr[f"{p}send"]
                ),
                dst_ref=(
                    scr[f"{p}recv"].at[me, pl.ds(0, sp.rows)]
                    if slice_rs
                    else scr[f"{p}recv"].at[me]
                ),
                send_sem=ssem.at[0, off - 1],
                recv_sem=rsem.at[0, off - 1],
                device_id=self._dev_id(me ^ off),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for off in range(1, sp.tp)
        ]

    @staticmethod
    def _rs_end_round(sp: SlotCommSpec) -> int:
        if sp.n_hosts != 1:
            raise ValueError(
                "RS-only collective requires single-host tp<=8, "
                f"got n_hosts={sp.n_hosts}"
            )
        if sp.mode == "hier6":
            return 2
        return 1

    def _wait_sends_slot(
        self, sp: SlotCommSpec, *, rs_full: bool = False, rs_only: bool = False
    ) -> None:
        if sp.tp <= 1 or self.parent.skip_comm:
            return
        n_rnds = self._rs_end_round(sp) if rs_only else sp.n_rounds
        for rnd_i in range(n_rnds):
            for d in self._slot_descs(sp, rnd_i, rs_full=rs_full):
                d.wait_send()

    def _wait_prev_slot_sends(
        self, sp: SlotCommSpec, first: Any, *, prev_rs_only: Any = False
    ) -> None:
        if sp.tp <= 1 or self.parent.skip_comm:
            return

        @pl.when(jnp.logical_not(first))
        def _wait_prev():
            if isinstance(prev_rs_only, bool):
                self._wait_sends_slot(sp, rs_only=prev_rs_only)
            else:
                lax.cond(
                    prev_rs_only,
                    lambda: self._wait_sends_slot(sp, rs_only=True),
                    lambda: self._wait_sends_slot(sp, rs_only=False),
                )

    def _pack_val(self, sp: SlotCommSpec, x: jax.Array) -> jax.Array:
        if sp.fold_factor > 1:
            return jnp.concatenate(
                [x[:, j * sp.cols : (j + 1) * sp.cols] for j in range(sp.fold_factor)],
                axis=0,
            )
        if sp.pad_orig_rows:
            return jnp.concatenate(
                [x, jnp.zeros((sp.rows - sp.orig_rows, sp.cols), F32)], axis=0
            )
        return x

    def _unpack_tot(self, sp: SlotCommSpec, tot: jax.Array) -> jax.Array:
        if sp.fold_factor > 1:
            r = sp.orig_rows
            return jnp.concatenate(
                [tot[j * r : (j + 1) * r] for j in range(sp.fold_factor)], axis=1
            )
        if sp.pad_orig_rows:
            return tot[: sp.orig_rows]
        return tot

    def _reduce_scatter_stage(
        self,
        sp: SlotCommSpec,
        val: jax.Array,
        *,
        on_r0_start: Callable[[], None] | None = None,
        on_r1_start: Callable[[], None] | None = None,
        col_perm: tuple[int, ...] | None = None,
    ) -> jax.Array:
        """Run the reduce-scatter prefix for `val` (`[sp.rows, sp.cols]`) on `sp`."""
        p = f"ar{sp.slot}_"
        scr, me = self.scr, self.me
        slice_rs = sp.rs_rows > sp.rows
        row_ds = pl.ds(0, sp.rows)
        send, recv = scr[f"{p}send"], scr[f"{p}recv"]

        if sp.mode in ("hier_group8", "rsag"):
            n_peers = sp.group_size if sp.mode == "hier_group8" else sp.tp
            local_rank = lax.rem(me, n_peers) if sp.mode == "hier_group8" else me
            cw = sp.cw
            for j in range(n_peers):
                src_j = j if col_perm is None else col_perm[j]
                blk_j = val[:, src_j * cw : (src_j + 1) * cw].astype(BF16)
                if slice_rs:
                    send.at[j, row_ds][...] = blk_j
                else:
                    send[j] = blk_j
            if slice_rs:
                recv.at[local_rank, row_ds][...] = send.at[local_rank, row_ds][...]
            else:
                recv[local_rank] = send[local_rank]
            r0 = self._slot_descs(sp, 0)
            for d in r0:
                d.start()
            if on_r0_start is not None:
                on_r0_start()
            if on_r1_start is not None:
                on_r1_start()
            for d in r0:
                d.wait_recv()
            r_acc = recv.at[:, row_ds][...] if slice_rs else recv[...]
            return jnp.sum(r_acc.astype(F32), axis=0).astype(BF16)

        if sp.mode == "hier6":
            qw, hc2 = sp.qw, sp.hc2
            c_idx = lax.rem(me, 2)
            chip = lax.rem(me // 2, 4)
            c_lo = pl.multiple_of(chip * qw, qw)
            ag_send, ag_recv = scr[f"{p}ag_send"], scr[f"{p}ag_recv"]
            if slice_rs:
                send.at[0, row_ds][...] = val[:, :hc2].astype(BF16)
                send.at[1, row_ds][...] = val[:, hc2:].astype(BF16)
                recv.at[c_idx, row_ds][...] = send.at[c_idx, row_ds][...]
            else:
                send[0] = val[:, :hc2].astype(BF16)
                send[1] = val[:, hc2:].astype(BF16)
                recv[c_idx] = send[c_idx]
            r0 = self._slot_descs(sp, 0)
            for d in r0:
                d.start()
            if on_r0_start is not None:
                on_r0_start()
            for d in r0:
                d.wait_recv()

            if slice_rs:
                ag_send.at[row_ds][...] = (
                    recv.at[0, row_ds][...].astype(F32)
                    + recv.at[1, row_ds][...].astype(F32)
                ).astype(BF16)
                ag_recv.at[chip, row_ds][...] = ag_send.at[row_ds, pl.ds(c_lo, qw)][...]
            else:
                ag_send[...] = (recv[0].astype(F32) + recv[1].astype(F32)).astype(BF16)
                ag_recv[chip] = ag_send[:, pl.ds(c_lo, qw)]
            r1 = self._slot_descs(sp, 1)
            for d in r1:
                d.start()
            if on_r1_start is not None:
                on_r1_start()
            for d in r1:
                d.wait_recv()
            ag_r_sl = ag_recv.at[:, row_ds][...] if slice_rs else ag_recv[...]
            return jnp.sum(ag_r_sl.astype(F32), axis=0).astype(BF16)

        if slice_rs:
            send.at[row_ds][...] = val.astype(BF16)
            recv.at[me, row_ds][...] = send.at[row_ds][...]
        else:
            send[...] = val.astype(BF16)
            recv[me] = send[...]
        r0 = self._slot_descs(sp, 0)
        for d in r0:
            d.start()
        if on_r0_start is not None:
            on_r0_start()
        if on_r1_start is not None:
            on_r1_start()
        for d in r0:
            d.wait_recv()
        tot = (recv.at[0, row_ds][...] if slice_rs else recv[0]).astype(F32)
        for r in range(1, sp.tp):
            r_blk = recv.at[r, row_ds][...] if slice_rs else recv[r]
            tot = tot + r_blk.astype(F32)
        return tot

    def _allreduce_chunk(
        self,
        sp: SlotCommSpec,
        x: jax.Array,
        first: Any,
        *,
        prev_rs_only: Any = False,
        on_r0_start: Callable[[], None] | None = None,
        out_dtype: Any = F32,
    ) -> jax.Array:
        """All-reduce a single `sp.orig_rows`-tall slice `x` on `sp.slot`."""
        val = self._pack_val(sp, x)
        self._wait_prev_slot_sends(sp, first, prev_rs_only=prev_rs_only)

        p = f"ar{sp.slot}_"
        scr, me = self.scr, self.me
        rs_loc = self._reduce_scatter_stage(sp, val, on_r0_start=on_r0_start)

        if sp.mode == "hier_group8":
            group_size, n_hosts = sp.group_size, sp.n_hosts
            local_rank = lax.rem(me, group_size)
            host_idx = me // group_size
            ag_send, ag_recv = scr[f"{p}ag_send"], scr[f"{p}ag_recv"]
            ag_send[...] = rs_loc
            if n_hosts > 1:
                ih_recv, s2_send = scr[f"{p}ih_recv"], scr[f"{p}s2_send"]
                ih_recv[host_idx] = ag_send[...]
                r1 = self._slot_descs(sp, 1)
                for d in r1:
                    d.start()
                for d in r1:
                    d.wait_recv()
                s2_send[...] = jnp.sum(ih_recv[...].astype(F32), axis=0).astype(BF16)
                ag_recv[local_rank] = s2_send[...]
                ag_rnd = 2
            else:
                ag_recv[local_rank] = ag_send[...]
                ag_rnd = 1

            r_ag = self._slot_descs(sp, ag_rnd)
            for d in r_ag:
                d.start()
            for d in r_ag:
                d.wait_recv()
            tot = jnp.concatenate(
                [ag_recv[j] for j in range(group_size)], axis=-1
            ).astype(F32)

        elif sp.mode == "hier6":
            nh, qw, zw = sp.n_hosts, sp.qw, sp.zw
            c_idx = lax.rem(me, 2)
            chip = lax.rem(me // 2, 4)
            c_lo = pl.multiple_of(chip * qw, qw)
            xy_ag_rnd = 2 if nh == 1 else (3 if nh == 2 else 4)
            s2_send, s2_recv = scr[f"{p}s2_send"], scr[f"{p}s2_recv"]

            if nh == 1:
                s2_send[:, pl.ds(c_lo, qw)] = rs_loc
            elif nh == 2:
                hi = me // 8
                z_send, z_recv = scr[f"{p}z_send"], scr[f"{p}z_recv"]
                z_send[...] = rs_loc
                z_recv[hi] = z_send[...]
                r2 = self._slot_descs(sp, 2)
                for d in r2:
                    d.start()
                for d in r2:
                    d.wait_recv()
                s2_send[:, pl.ds(c_lo, qw)] = jnp.sum(
                    z_recv[...].astype(F32), axis=0
                ).astype(BF16)
            else:
                hi = me // 8
                z_lo = pl.multiple_of(hi * zw, zw)
                z_send, z_recv, z_out = (
                    scr[f"{p}z_send"],
                    scr[f"{p}z_recv"],
                    scr[f"{p}z_out"],
                )
                z_send[...] = rs_loc
                z_recv[hi] = z_send[:, pl.ds(z_lo, zw)]
                r2 = self._slot_descs(sp, 2)
                for d in r2:
                    d.start()
                for d in r2:
                    d.wait_recv()
                z_out[:, pl.ds(z_lo, zw)] = jnp.sum(
                    z_recv[...].astype(F32), axis=0
                ).astype(BF16)
                r3 = self._slot_descs(sp, 3)
                for d in r3:
                    d.start()
                for d in r3:
                    d.wait_recv()
                s2_send[:, pl.ds(c_lo, qw)] = z_out[...]

            r_xy_ag = self._slot_descs(sp, xy_ag_rnd)
            for d in r_xy_ag:
                d.start()
            for d in r_xy_ag:
                d.wait_recv()
            s2_recv[c_idx] = s2_send[...]
            r_last = self._slot_descs(sp, xy_ag_rnd + 1)
            for d in r_last:
                d.start()
            for d in r_last:
                d.wait_recv()
            tot = jnp.concatenate([s2_recv[0], s2_recv[1]], axis=-1).astype(F32)

        elif sp.mode == "rsag":
            ag_send, ag_recv = scr[f"{p}ag_send"], scr[f"{p}ag_recv"]
            ag_send[...] = rs_loc
            ag_recv[me] = ag_send[...]
            r1 = self._slot_descs(sp, 1)
            for d in r1:
                d.start()
            for d in r1:
                d.wait_recv()
            tot = jnp.concatenate([ag_recv[j] for j in range(sp.tp)], axis=-1).astype(
                F32
            )

        else:
            tot = rs_loc

        tot_out = self._unpack_tot(sp, tot)
        return tot_out.astype(BF16) if out_dtype == BF16 else tot_out

    def reduce_scatter_to_zrs(
        self,
        slot: int,
        routed_ref: Any,
        sh_ref: Any | None,
        z_out_ref: Any,
        *,
        dp_size: int,
        mr: int,
        row_chunk: int,
        prev_rs_full: Any,
        on_r0_start: Callable[[], None] | None = None,
        on_r1_start: Callable[[], None] | None = None,
    ) -> jax.Array | None:
        """Reduce-scatter `routed_ref` (and optional `sh_ref`) into `z_out_ref`."""
        self._used_slots.add(slot)
        sp = self.parent.slot_specs[slot]
        has_sh = sh_ref is not None
        rt_rows = dp_size * mr
        # BF16 scratch memrefs whose row count is a multiple of 16 receive (16, 128)
        # Mosaic tiling; use 16-row chunks when routed-only rows are 16-aligned.
        rt_chunk = (
            16 if (not has_sh and rt_rows % 16 == 0 and row_chunk < 16) else row_chunk
        )
        n_rt_chunks = rt_rows // rt_chunk
        n_sh_chunks = mr // row_chunk
        chunks_per_dp = mr // rt_chunk
        sub_per_blk = rt_chunk // mr if rt_chunk > mr else 1
        unaligned_mr = mr > rt_chunk and mr % rt_chunk != 0
        if unaligned_mr and (rt_chunk % row_chunk != 0 or mr % row_chunk != 0):
            raise ValueError(
                f"unaligned mr={mr} requires rt_chunk={rt_chunk} and mr divisible by "
                f"row_chunk={row_chunk}"
            )
        n_tot_chunks = n_rt_chunks + (n_sh_chunks if has_sh else 0)

        def _write_z_blk(ci: Any, blk_z: jax.Array) -> None:
            if sub_per_blk > 1:
                d_base = ci * sub_per_blk
                for s_i in range(sub_per_blk):
                    z_out_ref.at[d_base + s_i][...] = blk_z[s_i * mr : (s_i + 1) * mr]
            elif unaligned_mr:
                for h_i in range(rt_chunk // row_chunk):
                    g_row = ci * rt_chunk + h_i * row_chunk
                    d_i = g_row // mr
                    sub_off = pl.multiple_of(g_row % mr, row_chunk)
                    z_out_ref.at[d_i, pl.ds(sub_off, row_chunk)][...] = blk_z[
                        h_i * row_chunk : (h_i + 1) * row_chunk
                    ]
            elif chunks_per_dp == 1:
                z_out_ref.at[ci][...] = blk_z
            else:
                d_i = ci // chunks_per_dp
                sub_off = pl.multiple_of((ci % chunks_per_dp) * rt_chunk, rt_chunk)
                z_out_ref.at[d_i, pl.ds(sub_off, rt_chunk)][...] = blk_z

        if sp.tp <= 1 or self.parent.skip_comm:

            def _copy_rt(ci: Any, _: Any) -> None:
                r0_c = pl.multiple_of(ci * rt_chunk, rt_chunk)
                _write_z_blk(ci, routed_ref.at[pl.ds(r0_c, rt_chunk)][...].astype(BF16))
                return None

            lax.fori_loop(0, n_rt_chunks, _copy_rt, None)
            if on_r0_start is not None:
                on_r0_start()
            if on_r1_start is not None:
                on_r1_start()
            return sh_ref[...].astype(BF16) if sh_ref is not None else None

        if sp.rs_rows > sp.rows:
            lax.cond(
                prev_rs_full,
                lambda: self._wait_sends_slot(sp, rs_full=True),
                lambda: self._wait_sends_slot(sp, rs_full=False),
            )
        else:
            self._wait_sends_slot(sp, rs_full=False)

        p = f"ar{sp.slot}_"
        scr, me = self.scr, self.me
        send, recv = scr[f"{p}send"], scr[f"{p}recv"]

        def _emit_z_and_sh(red_ref: Any, n_axis0: int) -> jax.Array | None:
            def _write_rt_z(ci: Any, _: Any) -> None:
                r0_c = pl.multiple_of(ci * rt_chunk, rt_chunk)
                acc = red_ref.at[0, pl.ds(r0_c, rt_chunk)][...].astype(F32)
                for k in range(1, n_axis0):
                    acc = acc + red_ref.at[k, pl.ds(r0_c, rt_chunk)][...].astype(F32)
                _write_z_blk(ci, acc.astype(BF16))
                return None

            lax.fori_loop(0, n_rt_chunks, _write_rt_z, None)
            if not has_sh:
                return None
            sh_ds = pl.ds(rt_rows, mr)
            sh_acc = red_ref.at[0, sh_ds][...].astype(F32)
            for k in range(1, n_axis0):
                sh_acc = sh_acc + red_ref.at[k, sh_ds][...].astype(F32)
            return sh_acc.astype(BF16)

        if sp.mode == "hier6":
            if sp.n_hosts != 1:
                raise ValueError(
                    "reduce_scatter_to_zrs requires single-host hier6, "
                    f"got n_hosts={sp.n_hosts}"
                )
            hc2, qw = sp.hc2, sp.qw
            c_idx = lax.rem(me, 2)
            chip = lax.rem(me // 2, 4)
            c_lo = pl.multiple_of(chip * qw, qw)
            ag_send, ag_recv = scr[f"{p}ag_send"], scr[f"{p}ag_recv"]

            def _pack_h6(src_ref: Any, n_ch: int, dst_base: int, ch_sz: int) -> None:
                def _body(ci: Any, _: Any) -> None:
                    r_src = pl.multiple_of(ci * ch_sz, ch_sz)
                    r_dst = pl.multiple_of(dst_base + ci * ch_sz, ch_sz)
                    blk = src_ref.at[pl.ds(r_src, ch_sz)][...]
                    blk_bf = blk if blk.dtype == BF16 else blk.astype(BF16)
                    send.at[0, pl.ds(r_dst, ch_sz)][...] = blk_bf[:, :hc2]
                    send.at[1, pl.ds(r_dst, ch_sz)][...] = blk_bf[:, hc2:]
                    recv.at[c_idx, pl.ds(r_dst, ch_sz)][...] = send.at[
                        c_idx, pl.ds(r_dst, ch_sz)
                    ][...]
                    return None

                lax.fori_loop(0, n_ch, _body, None)

            _pack_h6(routed_ref, n_rt_chunks, 0, rt_chunk)
            if sh_ref is not None:
                _pack_h6(sh_ref, n_sh_chunks, rt_rows, row_chunk)

            r0 = self._slot_descs(sp, 0, rs_full=True)
            for d in r0:
                d.start()
            if on_r0_start is not None:
                on_r0_start()
            for d in r0:
                d.wait_recv()

            def _sum_h6_r0(ci: Any, _: Any) -> None:
                r0_c = pl.multiple_of(ci * rt_chunk, rt_chunk)
                ds_r = pl.ds(r0_c, rt_chunk)
                sum_blk = (
                    recv.at[0, ds_r][...].astype(F32)
                    + recv.at[1, ds_r][...].astype(F32)
                ).astype(BF16)
                ag_send.at[ds_r][...] = sum_blk
                ag_recv.at[chip, ds_r][...] = ag_send.at[ds_r, pl.ds(c_lo, qw)][...]
                return None

            lax.fori_loop(0, n_tot_chunks, _sum_h6_r0, None)
            r1 = self._slot_descs(sp, 1, rs_full=True)
            for d in r1:
                d.start()
            if on_r1_start is not None:
                on_r1_start()
            for d in r1:
                d.wait_recv()
            return _emit_z_and_sh(ag_recv, 4)

        if sp.mode in ("hier_group8", "rsag"):
            group_size, cw = sp.group_size, sp.cw
            local_rank = lax.rem(me, group_size)

            def _pack_cols(src_ref: Any, n_ch: int, dst_base: int, ch_sz: int) -> None:
                def _body(ci: Any, _: Any) -> None:
                    r_src = pl.multiple_of(ci * ch_sz, ch_sz)
                    r_dst = pl.multiple_of(dst_base + ci * ch_sz, ch_sz)
                    blk = src_ref.at[pl.ds(r_src, ch_sz)][...]
                    blk_bf = blk if blk.dtype == BF16 else blk.astype(BF16)
                    for j in range(group_size):
                        send.at[j, pl.ds(r_dst, ch_sz)][...] = blk_bf[
                            :, j * cw : (j + 1) * cw
                        ]
                    recv.at[local_rank, pl.ds(r_dst, ch_sz)][...] = send.at[
                        local_rank, pl.ds(r_dst, ch_sz)
                    ][...]
                    return None

                lax.fori_loop(0, n_ch, _body, None)

            _pack_cols(routed_ref, n_rt_chunks, 0, rt_chunk)
            if sh_ref is not None:
                _pack_cols(sh_ref, n_sh_chunks, rt_rows, row_chunk)

            r0 = self._slot_descs(sp, 0, rs_full=True)
            for d in r0:
                d.start()
            if on_r0_start is not None:
                on_r0_start()
            if on_r1_start is not None:
                on_r1_start()
            for d in r0:
                d.wait_recv()
            return _emit_z_and_sh(recv, group_size)

        # flat (tp > 1)
        def _pack_flat(src_ref: Any, n_ch: int, dst_base: int, ch_sz: int) -> None:
            def _body(ci: Any, _: Any) -> None:
                r_src = pl.multiple_of(ci * ch_sz, ch_sz)
                r_dst = pl.multiple_of(dst_base + ci * ch_sz, ch_sz)
                blk = src_ref.at[pl.ds(r_src, ch_sz)][...]
                blk_bf = blk if blk.dtype == BF16 else blk.astype(BF16)
                send.at[pl.ds(r_dst, ch_sz)][...] = blk_bf
                recv.at[me, pl.ds(r_dst, ch_sz)][...] = blk_bf
                return None

            lax.fori_loop(0, n_ch, _body, None)

        _pack_flat(routed_ref, n_rt_chunks, 0, rt_chunk)
        if sh_ref is not None:
            _pack_flat(sh_ref, n_sh_chunks, rt_rows, row_chunk)

        r0 = self._slot_descs(sp, 0, rs_full=True)
        for d in r0:
            d.start()
        if on_r0_start is not None:
            on_r0_start()
        if on_r1_start is not None:
            on_r1_start()
        for d in r0:
            d.wait_recv()
        return _emit_z_and_sh(recv, sp.tp)

    def reduce_scatter(
        self,
        slot: int,
        x: jax.Array,
        first: Any = False,
        *,
        prev_rs_only: Any = False,
        match_slot: int | None = None,
        on_r0_start: Callable[[], None] | None = None,
        on_r1_start: Callable[[], None] | None = None,
        out_dtype: Any = BF16,
    ) -> jax.Array:
        """In-host reduce-scatter `x` (`[rows, h]`) -> column shard (`[rows, zw]`)."""
        self._used_slots.add(slot)
        sp = self.parent.slot_specs[slot]
        if sp.n_hosts != 1 or sp.fold_factor != 1:
            raise ValueError(
                f"reduce_scatter requires n_hosts=1 and fold_factor=1, "
                f"got n_hosts={sp.n_hosts}, fold_factor={sp.fold_factor}"
            )
        if sp.tp <= 1 or self.parent.skip_comm:
            out = round_bf16(x) if out_dtype != BF16 else x.astype(BF16)
            if on_r0_start is not None:
                on_r0_start()
            if on_r1_start is not None:
                on_r1_start()
            return out
        orig_r = int(x.shape[0])
        if orig_r > sp.orig_rows:
            raise ValueError(
                f"reduce_scatter rows={orig_r} exceeds slot orig_rows={sp.orig_rows}"
            )
        col_perm: tuple[int, ...] | None = None
        if match_slot is not None:
            match_mode = self.parent.slot_specs[match_slot].mode
            if match_mode == "hier6" and sp.mode != "flat":
                if sp.mode in ("hier_group8", "rsag") and sp.tp == 8:
                    # Align rank-to-column ownership with slot `match_slot`'s `hier6`
                    # `all_gather`: rank `me` owns `(me % 2) * 4 + (me // 2)`.
                    col_perm = tuple((j % 2) * 4 + (j // 2) for j in range(8))
                elif sp.mode != "hier6":
                    raise ValueError(
                        f"reduce_scatter on slot {slot} mode={sp.mode!r} "
                        f"(tp={sp.tp}) cannot match hier6 layout on slot {match_slot}"
                    )
        val = self._pack_val(sp, x)
        self._wait_prev_slot_sends(sp, first, prev_rs_only=prev_rs_only)
        rs_loc = self._reduce_scatter_stage(
            sp,
            val,
            on_r0_start=on_r0_start,
            on_r1_start=on_r1_start,
            col_perm=col_perm,
        )
        rs_out = rs_loc[:orig_r] if orig_r < sp.rows else rs_loc
        return rs_out.astype(BF16) if out_dtype == BF16 else rs_out.astype(F32)

    def all_gather(
        self,
        slot: int,
        x_local: jax.Array,
        *,
        out_dtype: Any = BF16,
    ) -> jax.Array:
        """All-gather column shard `x_local` (`[rows, zw]`) on `slot`."""
        self._used_slots.add(slot)
        sp = self.parent.slot_specs[slot]
        orig_r = int(x_local.shape[0])
        if sp.tp <= 1 or self.parent.skip_comm or sp.mode == "flat":
            return x_local.astype(BF16) if out_dtype == BF16 else x_local.astype(F32)

        val = (
            jnp.concatenate(
                [x_local, jnp.zeros((sp.rows - orig_r, int(x_local.shape[1])), BF16)],
                axis=0,
            )
            if orig_r < sp.rows
            else x_local.astype(BF16)
        )
        p = f"ar{sp.slot}_"
        scr, me = self.scr, self.me

        if sp.mode == "hier6":
            if sp.n_hosts != 1:
                raise ValueError(
                    f"all_gather requires single-host hier6, got n_hosts={sp.n_hosts}"
                )
            qw = sp.qw
            c_idx = lax.rem(me, 2)
            chip = lax.rem(me // 2, 4)
            c_lo = pl.multiple_of(chip * qw, qw)
            s2_send, s2_recv = scr[f"{p}s2_send"], scr[f"{p}s2_recv"]
            s2_send[:, pl.ds(c_lo, qw)] = val.astype(BF16)
            r_xy_ag = self._slot_descs(sp, 2)
            for d in r_xy_ag:
                d.start()
            for d in r_xy_ag:
                d.wait_recv()
            s2_recv[c_idx] = s2_send[...]
            r_last = self._slot_descs(sp, 3)
            for d in r_last:
                d.start()
            for d in r_last:
                d.wait_recv()
            tot = jnp.concatenate([s2_recv[0], s2_recv[1]], axis=-1)
        else:
            group_size = sp.group_size
            local_rank = lax.rem(me, group_size)
            ag_send, ag_recv = scr[f"{p}ag_send"], scr[f"{p}ag_recv"]
            ag_send[...] = val.astype(BF16)
            ag_recv[local_rank] = ag_send[...]
            r_ag = self._slot_descs(sp, 1)
            for d in r_ag:
                d.start()
            for d in r_ag:
                d.wait_recv()
            tot = jnp.concatenate([ag_recv[j] for j in range(group_size)], axis=-1)

        tot_out = tot[:orig_r] if orig_r < sp.rows else tot
        return tot_out.astype(BF16) if out_dtype == BF16 else tot_out.astype(F32)

    def allreduce(
        self,
        slot: int,
        x: jax.Array,
        first: Any,
        *,
        prev_rs_only: Any = False,
        on_r0_start: Callable[[], None] | None = None,
        out_dtype: Any = F32,
    ) -> jax.Array:
        """All-reduce `x` on `slot`, invoking `on_r0_start` after Round 0 starts."""
        self._used_slots.add(slot)
        sp = self.parent.slot_specs[slot]
        if sp.tp <= 1 or self.parent.skip_comm:
            out = round_bf16(x) if out_dtype != BF16 else x.astype(BF16)
            if on_r0_start is not None:
                on_r0_start()
            return out
        n_rows = int(x.shape[0])
        if n_rows <= sp.orig_rows:
            return self._allreduce_chunk(
                sp,
                x,
                first,
                prev_rs_only=prev_rs_only,
                on_r0_start=on_r0_start,
                out_dtype=out_dtype,
            )
        if n_rows % sp.orig_rows != 0:
            raise ValueError(
                f"AR payload rows={n_rows} not divisible by chunk "
                f"orig_rows={sp.orig_rows}"
            )
        n_chunks = n_rows // sp.orig_rows
        parts = [
            self._allreduce_chunk(
                sp,
                x[ci * sp.orig_rows : (ci + 1) * sp.orig_rows],
                first if ci == 0 else jnp.bool_(False),
                prev_rs_only=prev_rs_only if ci == 0 else False,
                on_r0_start=on_r0_start if ci == 0 else None,
                out_dtype=out_dtype,
            )
            for ci in range(n_chunks)
        ]
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)

    def drain_sends(
        self,
        *,
        rs_full_slots: set[int] | None = None,
        rs_only_slots: set[int] | None = None,
    ) -> None:
        """Wait for any outstanding remote sends before kernel exit."""
        for slot in sorted(self._used_slots):
            rs_full = bool(rs_full_slots and slot in rs_full_slots)
            rs_only = bool(rs_only_slots and slot in rs_only_slots)
            self._wait_sends_slot(
                self.parent.slot_specs[slot], rs_full=rs_full, rs_only=rs_only
            )

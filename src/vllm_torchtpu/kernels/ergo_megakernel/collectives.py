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

    def scratch_specs(self, prefix: str) -> list[tuple[str, Any]]:
        """Return VMEM and DMA semaphore specs for this slot."""
        if self.tp <= 1:
            return []
        if self.mode == "hier_group8":
            specs: list[tuple[str, Any]] = [
                (
                    f"{prefix}send",
                    pltpu.VMEM((self.group_size, self.rows, self.cw), BF16),
                ),
                (
                    f"{prefix}recv",
                    pltpu.VMEM((self.group_size, self.rows, self.cw), BF16),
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
                (f"{prefix}send", pltpu.VMEM((2, self.rows, self.hc2), BF16)),
                (f"{prefix}recv", pltpu.VMEM((2, self.rows, self.hc2), BF16)),
                (f"{prefix}ag_send", pltpu.VMEM((self.rows, self.hc2), BF16)),
                (f"{prefix}ag_recv", pltpu.VMEM((4, self.rows, self.qw), BF16)),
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
                (f"{prefix}send", pltpu.VMEM((self.tp, self.rows, self.cw), BF16)),
                (f"{prefix}recv", pltpu.VMEM((self.tp, self.rows, self.cw), BF16)),
                (f"{prefix}ag_send", pltpu.VMEM((self.rows, self.cw), BF16)),
                (f"{prefix}ag_recv", pltpu.VMEM((self.tp, self.rows, self.cw), BF16)),
            ]
        else:
            specs = [
                (f"{prefix}send", pltpu.VMEM((self.rows, self.cols), BF16)),
                (f"{prefix}recv", pltpu.VMEM((self.tp, self.rows, self.cols), BF16)),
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
) -> SlotCommSpec:
    """Build `SlotCommSpec` with per-slot mode selection and live-row packing."""
    if tp <= 1:
        eff_rows = round_up(rows, 8)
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
        )

    payload_bytes = rows * h * 2
    hier6_align = (8 if tp <= 16 else tp) * 128
    group_size = 8 if tp >= 8 else tp
    g8_align = group_size * 128

    if mode == "auto":
        if tp in (8, 16, 32):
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

    if eff_mode == "hier_group8":
        if h % g8_align != 0:
            raise ValueError(
                f"hier_group8 requires h={h} divisible by {g8_align} (tp={tp})"
            )
        eff_rows, eff_cols, fold_factor, pad_orig = _choose_fold_shape(
            rows, h, g8_align
        )
        n_hosts = tp // group_size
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
        )

    if eff_mode == "hier6":
        if tp not in (8, 16, 32) or h % hier6_align != 0:
            raise ValueError(
                f"hier6 requires tp in (8, 16, 32) and h={h} divisible by {hier6_align}"
            )
        eff_rows, eff_cols, fold_factor, pad_orig = _choose_fold_shape(
            rows, h, hier6_align
        )
        n_hosts = tp // 8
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
        )

    if eff_mode == "rsag":
        rs_align = tp * 128
        if h % rs_align != 0:
            raise ValueError(f"rsag requires h={h} divisible by {rs_align}")
        eff_rows, eff_cols, fold_factor, pad_orig = _choose_fold_shape(
            rows, h, rs_align
        )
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
        )

    eff_rows = round_up(rows, 8)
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
    )


class ErgoAllReduce:
    """Per-slot collective engine with payload-based mode selection.

    Contract: callers must strictly alternate between slot ``0`` and slot ``1``
    so each intervening all-reduce on the other slot barriers all peers before
    ``slot`` receive buffers are overwritten, and every rank must invoke all
    used slots unconditionally before ``drain_sends()`` exits.
    """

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
        if (
            r_tok > 64
            and not skip_comm
            and (comm_mode in ("auto", "rsag", "flat") or rsag or hier == 0 or tp <= 1)
            and (tp <= 1 or h % (tp * 128) == 0 or comm_mode == "flat")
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
    ):
        self.tp = tp
        self.skip_comm = bool(skip_comm)
        self.mode = resolve_comm_mode(tp, h, hier, rsag, comm_mode)
        self.h = h
        self.chunk_rows = chunk_rows
        if chunk_rows is not None and chunk_rows <= 0:
            raise ValueError(f"chunk_rows={chunk_rows} must be positive")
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
            )
            else self.mode
        )
        s1_mode = (
            s0_mode
            if s0_mode == "rsag" and slot1_rows * h * 2 >= 2 * 1024 * 1024
            else self.mode
        )
        s0 = make_slot_spec(slot=0, tp=tp, rows=s0_rows, h=h, mode=s0_mode)
        s1 = make_slot_spec(slot=1, tp=tp, rows=s1_rows, h=h, mode=s1_mode)
        for sp_chk, max_r in ((s0, slot0_rows), (s1, slot1_rows)):
            if sp_chk.orig_rows < max_r and sp_chk.tp > 1 and not self.skip_comm:
                if max_r % sp_chk.orig_rows != 0:
                    raise ValueError(
                        f"slot rows {max_r} not divisible by "
                        f"chunk_rows={sp_chk.orig_rows}"
                    )
                if sp_chk.mode not in ("rsag", "flat"):
                    raise ValueError(
                        "chunked allreduce requires all-to-all barrier mode "
                        f"('rsag' or 'flat'), got {sp_chk.mode!r}"
                    )
        self.slot_specs: dict[int, SlotCommSpec] = {0: s0, 1: s1}
        self._scr_specs = [
            *s0.scratch_specs("ar0_"),
            *s1.scratch_specs("ar1_"),
        ]

    def scratch_specs(self) -> list[tuple[str, Any]]:
        """Return scratch entries for `pallas_call(..., scratch_shapes=...)`."""
        return list(self._scr_specs)

    def bind(self, scr: dict[str, Any], me: Any) -> _BoundErgoAllReduce:
        """Bind scratch refs inside `kernel_body`."""
        return _BoundErgoAllReduce(parent=self, scr=scr, me=me)


class _BoundErgoAllReduce:
    """In-kernel bound collective runner."""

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
        if (
            r_tok > 64
            and not skip_comm
            and (comm_mode in ("auto", "rsag", "flat") or rsag or hier == 0 or tp <= 1)
            and (tp <= 1 or h % (tp * 128) == 0 or comm_mode == "flat")
        ):
            return 128
        return None

    def __init__(self, *, parent: ErgoAllReduce, scr: dict[str, Any], me: Any):
        self.parent = parent
        self.scr = scr
        self.me = me
        self._used_slots: set[int] = set()

    def _slot_descs(self, sp: SlotCommSpec, rnd_i: int) -> list[Any]:
        p = f"ar{sp.slot}_"
        scr, me = self.scr, self.me
        ssem, rsem = scr[f"{p}ssem"], scr[f"{p}rsem"]

        if sp.mode == "hier_group8":
            group_size, n_hosts = sp.group_size, sp.n_hosts
            local_rank = lax.rem(me, group_size)
            host_idx = me // group_size
            if rnd_i == 0:
                return [
                    pltpu.make_async_remote_copy(
                        src_ref=scr[f"{p}send"].at[local_rank ^ off],
                        dst_ref=scr[f"{p}recv"].at[local_rank],
                        send_sem=ssem.at[0, off - 1],
                        recv_sem=rsem.at[0, off - 1],
                        device_id=(me ^ off,),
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
                        device_id=(me ^ (hx * group_size),),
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
                    device_id=(me ^ off,),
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
                        src_ref=scr[f"{p}send"].at[1 - c_idx],
                        dst_ref=scr[f"{p}recv"].at[c_idx],
                        send_sem=ssem.at[0, 0],
                        recv_sem=rsem.at[0, 0],
                        device_id=(me ^ 1,),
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
                            src_ref=scr[f"{p}ag_send"].at[:, pl.ds(lo, qw)],
                            dst_ref=scr[f"{p}ag_recv"].at[chip],
                            send_sem=ssem.at[1, i],
                            recv_sem=rsem.at[1, i],
                            device_id=(peer,),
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
                            device_id=(me ^ 8,),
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
                            device_id=(me ^ (hx * 8),),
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
                        device_id=(me ^ (hx * 8),),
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
                        device_id=(me ^ off,),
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
                    device_id=(me ^ 1,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
            ]

        if sp.mode == "rsag":
            if rnd_i == 0:
                return [
                    pltpu.make_async_remote_copy(
                        src_ref=scr[f"{p}send"].at[me ^ off],
                        dst_ref=scr[f"{p}recv"].at[me],
                        send_sem=ssem.at[0, off - 1],
                        recv_sem=rsem.at[0, off - 1],
                        device_id=(me ^ off,),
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
                    device_id=(me ^ off,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                for off in range(1, sp.tp)
            ]

        return [
            pltpu.make_async_remote_copy(
                src_ref=scr[f"{p}send"],
                dst_ref=scr[f"{p}recv"].at[me],
                send_sem=ssem.at[0, off - 1],
                recv_sem=rsem.at[0, off - 1],
                device_id=(me ^ off,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            for off in range(1, sp.tp)
        ]

    def _wait_sends_slot(self, sp: SlotCommSpec) -> None:
        if sp.tp <= 1 or self.parent.skip_comm:
            return
        for rnd_i in range(sp.n_rounds):
            for d in self._slot_descs(sp, rnd_i):
                d.wait_send()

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

    def _allreduce_chunk(
        self,
        sp: SlotCommSpec,
        x: jax.Array,
        first: Any,
        *,
        on_r0_start: Callable[[], None] | None = None,
        out_dtype: Any = F32,
    ) -> jax.Array:
        """All-reduce a single `sp.orig_rows`-tall slice `x` on `sp.slot`."""
        val = self._pack_val(sp, x)

        @pl.when(jnp.logical_not(first))
        def _wait_prev():
            self._wait_sends_slot(sp)

        p = f"ar{sp.slot}_"
        scr, me = self.scr, self.me

        if sp.mode == "hier_group8":
            group_size, n_hosts, cw = sp.group_size, sp.n_hosts, sp.cw
            local_rank = lax.rem(me, group_size)
            host_idx = me // group_size
            send, recv = scr[f"{p}send"], scr[f"{p}recv"]
            ag_send, ag_recv = scr[f"{p}ag_send"], scr[f"{p}ag_recv"]
            for j in range(group_size):
                send[j] = val[:, j * cw : (j + 1) * cw].astype(BF16)
            recv[local_rank] = send[local_rank]
            r0 = self._slot_descs(sp, 0)
            for d in r0:
                d.start()
            if on_r0_start is not None:
                on_r0_start()
            for d in r0:
                d.wait_recv()

            ag_send[...] = jnp.sum(recv[...].astype(F32), axis=0).astype(BF16)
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
            nh, qw, zw, hc2 = sp.n_hosts, sp.qw, sp.zw, sp.hc2
            c_idx = lax.rem(me, 2)
            chip = lax.rem(me // 2, 4)
            c_lo = pl.multiple_of(chip * qw, qw)
            xy_ag_rnd = 2 if nh == 1 else (3 if nh == 2 else 4)
            send, recv = scr[f"{p}send"], scr[f"{p}recv"]
            ag_send, ag_recv = scr[f"{p}ag_send"], scr[f"{p}ag_recv"]
            s2_send, s2_recv = scr[f"{p}s2_send"], scr[f"{p}s2_recv"]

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

            ag_send[...] = (recv[0].astype(F32) + recv[1].astype(F32)).astype(BF16)
            ag_recv[chip] = ag_send[:, pl.ds(c_lo, qw)]
            r1 = self._slot_descs(sp, 1)
            for d in r1:
                d.start()
            for d in r1:
                d.wait_recv()

            if nh == 1:
                s2_send[:, pl.ds(c_lo, qw)] = jnp.sum(
                    ag_recv[...].astype(F32), axis=0
                ).astype(BF16)
            elif nh == 2:
                hi = me // 8
                z_send, z_recv = scr[f"{p}z_send"], scr[f"{p}z_recv"]
                z_send[...] = jnp.sum(ag_recv[...].astype(F32), axis=0).astype(BF16)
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
                z_send[...] = jnp.sum(ag_recv[...].astype(F32), axis=0).astype(BF16)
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
            cw = sp.cw
            send, recv = scr[f"{p}send"], scr[f"{p}recv"]
            ag_send, ag_recv = scr[f"{p}ag_send"], scr[f"{p}ag_recv"]
            for j in range(sp.tp):
                send[j] = val[:, j * cw : (j + 1) * cw].astype(BF16)
            recv[me] = send[me]
            r0 = self._slot_descs(sp, 0)
            for d in r0:
                d.start()
            if on_r0_start is not None:
                on_r0_start()
            for d in r0:
                d.wait_recv()

            ag_send[...] = jnp.sum(recv[...].astype(F32), axis=0).astype(BF16)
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
            send, recv = scr[f"{p}send"], scr[f"{p}recv"]
            send[...] = val.astype(BF16)
            recv[me] = send[...]
            r0 = self._slot_descs(sp, 0)
            for d in r0:
                d.start()
            if on_r0_start is not None:
                on_r0_start()
            for d in r0:
                d.wait_recv()
            tot = recv[0].astype(F32)
            for r in range(1, sp.tp):
                tot = tot + recv[r].astype(F32)

        tot_out = self._unpack_tot(sp, tot)
        return tot_out.astype(BF16) if out_dtype == BF16 else tot_out

    def allreduce(
        self,
        slot: int,
        x: jax.Array,
        first: Any,
        *,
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
                sp, x, first, on_r0_start=on_r0_start, out_dtype=out_dtype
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
                on_r0_start=on_r0_start if ci == 0 else None,
                out_dtype=out_dtype,
            )
            for ci in range(n_chunks)
        ]
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)

    def drain_sends(self) -> None:
        """Wait for any outstanding remote sends before kernel exit."""
        for slot in sorted(self._used_slots):
            self._wait_sends_slot(self.parent.slot_specs[slot])

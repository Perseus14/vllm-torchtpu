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
"""Unit tests for opt-in hybrid KV-cache group-size override."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.v1.core import kv_cache_planning
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

from vllm_torchtpu import envs
from vllm_torchtpu.spec_decode.kv_group_patch import (
    _is_pure_attention_spec,
    choose_optimal_group_size,
    parse_hybrid_kv_draft_group_size,
    parse_hybrid_kv_group_size,
    patch_vllm_hybrid_kv_group_size,
)


def _restore_uniform_group_fn(orig):
    kv_cache_planning._get_kv_cache_groups_uniform_page_size = orig


def test_parse_hybrid_kv_group_size(monkeypatch):
    for val in ("", "0", "off", "False", "no", "none"):
        monkeypatch.setattr(envs, "TPU_HYBRID_KV_GROUP_SIZE", val)
        assert parse_hybrid_kv_group_size() is None

    monkeypatch.setattr(envs, "TPU_HYBRID_KV_GROUP_SIZE", "auto")
    assert parse_hybrid_kv_group_size() == "auto"

    monkeypatch.setattr(envs, "TPU_HYBRID_KV_GROUP_SIZE", "8")
    assert parse_hybrid_kv_group_size() == 8

    for bad in ("abc", "0.5", "-1"):
        monkeypatch.setattr(envs, "TPU_HYBRID_KV_GROUP_SIZE", bad)
        with pytest.raises(ValueError):
            parse_hybrid_kv_group_size()


def test_parse_hybrid_kv_draft_group_size(monkeypatch):
    monkeypatch.setattr(envs, "TPU_HYBRID_KV_DRAFT_GROUP_SIZE", 0)
    assert parse_hybrid_kv_draft_group_size() is None

    monkeypatch.setattr(envs, "TPU_HYBRID_KV_DRAFT_GROUP_SIZE", 1)
    assert parse_hybrid_kv_draft_group_size() == 1

    monkeypatch.setattr(envs, "TPU_HYBRID_KV_DRAFT_GROUP_SIZE", -2)
    with pytest.raises(ValueError):
        parse_hybrid_kv_draft_group_size()


def test_choose_optimal_group_size():
    # Exact cost: 48*512 + 16*131072 + 5*32768 = 2,285,568.
    # g=2 rounds 5 -> 6 (+32768 = 1.43% <= 2%).
    assert choose_optimal_group_size([48, 16, 5], [512, 131072, 32768], "auto") == 2
    assert choose_optimal_group_size([48, 16, 5], [512, 131072, 32768], 4) == 4
    assert choose_optimal_group_size([48, 16, 5], [512, 131072, 32768], 8) == 8
    assert choose_optimal_group_size([48, 16, 5], [512, 131072, 32768], 16) == 16
    assert choose_optimal_group_size([48, 16, 5], [512, 131072, 32768], 99) == 48


def test_is_pure_attention_spec():
    class DummyMambaSpec:
        num_kv_heads = 4
        head_size = 64

    full_spec = FullAttentionSpec(
        block_size=16, num_kv_heads=8, head_size=128, dtype=torch.bfloat16
    )
    assert _is_pure_attention_spec(full_spec) is True
    assert _is_pure_attention_spec(DummyMambaSpec()) is False
    assert _is_pure_attention_spec(SimpleNamespace()) is False


def _make_hybrid_spec() -> dict[str, FullAttentionSpec | SlidingWindowSpec]:
    swa = SlidingWindowSpec(
        block_size=16,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=512,
    )
    full = FullAttentionSpec(
        block_size=16,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.bfloat16,
    )
    draft = FullAttentionSpec(
        block_size=16,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.bfloat16,
    )
    spec: dict[str, FullAttentionSpec | SlidingWindowSpec] = {}
    for i in range(48):
        spec[f"target.swa.{i}"] = swa
    for i in range(16):
        spec[f"target.full.{i}"] = full
    for i in range(5):
        spec[f"draft.full.{i}"] = draft
    return spec


def test_patch_vllm_hybrid_kv_group_size_delegation_and_splitting(monkeypatch):
    orig_calls = 0

    def fake_orig(kv_cache_spec):
        nonlocal orig_calls
        orig_calls += 1
        return f"orig:{len(kv_cache_spec)}"

    saved = kv_cache_planning._get_kv_cache_groups_uniform_page_size
    try:
        monkeypatch.setattr(
            kv_cache_planning, "_get_kv_cache_groups_uniform_page_size", fake_orig
        )
        patch_vllm_hybrid_kv_group_size()
        patched_fn = kv_cache_planning._get_kv_cache_groups_uniform_page_size
        # Second patch call is a no-op (idempotent).
        patch_vllm_hybrid_kv_group_size()
        assert kv_cache_planning._get_kv_cache_groups_uniform_page_size is patched_fn

        kv_spec = _make_hybrid_spec()

        # Default disabled ("0") delegates directly to upstream.
        monkeypatch.setattr(envs, "TPU_HYBRID_KV_GROUP_SIZE", "0")
        assert patched_fn(kv_spec) == "orig:69"
        assert orig_calls == 1

        # Any non-attention (e.g. Mamba) spec delegates directly to upstream.
        class DummyMambaSpec:
            num_kv_heads = 4
            head_size = 64

        monkeypatch.setattr(envs, "TPU_HYBRID_KV_GROUP_SIZE", "8")
        assert patched_fn({**kv_spec, "mamba.0": DummyMambaSpec()}) == "orig:70"
        assert orig_calls == 2

        # TPU_HYBRID_KV_GROUP_SIZE=8 on [48, 16, 5] -> 6 + 2 + 1 = 9 groups.
        monkeypatch.setattr(envs, "TPU_HYBRID_KV_GROUP_SIZE", "8")
        monkeypatch.setattr(envs, "TPU_HYBRID_KV_DRAFT_GROUP_SIZE", 0)
        groups = patched_fn(kv_spec)
        assert len(groups) == 9
        assert [len(g.layer_names) for g in groups] == [8] * 8 + [5]
        assert orig_calls == 2

        # With TPU_HYBRID_KV_DRAFT_GROUP_SIZE=1 -> 6 + 2 + 5 = 13 groups.
        monkeypatch.setattr(envs, "TPU_HYBRID_KV_DRAFT_GROUP_SIZE", 1)
        with patch.object(
            kv_cache_planning,
            "create_kv_cache_group_specs",
            wraps=kv_cache_planning.create_kv_cache_group_specs,
        ) as create_spy:
            groups_draft_split = patched_fn(kv_spec)
        assert create_spy.call_count == 1
        assert len(groups_draft_split) == 13
        assert [len(g.layer_names) for g in groups_draft_split] == [8] * 8 + [1] * 5
    finally:
        _restore_uniform_group_fn(saved)

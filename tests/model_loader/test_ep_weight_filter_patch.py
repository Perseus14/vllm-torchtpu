# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Unit tests for the DefaultModelLoader EP weight-filter patch.

vLLM 0.27.0's ``should_skip_weight`` only matches names ending in
``.weight``, so a compressed-tensors MXFP4 checkpoint (``.weight_packed`` /
``.weight_scale``) reads every expert's bytes on every rank. The TPU patch
widens the suffix allowlist, and skips tensors the loading model marks
unused (``is_unused_checkpoint_weight``) before they are read. No TPU, no
network.
"""

import math
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_torchtpu import model_loader_patches
from vllm_torchtpu.model_loader_patches import (
    _local_tensor_ranges,
    _sharded_runai_weights_iterator,
    _should_skip_weight_tpu,
    _start_ep_range_prefetch,
    patch_default_loader_ep_weight_filter,
)

_LOCAL = {0, 1, 27}


def _expert_name(expert_id: int, suffix: str) -> str:
    return (
        f"language_model.model.layers.3.block_sparse_moe.experts.{expert_id}.w1{suffix}"
    )


# ---------------------------------------------------------------------------
# _should_skip_weight_tpu
# ---------------------------------------------------------------------------


def test_remote_expert_packed_and_scale_skipped():
    assert _should_skip_weight_tpu(_expert_name(500, ".weight_packed"), _LOCAL)
    assert _should_skip_weight_tpu(_expert_name(500, ".weight_scale"), _LOCAL)
    assert _should_skip_weight_tpu(_expert_name(500, ".weight_scale_inv"), _LOCAL)
    assert _should_skip_weight_tpu(_expert_name(500, ".weight_scale_2"), _LOCAL)
    assert _should_skip_weight_tpu(_expert_name(500, ".weight"), _LOCAL)


def test_remote_expert_dsv4_scale_skipped():
    # DeepSeek-V4 stores the per-expert MXFP4 block scales as ``.scale``.
    name = "layers.3.ffn.experts.{}.w1.scale"
    assert _should_skip_weight_tpu(name.format(500), _LOCAL)
    assert not _should_skip_weight_tpu(name.format(27), _LOCAL)


def test_local_expert_packed_and_scale_kept():
    assert not _should_skip_weight_tpu(_expert_name(27, ".weight_packed"), _LOCAL)
    assert not _should_skip_weight_tpu(_expert_name(27, ".weight_scale"), _LOCAL)
    assert not _should_skip_weight_tpu(_expert_name(27, ".weight_scale_inv"), _LOCAL)
    assert not _should_skip_weight_tpu(_expert_name(27, ".weight_scale_2"), _LOCAL)


def test_remote_expert_input_scale_kept():
    # NVFP4 per-expert activation scales feed a global-max reduction in
    # FlashInfer backends; they must stay unfiltered on every rank.
    assert not _should_skip_weight_tpu(_expert_name(500, ".input_scale"), _LOCAL)


def test_no_local_ids_keeps_everything():
    # Filter off (EP weight filter disabled): the upstream contract is that
    # local_expert_ids=None keeps every tensor.
    assert not _should_skip_weight_tpu(_expert_name(500, ".weight_packed"), None)


def test_dense_and_fused_names_kept():
    for name in (
        "language_model.model.layers.3.self_attn.o_proj.weight",
        "language_model.model.layers.3.block_sparse_moe.gate.weight",
        "language_model.model.embed_tokens.weight",
        # 3D fused-expert layout: no numeric id, full tensor must load.
        "model.layers.3.mlp.experts.gate_proj.weight",
    ):
        assert not _should_skip_weight_tpu(name, _LOCAL), name


# ---------------------------------------------------------------------------
# Patch installation
# ---------------------------------------------------------------------------


def _restore_iterators(monkeypatch):
    from vllm.model_executor.model_loader import default_loader, weight_utils

    monkeypatch.setattr(
        weight_utils,
        "safetensors_weights_iterator",
        weight_utils.safetensors_weights_iterator,
    )
    monkeypatch.setattr(
        default_loader,
        "safetensors_weights_iterator",
        default_loader.safetensors_weights_iterator,
    )
    monkeypatch.setattr(
        default_loader.DefaultModelLoader,
        "_get_weights_iterator",
        default_loader.DefaultModelLoader._get_weights_iterator,
    )
    monkeypatch.setattr(
        default_loader.DefaultModelLoader,
        "load_weights",
        default_loader.DefaultModelLoader.load_weights,
    )


def test_patch_installs_predicate_and_is_idempotent(monkeypatch):
    from vllm.model_executor.model_loader import (
        default_loader,
        ep_weight_filter,
        weight_utils,
    )

    # Register teardown restoration of the attributes the patch overwrites.
    monkeypatch.setattr(
        weight_utils, "should_skip_weight", weight_utils.should_skip_weight
    )
    monkeypatch.setattr(
        ep_weight_filter, "should_skip_weight", ep_weight_filter.should_skip_weight
    )
    # delattr(raising=False) records nothing when the flag is absent, so it
    # would not undo the stamp the patch sets. setattr registers a teardown
    # that deletes (or restores) it.
    monkeypatch.setattr(weight_utils, "_tpu_ep_filter_patch", False, raising=False)
    _restore_iterators(monkeypatch)

    patch_default_loader_ep_weight_filter()
    assert weight_utils.should_skip_weight is _should_skip_weight_tpu
    assert ep_weight_filter.should_skip_weight is _should_skip_weight_tpu
    assert weight_utils._tpu_ep_filter_patch is True
    assert default_loader.safetensors_weights_iterator is (
        weight_utils.safetensors_weights_iterator
    )

    # A second call must not re-apply over a foreign value.
    foreign = object()
    weight_utils.should_skip_weight = foreign
    patch_default_loader_ep_weight_filter()
    assert weight_utils.should_skip_weight is foreign


# ---------------------------------------------------------------------------
# Iterator integration: real safetensors keys, lazy load path
# ---------------------------------------------------------------------------


def test_lazy_iterator_filters_remote_packed_and_scale(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from vllm.model_executor.model_loader import weight_utils

    e = "model.layers.0.mlp.experts"
    tensors = {
        f"{e}.0.w1.weight_packed": torch.zeros(8, dtype=torch.uint8),
        f"{e}.0.w1.weight_scale": torch.zeros(1, dtype=torch.uint8),
        f"{e}.0.w1.weight_scale_inv": torch.zeros(1, dtype=torch.float32),
        f"{e}.0.w1.weight_scale_2": torch.zeros(1, dtype=torch.float32),
        f"{e}.7.w1.weight_packed": torch.zeros(8, dtype=torch.uint8),
        f"{e}.7.w1.weight_scale": torch.zeros(1, dtype=torch.uint8),
        f"{e}.7.w1.weight_scale_inv": torch.zeros(1, dtype=torch.float32),
        f"{e}.7.w1.weight_scale_2": torch.zeros(1, dtype=torch.float32),
        f"{e}.7.w1.input_scale": torch.zeros(1, dtype=torch.float32),
        "model.layers.0.self_attn.o_proj.weight": torch.zeros(2, 2),
    }
    shard = tmp_path / "model-00001.safetensors"
    save_file(tensors, str(shard))

    # Track which tensors are actually read from disk.
    read_names = []
    real_safe_open = weight_utils.safe_open

    class _TrackingSafeOpen:
        def __init__(self, *args, **kwargs):
            self._inner = real_safe_open(*args, **kwargs)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def keys(self):
            return self._inner.keys()

        def get_tensor(self, name):
            read_names.append(name)
            return self._inner.get_tensor(name)

    monkeypatch.setattr(weight_utils, "should_skip_weight", _should_skip_weight_tpu)
    monkeypatch.setattr(weight_utils, "safe_open", _TrackingSafeOpen)

    yielded = {
        name
        for name, _ in weight_utils.safetensors_weights_iterator(
            [str(shard)], use_tqdm_on_load=False, local_expert_ids={0}
        )
    }

    assert f"{e}.0.w1.weight_packed" in yielded
    assert f"{e}.0.w1.weight_scale" in yielded
    assert f"{e}.0.w1.weight_scale_inv" in yielded
    assert f"{e}.0.w1.weight_scale_2" in yielded
    assert f"{e}.7.w1.input_scale" in yielded
    assert "model.layers.0.self_attn.o_proj.weight" in yielded
    assert f"{e}.7.w1.weight_packed" not in yielded
    assert f"{e}.7.w1.weight_scale" not in yielded
    assert f"{e}.7.w1.weight_scale_inv" not in yielded
    assert f"{e}.7.w1.weight_scale_2" not in yielded
    # Skipped tensors must never be read from disk, not just not yielded.
    assert f"{e}.7.w1.weight_packed" not in read_names
    assert f"{e}.7.w1.weight_scale" not in read_names
    assert f"{e}.7.w1.weight_scale_inv" not in read_names
    assert f"{e}.7.w1.weight_scale_2" not in read_names


# ---------------------------------------------------------------------------
# EP-local range prefetch
# ---------------------------------------------------------------------------

_E = "model.layers.0.mlp.experts"


def _save_shard(tmp_path):
    from safetensors.torch import save_file

    # Two remote experts sit between the local ones and the dense tensor, so
    # the kept tensors form more than one byte range.
    tensors = {
        f"{_E}.0.w1.weight_packed": torch.ones(64, dtype=torch.uint8),
        f"{_E}.0.w1.scale": torch.ones(4, dtype=torch.uint8),
        f"{_E}.5.w1.weight_packed": torch.ones(64, dtype=torch.uint8),
        f"{_E}.6.w1.weight_packed": torch.ones(64, dtype=torch.uint8),
        f"{_E}.7.w1.scale": torch.ones(4, dtype=torch.uint8),
        "model.layers.0.self_attn.o_proj.weight": torch.ones(4, 4),
    }
    shard = tmp_path / "model-00001.safetensors"
    save_file(tensors, str(shard))
    return str(shard)


def _header(path):
    import json
    import struct

    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return 8 + n, header


def test_local_tensor_ranges_cover_exactly_the_kept_tensors(tmp_path):
    shard = _save_shard(tmp_path)
    base, header = _header(shard)

    ranges = _local_tensor_ranges(shard, {0})

    covered = set()
    for lo, hi in ranges:
        covered.update(range(lo, hi))
    for name, info in header.items():
        start, end = (base + o for o in info["data_offsets"])
        span = set(range(start, end))
        if _should_skip_weight_tpu(name, {0}):
            assert not span & covered, name
        else:
            assert span <= covered, name
    # Ranges are sorted, disjoint and non-adjacent (adjacent spans merge).
    assert all(a[1] < b[0] for a, b in zip(ranges, ranges[1:]))


def test_local_tensor_ranges_all_local_is_one_range(tmp_path):
    shard = _save_shard(tmp_path)
    base, header = _header(shard)
    end = base + max(info["data_offsets"][1] for info in header.values())

    assert _local_tensor_ranges(shard, {0, 5, 6, 7}) == [(base, end)]


def test_range_prefetch_reads_only_local_ranges(tmp_path, monkeypatch):
    import os

    shard = _save_shard(tmp_path)

    import threading

    started = []

    class _RecordedThread(threading.Thread):
        def start(self):
            started.append(self)
            super().start()

    reads = []
    real_pread = os.pread

    def tracking_pread(fd, n, off):
        reads.append((off, off + n))
        return real_pread(fd, n, off)

    monkeypatch.setattr(model_loader_patches.threading, "Thread", _RecordedThread)
    monkeypatch.setattr(model_loader_patches.os, "pread", tracking_pread)

    _start_ep_range_prefetch([shard], {0}, num_threads=2, block_size=16)
    for thread in started:
        thread.join(timeout=30)

    expected = set()
    for lo, hi in _local_tensor_ranges(shard, {0}):
        expected.update(range(lo, hi))
    read = set()
    for lo, hi in reads:
        assert hi - lo <= 16
        read.update(range(lo, hi))
    assert read == expected


def test_prefetch_strategy_under_filter_switches_to_lazy(tmp_path, monkeypatch):
    from vllm.model_executor.model_loader import ep_weight_filter, weight_utils

    shard = _save_shard(tmp_path)
    monkeypatch.setattr(
        weight_utils, "should_skip_weight", weight_utils.should_skip_weight
    )
    monkeypatch.setattr(
        ep_weight_filter, "should_skip_weight", ep_weight_filter.should_skip_weight
    )
    monkeypatch.setattr(weight_utils, "_tpu_ep_filter_patch", False, raising=False)
    _restore_iterators(monkeypatch)

    original = weight_utils.safetensors_weights_iterator
    strategies = []

    def recording_iterator(files, use_tqdm, strategy=None, local_ids=None, **kw):
        strategies.append(strategy)
        return original(files, use_tqdm, strategy, local_ids, **kw)

    prefetches = []
    monkeypatch.setattr(
        weight_utils, "safetensors_weights_iterator", recording_iterator
    )
    monkeypatch.setattr(
        model_loader_patches,
        "_start_ep_range_prefetch",
        lambda files, ids, threads, block: prefetches.append((files, ids)),
    )
    patch_default_loader_ep_weight_filter()
    iterator = weight_utils.safetensors_weights_iterator

    names = {
        name for name, _ in iterator([shard], False, "prefetch", local_expert_ids={0})
    }
    assert strategies == ["lazy"]
    assert prefetches == [([shard], {0})]
    assert f"{_E}.0.w1.scale" in names
    assert f"{_E}.7.w1.scale" not in names

    # Filter off: upstream prefetch runs unchanged.
    list(iterator([shard], False, "prefetch", local_expert_ids=None))
    assert strategies == ["lazy", "prefetch"]
    assert len(prefetches) == 1


# ---------------------------------------------------------------------------
# Unused checkpoint weight filtering (MTP shards + co-located tensors + EP)
# ---------------------------------------------------------------------------


def _write_indexed_mtp_checkpoint(tmp_path):
    import json

    from safetensors.torch import save_file

    shards = {
        "main.safetensors": {
            "model.layers.0.self_attn.q_proj.weight": torch.ones(2, 2),
        },
        "vocab.safetensors": {
            "model.embed_tokens.weight": torch.full((4, 2), 2.0),
        },
        "head.safetensors": {
            "lm_head.weight": torch.full((4, 2), 3.0),
        },
        "mtp_remote_expert.safetensors": {
            "mtp.layers.0.mlp.experts.7.w1.weight_packed": torch.ones(
                8, dtype=torch.uint8
            ),
            "mtp.layers.0.mlp.experts.7.w1.weight_scale": torch.ones(
                1, dtype=torch.uint8
            ),
        },
        "mtp_local_and_main.safetensors": {
            "model.layers.1.self_attn.o_proj.weight": torch.full((2, 2), 9.0),
            "mtp.fc.weight": torch.full((2, 4), 4.0),
            "mtp.layers.0.mlp.experts.0.w1.weight_packed": torch.full(
                (8,), 5, dtype=torch.uint8
            ),
            "mtp.layers.0.mlp.experts.7.w2.weight_packed": torch.full(
                (8,), 6, dtype=torch.uint8
            ),
        },
    }
    weight_map = {}
    for filename, tensors in shards.items():
        save_file(tensors, str(tmp_path / filename))
        weight_map.update(dict.fromkeys(tensors, filename))
    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))


def test_default_loader_skips_unused_shards_and_colocated_tensors(
    tmp_path, monkeypatch
):
    import os
    from types import SimpleNamespace

    import pytest
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader import (
        default_loader,
        ep_weight_filter,
        weight_utils,
    )
    from vllm.model_executor.models.qwen3_next_mtp import Qwen3NextMTP

    _write_indexed_mtp_checkpoint(tmp_path)

    monkeypatch.setattr(
        weight_utils, "should_skip_weight", weight_utils.should_skip_weight
    )
    monkeypatch.setattr(
        ep_weight_filter, "should_skip_weight", ep_weight_filter.should_skip_weight
    )
    monkeypatch.setattr(weight_utils, "_tpu_ep_filter_patch", False, raising=False)
    _restore_iterators(monkeypatch)
    patch_default_loader_ep_weight_filter()

    read_files = set()
    read_tensors = []
    real_safe_open = weight_utils.safe_open

    class _TrackingSafeOpen:
        def __init__(self, filename, *args, **kwargs):
            self._name = os.path.basename(filename)
            self._inner = real_safe_open(filename, *args, **kwargs)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def keys(self):
            return self._inner.keys()

        def get_tensor(self, name):
            read_files.add(self._name)
            read_tensors.append(name)
            return self._inner.get_tensor(name)

    monkeypatch.setattr(weight_utils, "safe_open", _TrackingSafeOpen)

    loader = object.__new__(default_loader.DefaultModelLoader)
    loader.load_config = LoadConfig(load_format="safetensors")
    loader.local_expert_ids = {0}
    loader._encoder_only_lm_prefixes = None

    # Emulate _load_mtp_draft_sharing_head wrapping is_unused_checkpoint_weight
    # when embed_tokens and lm_head are borrowed from the target model.
    base_is_unused = Qwen3NextMTP.is_unused_checkpoint_weight
    shared_keys = ("embed_tokens", "lm_head")
    dummy_model = SimpleNamespace(
        is_unused_checkpoint_weight=lambda name: (
            base_is_unused(dummy_model, name) or any(key in name for key in shared_keys)
        )
    )
    model_config = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        quantization=None,
    )

    yielded = dict(loader.get_all_weights(model_config, dummy_model))

    # Main, borrowed-head and remote-expert-only shards are never read.
    assert read_files == {"mtp_local_and_main.safetensors"}
    # Co-located main-model and remote expert tensors are skipped before get_tensor.
    assert set(read_tensors) == {
        "mtp.fc.weight",
        "mtp.layers.0.mlp.experts.0.w1.weight_packed",
    }
    assert set(yielded) == set(read_tensors)

    # A missing shard still fails, even one the draft does not read.
    (tmp_path / "main.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="main.safetensors"):
        list(loader.get_all_weights(model_config, dummy_model))


def _apply_patch_for_test(monkeypatch):
    """Applies the patch on vLLM's own functions and undoes it afterwards."""
    from vllm.model_executor.model_loader import ep_weight_filter, weight_utils

    for module in (weight_utils, ep_weight_filter):
        monkeypatch.setattr(module, "should_skip_weight", module.should_skip_weight)
    monkeypatch.setattr(weight_utils, "_tpu_ep_filter_patch", False, raising=False)
    _restore_iterators(monkeypatch)
    patch_default_loader_ep_weight_filter()


def _save_stacked_shard(tmp_path):
    """A shard with a stacked [experts, in, out] tensor between dense ones."""
    from safetensors.torch import save_file

    tensors = {
        "layers.1.attention.wo.weight": torch.arange(6.0).reshape(2, 3),
        "layers.1.feed_forward.up_proj": torch.arange(96.0).reshape(8, 4, 3),
        "layers.1.feed_forward.router_bias": torch.arange(8.0),
    }
    shard = str(tmp_path / "model-00001-of-00001.safetensors")
    save_file(tensors, shard)
    return shard, tensors


def _is_stacked(name: str) -> bool:
    return name.endswith(".feed_forward.up_proj")


def test_stacked_expert_tensor_is_read_by_local_rows(tmp_path, monkeypatch):
    """With a model that declares stacked expert tensors, an EP rank gets its
    rows of them and whole dense tensors, and prefetches exactly those bytes."""
    from vllm.model_executor.model_loader import weight_utils

    shard, tensors = _save_stacked_shard(tmp_path)
    _apply_patch_for_test(monkeypatch)
    monkeypatch.setattr(model_loader_patches, "_stacked_expert_predicate", _is_stacked)

    loaded = dict(
        weight_utils.safetensors_weights_iterator(
            [shard], False, "lazy", local_expert_ids={2, 3}
        )
    )

    assert set(loaded) == set(tensors)
    stacked = "layers.1.feed_forward.up_proj"
    torch.testing.assert_close(loaded[stacked], tensors[stacked][2:4], rtol=0, atol=0)
    for name in set(tensors) - {stacked}:
        torch.testing.assert_close(loaded[name], tensors[name], rtol=0, atol=0)

    base, header = _header(shard)
    lo, hi = header[stacked]["data_offsets"]
    row_bytes = (hi - lo) // 8
    rows = range(base + lo + 2 * row_bytes, base + lo + 4 * row_bytes)
    covered = set()
    for start, end in _local_tensor_ranges(shard, {2, 3}):
        covered.update(range(start, end))
    assert set(rows) <= covered
    assert not covered & (set(range(base + lo, base + hi)) - set(rows))
    for name in set(tensors) - {stacked}:
        start, end = (base + o for o in header[name]["data_offsets"])
        assert set(range(start, end)) <= covered
    with open(shard, "rb") as f:
        f.seek(rows.start)
        assert f.read(len(rows)) == tensors[stacked][2:4].numpy().tobytes()

    with pytest.raises(NotImplementedError, match="contiguous expert ids"):
        list(
            weight_utils.safetensors_weights_iterator(
                [shard], False, "lazy", local_expert_ids={0, 2}
            )
        )


def test_stacked_expert_tensor_is_whole_without_the_model_hook(tmp_path, monkeypatch):
    from vllm.model_executor.model_loader import weight_utils

    shard, tensors = _save_stacked_shard(tmp_path)
    _apply_patch_for_test(monkeypatch)
    monkeypatch.setattr(model_loader_patches, "_stacked_expert_predicate", None)

    loaded = dict(
        weight_utils.safetensors_weights_iterator(
            [shard], False, "lazy", local_expert_ids={2, 3}
        )
    )

    assert loaded["layers.1.feed_forward.up_proj"].shape == (8, 4, 3)


def test_loader_takes_the_stacked_expert_hook_from_the_model(monkeypatch):
    """`DefaultModelLoader.load_weights` exposes the loading model's
    `is_stacked_expert_weight` while it runs, and clears it afterwards."""
    from vllm.model_executor.model_loader import default_loader

    _apply_patch_for_test(monkeypatch)
    loader_cls = default_loader.DefaultModelLoader
    monkeypatch.setattr(loader_cls, "_init_ep_weight_filter", lambda *a: None)
    monkeypatch.setattr(
        loader_cls, "_init_mm_encoder_only_weight_filter", lambda *a: None
    )
    monkeypatch.setattr(loader_cls, "get_all_weights", lambda *a: iter(()))
    seen = []

    class _Model(torch.nn.Module):
        is_stacked_expert_weight = staticmethod(_is_stacked)

        def load_weights(self, weights):
            seen.append(model_loader_patches._stacked_expert_predicate)

    loader = loader_cls.__new__(loader_cls)
    loader.load_config = SimpleNamespace(safetensors_load_strategy=None)
    loader.counter_before_loading_weights = 0.0
    loader.enable_weights_track = None

    loader.load_weights(_Model(), SimpleNamespace(quantization=None))

    assert seen == [_is_stacked]
    assert model_loader_patches._stacked_expert_predicate is None


# ---------------------------------------------------------------------------
# Run:AI streamer stacked-expert row slicing
# ---------------------------------------------------------------------------


_ST_DTYPES = {
    "F32": (torch.float32, 4),
    "BF16": (torch.bfloat16, 2),
}


def _make_fake_runai_modules(captured):
    """Build fake ``runai_model_streamer`` modules backed by local files."""

    class FakeFileChunks:
        def __init__(self, req_id, path, offsets, sizes):
            self.id = req_id
            self.path = path
            self.offsets = offsets
            self.sizes = sizes

        @classmethod
        def contiguous(cls, req_id, path, start, sizes):
            offsets = []
            cur = start
            for sz in sizes:
                offsets.append(cur)
                cur += sz
            return cls(req_id, path, offsets, list(sizes))

    class FakeSafetensorMetadata:
        def __init__(self, name, safetensor_meta):
            self.name = name
            self.shape = list(safetensor_meta["shape"])
            self.dtype = safetensor_meta["dtype"]
            self.data_offsets = list(safetensor_meta["data_offsets"])
            lo, hi = self.data_offsets
            _, item_bytes = _ST_DTYPES[self.dtype]
            expected = math.prod(self.shape) * item_bytes
            if hi - lo != expected:
                raise ValueError(
                    f"{name}: span {hi - lo} != {expected} bytes for {self.shape}"
                )

        def get_storage_shape(self):
            return self.shape

        def get_item_count(self):
            return math.prod(self.shape)

        def get_torch_dtype(self):
            return _ST_DTYPES[self.dtype][0]

    class FakeSafetensorsMetadata:
        @staticmethod
        def from_files(fs, files, credentials):
            metas = []
            for path in files:
                base, header = _header(path)
                entries = sorted(
                    ((k, v) for k, v in header.items() if k != "__metadata__"),
                    key=lambda kv: kv[1]["data_offsets"][0],
                )
                tensors_metadata = [
                    FakeSafetensorMetadata(name, info) for name, info in entries
                ]
                read_sizes = [
                    info["data_offsets"][1] - info["data_offsets"][0]
                    for _, info in entries
                ]
                metas.append(
                    SimpleNamespace(
                        offset=base,
                        tensors_metadata=tensors_metadata,
                        read_sizes=read_sizes,
                    )
                )
            return metas

    def fake_create_torch_tensor(buffer, tensor_meta):
        dtype = tensor_meta.get_torch_dtype()
        expected = tensor_meta.get_item_count() * dtype.itemsize
        assert len(buffer) == expected
        return torch.frombuffer(bytearray(buffer), dtype=dtype).reshape(
            tensor_meta.get_storage_shape()
        )

    class FakeStreamer:
        def __init__(self):
            self.file_streamer = self
            self._chunks = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def stream_files(self, requests, credentials, device, is_distributed):
            captured["requests"] = requests
            chunks = []
            for req in requests:
                with open(req.path, "rb") as f:
                    for idx, (off, sz) in enumerate(zip(req.offsets, req.sizes)):
                        f.seek(off)
                        buf = f.read(sz)
                        assert len(buf) == sz
                        chunks.append((req.id, idx, buf))
            self._chunks = chunks

        def get_chunks(self):
            return iter(self._chunks)

    root = ModuleType("runai_model_streamer")
    root.__path__ = []
    file_streamer_mod = ModuleType("runai_model_streamer.file_streamer")
    file_streamer_mod.FileChunks = FakeFileChunks
    st_pkg = ModuleType("runai_model_streamer.safetensors_streamer")
    st_pkg.__path__ = []
    st_streamer_mod = ModuleType(
        "runai_model_streamer.safetensors_streamer.safetensors_streamer"
    )
    st_streamer_mod.SafetensorsStreamer = FakeStreamer
    sp_mod = ModuleType("runai_model_streamer.safetensors_streamer.safetensors_pytorch")
    sp_mod.SafetensorMetadata = FakeSafetensorMetadata
    sp_mod.SafetensorsMetadata = FakeSafetensorsMetadata
    sp_mod.create_torch_tensor = fake_create_torch_tensor

    return {
        "runai_model_streamer": root,
        "runai_model_streamer.file_streamer": file_streamer_mod,
        "runai_model_streamer.safetensors_streamer": st_pkg,
        "runai_model_streamer.safetensors_streamer.safetensors_streamer": (
            st_streamer_mod
        ),
        "runai_model_streamer.safetensors_streamer.safetensors_pytorch": sp_mod,
    }


def _save_ordered_stacked_shard(tmp_path):
    """Save a shard whose file byte order is dense -> stacked -> dense."""
    from safetensors.torch import save_file

    # Same dtype for all three tensors so safetensors keeps alphabetical order
    # and the stacked tensor sits strictly between the two dense weights.
    tensors = {
        "a_dense.weight": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3),
        "b_stacked.feed_forward.up_proj": torch.arange(
            96, dtype=torch.bfloat16
        ).reshape(8, 4, 3),
        "c_dense.router_bias": torch.arange(8, dtype=torch.bfloat16),
    }
    shard = str(tmp_path / "model-00001-of-00001.safetensors")
    save_file(tensors, shard)
    return shard, tensors


def _make_stacked_model(has_hook: bool = True) -> torch.nn.Module:
    class _Model(torch.nn.Module):
        pass

    model = _Model()
    if has_hook:
        model.is_stacked_expert_weight = _is_stacked  # type: ignore[attr-defined]
    return model


def _install_fake_runai(monkeypatch, captured):
    for mod_name, mod in _make_fake_runai_modules(captured).items():
        monkeypatch.setitem(sys.modules, mod_name, mod)
    monkeypatch.setattr(model_loader_patches.envs, "TPU_SHARDED_LOAD_SYNC_EVERY", 0)


@pytest.mark.parametrize(
    ("expert_ids", "expected_run_count"),
    [
        ({0, 1}, 2),  # start == 0 coalesces with a_dense; flushes before tail
        ({2, 3}, 3),  # middle slice sits in its own contiguous range
        ({6, 7}, 2),  # stop == n_experts coalesces with c_dense
        (set(range(8)), 1),  # all experts keep the whole file in one run
    ],
)
def test_runai_iterator_slices_stacked_expert_rows(
    tmp_path, monkeypatch, expert_ids, expected_run_count
):
    shard, tensors = _save_ordered_stacked_shard(tmp_path)
    base, header = _header(shard)
    stacked = "b_stacked.feed_forward.up_proj"
    lo, hi = header[stacked]["data_offsets"]
    row_bytes = (hi - lo) // 8
    start, stop = min(expert_ids), max(expert_ids) + 1

    captured = {}
    _install_fake_runai(monkeypatch, captured)
    loaded = dict(
        _sharded_runai_weights_iterator(
            [shard],
            local_expert_ids=expert_ids,
            use_tqdm_on_load=False,
            model=_make_stacked_model(),
        )
    )

    requests = captured["requests"]
    assert len(requests) == expected_run_count
    fetched = set()
    for req in requests:
        for off, sz in zip(req.offsets, req.sizes):
            fetched.update(range(off, off + sz))
    kept_stacked = set(
        range(base + lo + start * row_bytes, base + lo + stop * row_bytes)
    )
    skipped_stacked = set(range(base + lo, base + hi)) - kept_stacked
    assert kept_stacked <= fetched
    assert not (fetched & skipped_stacked)

    assert set(loaded) == set(tensors)
    torch.testing.assert_close(
        loaded[stacked], tensors[stacked][start:stop], rtol=0, atol=0
    )
    torch.testing.assert_close(
        loaded["a_dense.weight"], tensors["a_dense.weight"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        loaded["c_dense.router_bias"], tensors["c_dense.router_bias"], rtol=0, atol=0
    )


def test_runai_iterator_stacked_edge_cases(tmp_path, monkeypatch):
    shard, _ = _save_ordered_stacked_shard(tmp_path)
    stacked = "b_stacked.feed_forward.up_proj"
    model = _make_stacked_model()

    # Without the model hook, the stacked tensor loads whole.
    captured = {}
    _install_fake_runai(monkeypatch, captured)
    loaded = dict(
        _sharded_runai_weights_iterator(
            [shard],
            local_expert_ids={2, 3},
            use_tqdm_on_load=False,
            model=_make_stacked_model(has_hook=False),
        )
    )
    assert loaded[stacked].shape == (8, 4, 3)

    # Non-contiguous expert IDs fail fast.
    with pytest.raises(NotImplementedError, match="contiguous expert ids"):
        list(
            _sharded_runai_weights_iterator(
                [shard],
                local_expert_ids={0, 2},
                use_tqdm_on_load=False,
                model=model,
            )
        )

    # Out-of-bounds expert ids fail fast.
    with pytest.raises(ValueError, match="leading dimension"):
        list(
            _sharded_runai_weights_iterator(
                [shard],
                local_expert_ids={7, 8},
                use_tqdm_on_load=False,
                model=model,
            )
        )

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
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.dspark import DSparkProposer


class _FakeHFConfig:
    """to_dict() reflects attribute writes, like a transformers config."""

    def __init__(self, d):
        self._d = dict(d)

    def to_dict(self):
        out = dict(self._d)
        if hasattr(self, "dflash_config"):
            out["dflash_config"] = self.dflash_config
        return out


def _make_proposer(hf_dict, num_speculative_tokens=4, **spec_fields):
    # The vLLM 0.29 drafting fields at their defaults; tests override them.
    fields = dict(
        draft_sample_method="greedy",
        enable_adaptive_verification=False,
        dspark_draft_topk=None,
    )
    fields.update(spec_fields)
    speculative_config = SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens,
        draft_tensor_parallel_size=1,
        draft_model_config=SimpleNamespace(hf_config=_FakeHFConfig(hf_dict)),
        **fields,
    )
    vllm_config = SimpleNamespace(
        speculative_config=speculative_config,
        model_config=SimpleNamespace(max_model_len=2048),
        compilation_config=SimpleNamespace(
            static_forward_context={
                "model.layers.0.self_attn": mock.MagicMock(),
            },
            fast_moe_cold_start=False,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=1,
            is_moe_model=False,
            use_sequence_parallel_moe=False,
        ),
    )
    runner = mock.MagicMock()
    runner.device = torch.device("cpu")
    return DSparkProposer(runner=runner, vllm_config=vllm_config)


_LAYER_IDS = {"dspark_target_layer_ids": [1, 15, 30]}


def test_noise_resolution_and_dense_block():
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "dspark_block_size": 4,
            **_LAYER_IDS,
        }
    )
    assert p.mask_token_id == 7
    assert p.sample_from_anchor
    assert p._query_block_size(4) == 4
    # propose() sizes the query block via this property, so the dense
    # override must reach it (K slots, not DFlash's 1 + K).
    assert p.block_size == 4


def test_bonus_anchor_keeps_dflash_layout():
    p = _make_proposer(
        {
            "mask_token_id": 5,
            "sample_from_anchor": False,
            **_LAYER_IDS,
        }
    )
    assert not p.sample_from_anchor
    assert p._query_block_size(4) == 5
    assert p.block_size == 5


@pytest.mark.parametrize(
    "field,value",
    [
        ("draft_sample_method", "probabilistic"),
        ("dspark_draft_topk", 8),
    ],
)
def test_warns_on_unsupported_drafting_options(field, value):
    with mock.patch("vllm_torchtpu.spec_decode.dspark.logger") as log:
        p = _make_proposer(
            {
                "dspark_noise_token_id": 7,
                "dspark_block_size": 4,
                **_LAYER_IDS,
            },
            **{field: value},
        )
    # Drafting falls back to greedy over the fixed K-token block.
    assert p.block_size == 4
    log.warning.assert_called_once()
    assert "does not support" in log.warning.call_args.args[0]


@pytest.mark.parametrize(
    "sample_from_anchor,trained_block,K,query_block",
    [
        (True, 5, 6, 6),  # DeepSeek-V4-Pro-0813 served at K=6
        (True, 7, 4, 4),
        (False, 7, 4, 5),  # bonus-anchor layout keeps 1 + K
    ],
)
def test_k_need_not_match_checkpoint_block(
    sample_from_anchor, trained_block, K, query_block
):
    # The query block follows K whatever block the checkpoint was trained
    # at; the mismatch is allowed but warned about.
    hf = {
        "dspark_noise_token_id": 7,
        "dspark_block_size": trained_block,
        "sample_from_anchor": sample_from_anchor,
        **_LAYER_IDS,
    }
    with mock.patch("vllm_torchtpu.spec_decode.dspark.logger") as log:
        p = _make_proposer(hf, num_speculative_tokens=K)
    assert p.block_size == query_block
    log.warning.assert_called_once()
    assert "trained with block size" in log.warning.call_args.args[0]


@pytest.mark.parametrize(
    "block_key,sample_from_anchor,trained_block,K",
    [
        ("dspark_block_size", True, 4, 4),
        # Speculators-format checkpoints count the bonus anchor in block_size
        # and draft block_size - 1 tokens (e.g. dspark_qwen3_8b_block7, K=6).
        ("block_size", False, 7, 6),
    ],
)
def test_matching_checkpoint_block_does_not_warn(
    block_key, sample_from_anchor, trained_block, K
):
    hf = {
        "dspark_noise_token_id": 7,
        block_key: trained_block,
        "sample_from_anchor": sample_from_anchor,
        **_LAYER_IDS,
    }
    with mock.patch("vllm_torchtpu.spec_decode.dspark.logger") as log:
        _make_proposer(hf, num_speculative_tokens=K)
    log.warning.assert_not_called()


def test_missing_noise_token():
    with pytest.raises(ValueError, match="noise/mask token"):
        _make_proposer({})


def test_missing_target_layer_ids():
    with pytest.raises(ValueError, match="target layer ids"):
        _make_proposer({"dspark_noise_token_id": 7})


def test_target_layer_id_resolution_chain():
    # Aux ids (target + 1) take precedence and are shifted back down.
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "eagle_aux_hidden_state_layer_ids": [2, 16, 31],
            "dspark_target_layer_ids": [9, 9, 9],
        }
    )
    assert p.dflash_config["target_layer_ids"] == [1, 15, 30]

    # Dense-checkpoint spelling.
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "target_layer_ids": [3, 7],
        }
    )
    assert p.dflash_config["target_layer_ids"] == [3, 7]

    # An explicit dflash_config wins unchanged.
    p = _make_proposer(
        {
            "dspark_noise_token_id": 7,
            "dflash_config": {"target_layer_ids": [4, 8]},
            "dspark_target_layer_ids": [9, 9],
        }
    )
    assert p.dflash_config["target_layer_ids"] == [4, 8]


def test_no_forced_embedding_sharing():
    # A reduced-vocab DSpark draft owns its lm_head; load_model must honor
    # has_own_embed_tokens / has_own_lm_head instead of force-sharing.
    p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    assert p._force_share_target_embeddings is False


class _FakeBackbone:
    def __init__(self, confidence_head: bool):
        self.confidence_head = object() if confidence_head else None

    def __call__(self, input_ids, positions):
        rows = torch.arange(input_ids.shape[0], dtype=torch.float32)
        return torch.stack([rows, torch.zeros_like(rows)], dim=1)


class _FakeDraft:
    """A DSpark draft whose outputs name their inputs: hidden row t holds t,
    row t drafts token t + 1, and a confidence is 100 * row + previous token."""

    has_own_lm_head = False
    has_own_embed_tokens = False

    def __init__(self, vocab=16, confidence_head=True):
        self.vocab = vocab
        self.model = _FakeBackbone(confidence_head)

    def compute_draft_logits(self, hidden):
        rows = hidden[:, 0].long()
        return torch.nn.functional.one_hot((rows + 1) % self.vocab, self.vocab).float()

    def markov_embed(self, token_ids):
        return token_ids.float().unsqueeze(1)

    def markov_bias(self, markov_embed):
        return torch.zeros(markov_embed.shape[0], self.vocab)

    def map_draft_to_target(self, draft_ids):
        return draft_ids

    def compute_confidence(self, head_hidden, markov_embed):
        return 100 * head_hidden[:, 0] + markov_embed[:, 0]


@pytest.mark.parametrize(
    "enabled,confidence_head,uses_head,warns",
    [
        (True, True, True, False),
        (True, False, False, True),
        (False, True, False, False),
    ],
)
def test_adaptive_verification_needs_a_confidence_head(
    monkeypatch, enabled, confidence_head, uses_head, warns
):
    with mock.patch("vllm_torchtpu.spec_decode.dspark.logger") as log:
        p = _make_proposer(
            {"dspark_noise_token_id": 7, **_LAYER_IDS},
            enable_adaptive_verification=enabled,
        )
        draft = _FakeDraft(confidence_head=confidence_head)
        monkeypatch.setattr(
            DFlashProposer,
            "load_model",
            lambda self, target_model: setattr(self, "draft_model", draft),
        )
        p.load_model(None)
    assert p.use_confidence_head is uses_head
    assert log.warning.called is warns


def test_draft_step_scores_each_slot_from_its_hidden_and_previous_token():
    p = _make_proposer(
        {"dspark_noise_token_id": 7, **_LAYER_IDS},
        num_speculative_tokens=3,
    )
    p.draft_model = _FakeDraft()
    forward = DSparkProposer._dflash_forward_and_sample.__wrapped__
    # Two requests of 3 dense slots: anchors 5 and 9, noise 7.
    input_ids = torch.tensor([5, 7, 7, 9, 7, 7])
    positions = torch.zeros(6, dtype=torch.int32)

    _, hidden = forward(p, input_ids, positions, 3)
    assert hidden.shape == (6, 2), "without the head the hidden states pass through"

    p.use_confidence_head = True
    drafts, confidence = forward(p, input_ids, positions, 3)
    assert drafts.tolist() == [[1, 2, 3], [4, 5, 6]]
    # Slot 0 follows the anchor, each later slot the token drafted before it.
    assert confidence.tolist() == [[5, 101, 202], [309, 404, 505]]


def test_proposal_confidences_are_taken_once():
    p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    p.use_confidence_head = True
    first, second = torch.ones(8, 4), torch.zeros(4, 4)
    p._observe_draft_aux(first, 0, SimpleNamespace(start_index=2, num_reqs=3))
    p._observe_draft_aux(second, 1, SimpleNamespace(start_index=5, num_reqs=1))
    taken = p.take_draft_confidences()
    assert taken is not None
    assert taken.chunks == [first, second]
    assert taken.spans == [(2, 3), (5, 1)]
    assert p.take_draft_confidences() is None


def test_a_new_proposal_replaces_untaken_confidences():
    p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    p.use_confidence_head = True
    p._observe_draft_aux(
        torch.ones(8, 4), 0, SimpleNamespace(start_index=0, num_reqs=8)
    )
    p._observe_draft_aux(
        torch.zeros(4, 4), 0, SimpleNamespace(start_index=1, num_reqs=2)
    )
    taken = p.take_draft_confidences()
    assert taken is not None
    assert taken.spans == [(1, 2)]


def test_draft_aux_is_dropped_without_the_confidence_head():
    p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    p._observe_draft_aux(
        torch.ones(8, 4), 0, SimpleNamespace(start_index=0, num_reqs=8)
    )
    assert p.take_draft_confidences() is None


@pytest.mark.parametrize(
    "sample_from_anchor,K,draft_block", [(True, 3, 8), (False, 3, 8)]
)
def test_draft_block_size_override_runs_trained_block_and_slices_k(
    monkeypatch, sample_from_anchor, K, draft_block
):
    from vllm_torchtpu import envs

    class _BlockDependentBackbone:
        confidence_head = object()

        def __call__(self, input_ids, positions):
            # Depend on the per-request query block length so shrinking the
            # forward below draft_block changes slot outputs.
            rows = torch.arange(input_ids.shape[0], dtype=torch.float32)
            block_tag = float(input_ids.shape[0] // 2)
            return torch.stack([rows + block_tag, torch.zeros_like(rows)], dim=1)

    class _BlockDependentDraft(_FakeDraft):
        def __init__(self):
            super().__init__(vocab=32, confidence_head=True)
            self.model = _BlockDependentBackbone()

    hf = {
        "dspark_noise_token_id": 7,
        "block_size": draft_block,
        "sample_from_anchor": sample_from_anchor,
        **_LAYER_IDS,
    }
    full_k = draft_block if sample_from_anchor else draft_block - 1
    p_full = _make_proposer(hf, num_speculative_tokens=full_k)
    p_full.draft_model = _BlockDependentDraft()
    p_full.use_confidence_head = True

    monkeypatch.setattr(envs, "VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE", draft_block)
    with mock.patch("vllm_torchtpu.spec_decode.dspark.logger") as log:
        p_k = _make_proposer(hf, num_speculative_tokens=K)
    assert p_k.block_size == draft_block
    log.warning.assert_not_called()
    p_k.draft_model = _BlockDependentDraft()
    p_k.use_confidence_head = True

    forward = DSparkProposer._dflash_forward_and_sample.__wrapped__
    input_ids = torch.full((2 * draft_block,), 7, dtype=torch.int32)
    input_ids[0], input_ids[draft_block] = 5, 9
    positions = torch.zeros(2 * draft_block, dtype=torch.int32)

    drafts_full, conf_full = forward(p_full, input_ids, positions, p_full.block_size)
    drafts_k, conf_k = forward(p_k, input_ids, positions, p_k.block_size)
    assert drafts_k.shape == (2, K)
    assert conf_k.shape == (2, K)
    assert torch.equal(drafts_k, drafts_full[:, :K])
    assert torch.equal(conf_k, conf_full[:, :K])


def test_draft_block_size_override_rejects_smaller_than_k(monkeypatch):
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE", 2)
    with pytest.raises(ValueError, match="VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE"):
        _make_proposer(
            {"dspark_noise_token_id": 7, "block_size": 8, **_LAYER_IDS},
            num_speculative_tokens=3,
        )


def test_num_lookahead_tokens_honors_dspark_draft_block_size(monkeypatch):
    from vllm.config import DeviceConfig, VllmConfig

    from vllm_torchtpu import _patch_vllm_tpu_runner_validation, envs

    _patch_vllm_tpu_runner_validation()
    cfg = VllmConfig(device_config=DeviceConfig("cpu"))
    cfg.device_config.device_type = "tpu"
    cfg.speculative_config = SimpleNamespace(
        method="dspark",
        speculator_config=SimpleNamespace(num_lookahead_tokens=3),
    )
    assert cfg.num_lookahead_tokens == 3
    monkeypatch.setattr(envs, "VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE", 8)
    assert cfg.num_lookahead_tokens == 8
    cfg.device_config.device_type = "cpu"
    assert cfg.num_lookahead_tokens == 3


def test_pack_f32_idx_i64_monotonic_and_tie_breaks_lowest_id():
    """Signed int64 bit-packing preserves IEEE-754 float32 ordering (including
    +-inf, subnormals, and -0.0 == +0.0) and breaks ties to lowest token id."""
    from vllm_torchtpu.spec_decode.dspark import _pack_f32_idx_i64, _unpack_idx_i64

    ordered_vals = [
        float("-inf"),
        -1e30,
        -100.5,
        -1.0,
        -1e-38,
        -1e-42,
        0.0,
        1e-42,
        1e-38,
        1.0,
        100.5,
        1e30,
        float("inf"),
    ]
    t = torch.tensor(ordered_vals, dtype=torch.float32)
    packed = _pack_f32_idx_i64(t, torch.full_like(t, 42, dtype=torch.int64))
    assert all(
        int(packed[i]) < int(packed[i + 1]) for i in range(len(ordered_vals) - 1)
    )
    assert _unpack_idx_i64(packed).tolist() == [42] * len(ordered_vals)

    p_zero = _pack_f32_idx_i64(
        torch.tensor([-0.0, +0.0], dtype=torch.float32),
        torch.tensor([7, 99], dtype=torch.int64),
    )
    assert int(_unpack_idx_i64(p_zero.max())) == 7
    p_zero_rev = _pack_f32_idx_i64(
        torch.tensor([+0.0, -0.0], dtype=torch.float32),
        torch.tensor([99, 7], dtype=torch.int64),
    )
    assert int(_unpack_idx_i64(p_zero_rev.max())) == 7

    big_idxs = torch.tensor(
        [0, 262143, (1 << 24) + 5, (1 << 31) + 7, (1 << 32) - 1], dtype=torch.int64
    )
    p_big = _pack_f32_idx_i64(
        torch.full((len(big_idxs),), -3.25, dtype=torch.float32), big_idxs
    )
    assert _unpack_idx_i64(p_big).tolist() == big_idxs.tolist()
    assert all(int(p_big[i]) > int(p_big[i + 1]) for i in range(len(big_idxs) - 1))


@pytest.mark.parametrize("mode", ["all_gather", "all_reduce_max", "all_reduce_sum"])
def test_markov_collective_modes_exact_ties_and_neg_inf(monkeypatch, mode: str):
    """All three TP Markov argmax collective modes match full-vocab argmax on
    ties, negative values, -0.0/+0.0, and -inf."""
    from vllm_torchtpu.spec_decode import dspark as dspark_mod

    tp_size = 4
    rank_vals = torch.tensor(
        [
            [2.0, -2.5, -0.0, float("-inf"), float("-inf")],
            [5.0, -2.5, -1.0, float("-inf"), float("-inf")],
            [4.9, -2.5, +0.0, float("-inf"), -1.0],
            [5.0, -2.5, -3.0, float("-inf"), float("-inf")],
        ],
        dtype=torch.float32,
    )
    rank_idxs = torch.tensor(
        [
            [5, 0, 12, 3, 1],
            [35, 32, 40, 33, 34],
            [70, 64, 71, 65, 77],
            [99, 96, 98, 97, 100],
        ],
        dtype=torch.int64,
    )
    expected = [35, 0, 12, 3, 77]

    proposers = []
    for r in range(tp_size):
        p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
        p._markov_tp_size = tp_size
        p._markov_collective = mode
        if mode == "all_reduce_sum":
            m = torch.zeros((1, tp_size, 1), dtype=torch.bool)
            m[0, r, 0] = True
            p._markov_rank_mask = m
        proposers.append(p)

    if mode == "all_gather":
        gathered = torch.cat(
            [
                torch.stack([rank_vals[r], rank_idxs[r].float()], dim=-1)
                for r in range(tp_size)
            ],
            dim=-1,
        )
        monkeypatch.setattr(
            dspark_mod, "tensor_model_parallel_all_gather", lambda _t, dim=-1: gathered
        )
    elif mode == "all_reduce_max":
        packed_all = torch.stack(
            [
                dspark_mod._pack_f32_idx_i64(rank_vals[r], rank_idxs[r])
                for r in range(tp_size)
            ],
            dim=0,
        )
        reduced_max = packed_all.max(dim=0).values
        monkeypatch.setattr(
            dspark_mod, "_tp_all_reduce_max_i64", lambda _t: reduced_max
        )
    else:
        summed = torch.stack(
            [
                torch.where(
                    proposers[r]._markov_rank_mask,
                    torch.stack([rank_vals[r], rank_idxs[r].float()], dim=-1).unsqueeze(
                        1
                    ),
                    0.0,
                )
                for r in range(tp_size)
            ],
            dim=0,
        ).sum(dim=0)
        assert not torch.isnan(summed).any()
        monkeypatch.setattr(
            dspark_mod, "tensor_model_parallel_all_reduce", lambda _t: summed
        )

    for r, p in enumerate(proposers):
        out = p._gather_tp_argmax(rank_vals[r], rank_idxs[r])
        assert out.tolist() == expected


class _ToyFullDraft(torch.nn.Module):
    has_own_lm_head = False
    has_own_embed_tokens = False

    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        markov_rank: int,
        tp_rank: int,
        tp_size: int,
        org_vocab_size: int,
        logit_scale: float,
        weights: dict[str, torch.Tensor],
    ):
        super().__init__()
        import torch.nn.functional as F

        self._F = F
        self.weights = weights
        self.logit_scale = logit_scale
        self.shard_size = vocab_size // tp_size
        self.start = tp_rank * self.shard_size
        self.end = min(self.start + self.shard_size, org_vocab_size)
        self.lm_head = SimpleNamespace(
            tp_size=tp_size,
            tp_rank=tp_rank,
            num_embeddings_per_partition=self.shard_size,
            shard_indices=SimpleNamespace(
                org_vocab_start_index=self.start,
                org_vocab_end_index=self.end,
                num_added_elements=0,
            ),
        )
        self.logits_processor = SimpleNamespace(
            soft_cap=None,
            scale=logit_scale,
            logits_as_input=False,
            org_vocab_size=org_vocab_size,
            head_dtype=None,
        )
        markov_w2 = SimpleNamespace(
            tp_size=1,
            bias=None,
            quant_method=None,
            weight=weights["markov_w2"],
        )
        self.model = self._ModelWrapper(
            markov_head=SimpleNamespace(markov_w2=markov_w2),
            confidence_head=object(),
            hidden_out=weights["hidden_out"],
        )

    class _ModelWrapper:
        def __init__(self, *, markov_head, confidence_head, hidden_out):
            self.markov_head = markov_head
            self.confidence_head = confidence_head
            self._hidden_out = hidden_out

        def __call__(self, input_ids, positions):
            return self._hidden_out

    def compute_draft_logits_local(self, hidden):
        w_local = self.weights["lm_head"][self.start : self.start + self.shard_size]
        out = self._F.linear(hidden, w_local)
        if self.logit_scale != 1.0:
            out = out * self.logit_scale
        return out

    def compute_draft_logits(self, hidden):
        w_full = self.weights["lm_head"][: self.logits_processor.org_vocab_size]
        out = self._F.linear(hidden, w_full)
        if self.logit_scale != 1.0:
            out = out * self.logit_scale
        return out

    def markov_embed(self, prev_ids):
        return self.weights["markov_w1"][prev_ids]

    def markov_bias(self, markov_embed):
        out = self._F.linear(markov_embed, self.weights["markov_w2"])
        if self.logit_scale != 1.0:
            out = out * self.logit_scale
        return out

    def map_draft_to_target(self, draft_ids):
        return draft_ids

    def compute_confidence(self, head_hidden, markov_embed):
        x = torch.cat([head_hidden, markov_embed], dim=-1)
        return self._F.linear(
            x, self.weights["conf_w"], self.weights["conf_b"]
        ).squeeze(-1)


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("mode", ["all_gather", "all_reduce_max", "all_reduce_sum"])
@pytest.mark.parametrize("draft_block_override", [None, 8])
def test_sharded_markov_argmax_exact_parity_with_full_vocab(
    monkeypatch, tp_size: int, mode: str, draft_block_override: int | None
):
    """Sharded Markov argmax matches full-vocab greedy Markov bit-for-bit across
    collectives, padded vocab, confidence head, and VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.spec_decode import dspark as dspark_mod

    g = torch.Generator().manual_seed(123 + tp_size)
    batch_reqs = 3
    K = 4
    block_size = draft_block_override or K
    hidden_size = 32
    markov_rank = 16
    vocab_size = 128
    org_vocab_size = 120

    weights = {
        "lm_head": torch.randn(
            vocab_size, hidden_size, dtype=torch.bfloat16, generator=g
        ),
        "markov_w1": torch.randn(
            org_vocab_size, markov_rank, dtype=torch.bfloat16, generator=g
        ),
        "markov_w2": torch.randn(
            org_vocab_size, markov_rank, dtype=torch.bfloat16, generator=g
        ),
        "conf_w": torch.randn(
            1, hidden_size + markov_rank, dtype=torch.bfloat16, generator=g
        ),
        "conf_b": torch.randn(1, dtype=torch.bfloat16, generator=g),
        "hidden_out": torch.randn(
            batch_reqs * block_size, hidden_size, dtype=torch.bfloat16, generator=g
        ),
    }

    input_ids = torch.full((batch_reqs * block_size,), 4, dtype=torch.int64)
    input_ids[0::block_size] = torch.tensor([11, 42, 7])
    positions = torch.arange(batch_reqs * block_size, dtype=torch.int32)
    forward_fn = DSparkProposer._dflash_forward_and_sample.__wrapped__

    if draft_block_override is not None:
        monkeypatch.setattr(
            envs, "VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE", draft_block_override
        )

    def _make_tp_proposer(r: int):
        hf = {"dspark_noise_token_id": 7, **_LAYER_IDS}
        p = _make_proposer(
            hf, num_speculative_tokens=K, enable_adaptive_verification=True
        )
        p._draft_replicated = False
        p.draft_model = _ToyFullDraft(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            markov_rank=markov_rank,
            tp_rank=r,
            tp_size=tp_size,
            org_vocab_size=org_vocab_size,
            logit_scale=0.5,
            weights=weights,
        )
        p.use_confidence_head = True
        return p

    monkeypatch.setenv("TPU_DSPARK_SHARDED_MARKOV", "0")
    ref_p = _make_tp_proposer(0)
    ref_p._init_sharded_markov_argmax()
    assert ref_p._use_sharded_markov_argmax is False
    ref_tokens, ref_conf = forward_fn(ref_p, input_ids, positions, block_size)

    monkeypatch.setenv("TPU_DSPARK_SHARDED_MARKOV", "1")
    monkeypatch.setenv("TPU_DSPARK_MARKOV_COLLECTIVE", mode)
    proposers = []
    for r in range(tp_size):
        pr = _make_tp_proposer(r)
        pr._init_sharded_markov_argmax()
        assert pr._use_sharded_markov_argmax is True
        assert pr._markov_collective == mode
        proposers.append(pr)

    # Precompute rank-lockstep reduction outputs per step so each rank executes
    # its full forward_fn independently and verifies bit-exact parity.
    reduced_by_step: list[torch.Tensor] = []
    prev_ref = input_ids.view(batch_reqs, block_size)[:, 0]
    local_logits_per_rank = []
    for pr in proposers:
        ll = pr.draft_model.compute_draft_logits_local(weights["hidden_out"])
        ll = ll[..., : pr._markov_vocab_valid_len]
        local_logits_per_rank.append(ll.view(batch_reqs, block_size, -1))
    for step_i in range(K):
        lvs, gis = [], []
        for r, pr in enumerate(proposers):
            me = pr.draft_model.markov_embed(prev_ref)
            lb = torch.matmul(me, pr._local_markov_w2_weight_t) * pr._markov_logit_scale
            lv, li = (local_logits_per_rank[r][:, step_i] + lb).max(dim=-1)
            lvs.append(lv)
            gis.append(li.to(torch.int64) + pr._markov_vocab_start)
        if mode == "all_gather":
            red = torch.cat(
                [
                    torch.stack([lvs[r].float(), gis[r].float()], dim=-1)
                    for r in range(tp_size)
                ],
                dim=-1,
            )
            g3 = red.view(batch_reqs, tp_size, 2)
            prev_ref = (
                g3[:, :, 1]
                .gather(dim=-1, index=g3[:, :, 0].argmax(dim=-1, keepdim=True))
                .squeeze(-1)
                .to(torch.int64)
            )
        elif mode == "all_reduce_max":
            red = (
                torch.stack(
                    [
                        dspark_mod._pack_f32_idx_i64(lvs[r], gis[r])
                        for r in range(tp_size)
                    ],
                    dim=0,
                )
                .max(dim=0)
                .values
            )
            prev_ref = dspark_mod._unpack_idx_i64(red)
        else:
            red = torch.stack(
                [
                    torch.where(
                        proposers[r]._markov_rank_mask,
                        torch.stack([lvs[r].float(), gis[r].float()], dim=-1).unsqueeze(
                            1
                        ),
                        0.0,
                    )
                    for r in range(tp_size)
                ],
                dim=0,
            ).sum(dim=0)
            prev_ref = (
                red[:, :, 1]
                .gather(dim=-1, index=red[:, :, 0].argmax(dim=-1, keepdim=True))
                .squeeze(-1)
                .to(torch.int64)
            )
        reduced_by_step.append(red)

    for r, pr in enumerate(proposers):
        it = iter(reduced_by_step)
        monkeypatch.setattr(
            dspark_mod,
            "tensor_model_parallel_all_gather",
            lambda _t, dim=-1, _it=it: next(_it),
        )
        monkeypatch.setattr(
            dspark_mod, "_tp_all_reduce_max_i64", lambda _t, _it=it: next(_it)
        )
        monkeypatch.setattr(
            dspark_mod, "tensor_model_parallel_all_reduce", lambda _t, _it=it: next(_it)
        )
        toks, conf = forward_fn(pr, input_ids, positions, block_size)
        assert toks.shape == (batch_reqs, K)
        assert conf.shape == (batch_reqs, K)
        assert torch.equal(toks, ref_tokens), f"rank {r}: {toks} != {ref_tokens}"
        torch.testing.assert_close(conf, ref_conf, atol=0.0, rtol=0.0)


def test_markov_collective_invalid_env_raises(monkeypatch):
    p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    p._draft_replicated = False
    p.draft_model = _ToyFullDraft(
        hidden_size=16,
        vocab_size=32,
        markov_rank=8,
        tp_rank=0,
        tp_size=2,
        org_vocab_size=32,
        logit_scale=1.0,
        weights={
            "lm_head": torch.zeros(32, 16),
            "markov_w1": torch.zeros(32, 8),
            "markov_w2": torch.zeros(32, 8),
            "conf_w": torch.zeros(1, 24),
            "conf_b": torch.zeros(1),
            "hidden_out": torch.zeros(4, 16),
        },
    )
    monkeypatch.setenv("TPU_DSPARK_MARKOV_COLLECTIVE", "invalid_mode")
    with pytest.raises(ValueError, match="TPU_DSPARK_MARKOV_COLLECTIVE"):
        p._init_sharded_markov_argmax()


def test_sharded_markov_uniform_rank_disable_on_overflow_or_tail_padding(monkeypatch):
    """Rank-independent bounds disable sharded Markov uniformly across all TP
    ranks when w2_weight is smaller than org_vocab_size or upper shards fall
    entirely into vocab padding (preventing rank divergence / TP deadlock)."""
    monkeypatch.setenv("TPU_DSPARK_SHARDED_MARKOV", "1")
    monkeypatch.setenv("TPU_DSPARK_MARKOV_COLLECTIVE", "all_gather")
    tp_size = 4

    for vocab_size, org_vocab_size, w2_rows in [
        (128, 128, 96),  # w2 smaller than org_vocab_size (rank 0 used to pass!)
        (128, 90, 128),  # tail rank (start=96) falls entirely in padding
    ]:
        weights = {
            "lm_head": torch.zeros(vocab_size, 16),
            "markov_w1": torch.zeros(org_vocab_size, 8),
            "markov_w2": torch.zeros(w2_rows, 8),
            "conf_w": torch.zeros(1, 24),
            "conf_b": torch.zeros(1),
            "hidden_out": torch.zeros(4, 16),
        }
        enabled_by_rank = []
        for r in range(tp_size):
            p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
            p._draft_replicated = False
            p.draft_model = _ToyFullDraft(
                hidden_size=16,
                vocab_size=vocab_size,
                markov_rank=8,
                tp_rank=r,
                tp_size=tp_size,
                org_vocab_size=org_vocab_size,
                logit_scale=1.0,
                weights=weights,
            )
            p._init_sharded_markov_argmax()
            enabled_by_rank.append(p._use_sharded_markov_argmax)
        assert enabled_by_rank == [False] * tp_size


def test_dspark_fused_ctx_and_draft_dispatches_markov_impl(monkeypatch):
    """On DSparkProposer, _tpu_fused_ctx_and_draft runs DSpark's Markov
    _forward_and_sample_impl (not DFlash's base argmax)."""
    p = _make_proposer({"dspark_noise_token_id": 7, **_LAYER_IDS})
    seen: list[str] = []
    monkeypatch.setattr(
        p,
        "_precompute_and_update_kv_cache_impl",
        lambda *_a, **_kw: seen.append("ctx_kv"),
    )
    monkeypatch.setattr(
        DSparkProposer,
        "_forward_and_sample_impl",
        lambda _self, ids, pos, bs: (
            seen.append("dspark_markov")
            or (torch.full((1, bs), 9, dtype=torch.int64), ids)
        ),
    )
    toks, _ = DSparkProposer._tpu_fused_ctx_and_draft.__wrapped__(
        p,
        torch.zeros(4, 8),
        torch.arange(4, dtype=torch.int32),
        (),
        torch.zeros(4, dtype=torch.int32),
        torch.arange(4, dtype=torch.int32),
        4,
        (),
    )
    assert seen == ["ctx_kv", "dspark_markov"]
    assert toks.tolist() == [[9, 9, 9, 9]]

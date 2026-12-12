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
from vllm.model_executor.models.utils import PPMissingLayer

from vllm_torchtpu.spec_decode import utils


def test_own_vocab_weights_are_kept_when_tp_layout_matches():
    target_embed = object()
    target_head = object()
    draft_embed = object()
    draft_head = object()
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=target_embed),
        lm_head=target_head,
    )
    draft = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=draft_embed),
        lm_head=draft_head,
        has_own_embed_tokens=True,
        has_own_lm_head=True,
    )

    utils.maybe_share_embeddings(draft, target, tp_layout_matches=True)
    utils.maybe_share_lm_head(
        draft, target, draft_replicated=False, tp_layout_matches=True
    )

    assert draft.model.embed_tokens is draft_embed
    assert draft.lm_head is draft_head


@pytest.mark.parametrize("has_own_embed_tokens", [None, True])
def test_draft_keeps_own_embed_when_target_embed_is_on_another_pp_stage(
    has_own_embed_tokens,
):
    # Only the first PP stage builds a DeepseekV2 target's embed_tokens.
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=PPMissingLayer()))
    draft_embed = object()
    draft = SimpleNamespace(model=SimpleNamespace(embed_tokens=draft_embed))
    if has_own_embed_tokens is not None:
        draft.has_own_embed_tokens = has_own_embed_tokens

    utils.maybe_share_embeddings(draft, target, tp_layout_matches=True)

    assert draft.model.embed_tokens is draft_embed


@pytest.mark.parametrize(
    ("draft_embed", "has_own_embed_tokens", "force_share"),
    [(None, None, False), (object(), None, True), (object(), False, False)],
    ids=["no-draft-embed", "force-share", "declares-no-own-embed"],
)
def test_draft_needing_target_embed_raises_when_it_is_on_another_pp_stage(
    draft_embed, has_own_embed_tokens, force_share
):
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=PPMissingLayer()))
    draft = SimpleNamespace(model=SimpleNamespace(embed_tokens=draft_embed))
    if has_own_embed_tokens is not None:
        draft.has_own_embed_tokens = has_own_embed_tokens

    with pytest.raises(RuntimeError, match="not on this pipeline stage"):
        utils.maybe_share_embeddings(
            draft, target, tp_layout_matches=True, force_share=force_share
        )


def test_handoff_seed_tokens_replaces_only_rows_with_a_published_send():
    from types import SimpleNamespace

    seed = torch.tensor([11, 22, 33], dtype=torch.int32)
    metadata = SimpleNamespace(
        reqs_to_send={
            "a": SimpleNamespace(next_prompt_token_id=7),
            "c": SimpleNamespace(next_prompt_token_id=None),
        }
    )
    out = utils.handoff_seed_tokens(seed, ["a", "b", "c"], metadata)
    assert out.tolist() == [7, 22, 33]
    assert seed.tolist() == [11, 22, 33]
    # No metadata, or no send with a token: the seed is returned as is.
    assert utils.handoff_seed_tokens(seed, ["a"], None) is seed
    assert (
        utils.handoff_seed_tokens(
            seed, ["b"], SimpleNamespace(reqs_to_send={"a": object()})
        )
        is seed
    )


class _SharedHeadLayer(torch.nn.Module):
    def __init__(self, hidden: int, vocab: int):
        super().__init__()
        self.shared_head = torch.nn.Module()
        self.shared_head.head = torch.nn.Linear(hidden, vocab, bias=False)


def _make_mtp_draft(num_layers: int = 1, hidden: int = 2, vocab: int = 3):
    """A DeepSeek/GLM-5.2-shaped MTP draft: no top-level lm_head, one head per
    MTP layer at model.layers.<N>.shared_head.head, LogitsProcessor on the
    inner model."""
    layers = torch.nn.ModuleDict(
        {str(78 + i): _SharedHeadLayer(hidden, vocab) for i in range(num_layers)}
    )
    inner = torch.nn.Module()
    inner.layers = layers
    inner.logits_processor = SimpleNamespace(
        _gather_logits=lambda logits: logits.clone()
    )
    draft = torch.nn.Module()
    draft.model = inner
    return draft


def _make_target(hidden: int = 2, vocab: int = 3):
    return SimpleNamespace(lm_head=torch.nn.Linear(hidden, vocab, bias=False))


def test_mtp_shared_head_is_bound_to_target_lm_head():
    """G1: DeepSeekMTP keeps its head at model.layers.<N>.shared_head.head, so
    the plain lm_head attribute walk never reaches it."""
    draft = _make_mtp_draft(num_layers=2)
    target = _make_target()

    utils.maybe_share_lm_head(
        draft, target, draft_replicated=False, tp_layout_matches=True
    )

    heads = [sh.head for sh in utils.iter_mtp_shared_heads(draft)]
    assert len(heads) == 2
    assert all(h is target.lm_head for h in heads)
    # No dead top-level attribute is invented when shared heads were bound.
    assert not hasattr(draft, "lm_head")


def test_mtp_replicated_draft_overrides_inner_logits_processor():
    """G2: DeepSeekMTP's LogitsProcessor lives on the inner model, so the
    top-level getattr used to return None and skip the TP-gather override."""
    draft = _make_mtp_draft()
    target = _make_target()

    utils.maybe_share_lm_head(
        draft, target, draft_replicated=True, tp_layout_matches=True
    )

    logits = torch.randn(2, 3)
    assert draft.model.logits_processor._gather_logits(logits) is logits


def test_replicated_draft_without_logits_processor_raises():
    draft = _make_mtp_draft()
    del draft.model.logits_processor
    target = _make_target()

    with pytest.raises(RuntimeError, match="LogitsProcessor"):
        utils.maybe_share_lm_head(
            draft, target, draft_replicated=True, tp_layout_matches=True
        )


def test_top_level_lm_head_draft_is_unchanged():
    """Regression: eagle3 / Qwen3.5-MTP drafts have a top-level lm_head and no
    shared_head, so the shared-head walk must be a no-op for them."""
    draft = SimpleNamespace(
        model=SimpleNamespace(),
        lm_head=torch.nn.Linear(2, 3, bias=False),
        logits_processor=SimpleNamespace(_gather_logits=lambda logits: logits.clone()),
    )
    target = _make_target()

    utils.maybe_share_lm_head(
        draft, target, draft_replicated=True, tp_layout_matches=True
    )

    assert draft.lm_head is target.lm_head
    assert list(utils.iter_mtp_shared_heads(draft)) == []
    logits = torch.randn(2, 3)
    assert draft.logits_processor._gather_logits(logits) is logits


def test_fit_rows_returns_slices_or_pads_the_leading_dim():
    t = torch.arange(8, dtype=torch.int32).view(4, 2)
    assert utils.fit_rows(t, 4) is t
    assert torch.equal(utils.fit_rows(t, 2), t[:2])
    out = utils.fit_rows(t, 6, value=-1)
    assert out.dtype == torch.int32 and out.shape == (6, 2)
    assert torch.equal(out[:4], t) and out[4:].eq(-1).all()


def test_disable_ep_weight_filter_for_replicated_draft_copies_parallel_config():
    import copy

    target_pc = SimpleNamespace(tensor_parallel_size=8, enable_ep_weight_filter=True)
    target_cfg = SimpleNamespace(parallel_config=target_pc)
    draft_cfg = copy.copy(target_cfg)

    utils.disable_ep_weight_filter_for_replicated_draft(draft_cfg)

    assert draft_cfg.parallel_config is not target_pc
    assert draft_cfg.parallel_config.enable_ep_weight_filter is False
    assert target_cfg.parallel_config.enable_ep_weight_filter is True


def test_dspark_bf16_embed_ar_wrapper_matches_fp32_reduce_bit_exact(monkeypatch):
    """DS-5b: _BF16AllReduceVocabParallelEmbedding matches FP32 AR -> BF16
    0-ULP identically on single-shard one-hot token lookup, and gates cleanly."""
    from types import SimpleNamespace

    import torch.nn.functional as F
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    from vllm_torchtpu import envs

    target_embed = object.__new__(VocabParallelEmbedding)
    torch.nn.Module.__init__(target_embed)
    target_embed.quant_method = SimpleNamespace(
        embedding=lambda mod, idx: F.embedding(idx, mod.weight)
    )
    target_embed.weight = torch.nn.Parameter(
        torch.randn((8, 8), dtype=torch.float32), requires_grad=False
    )
    # Force TP=2 metadata attributes without launching torch.distributed.
    target_embed.tp_size = 2
    target_embed.org_vocab_start_index = 0
    target_embed.org_vocab_end_index = 8
    target_embed.num_org_vocab_padding = 0
    target_embed.added_vocab_start_index = 16
    target_embed.added_vocab_end_index = 16
    target_embed.shard_indices = SimpleNamespace(
        org_vocab_start_index=0,
        org_vocab_end_index=8,
        num_org_vocab_padding=0,
        added_vocab_start_index=16,
        added_vocab_end_index=16,
    )

    draft_default = SimpleNamespace(has_own_embed_tokens=False, model=SimpleNamespace())
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=target_embed))
    monkeypatch.setattr(envs, "TPU_DSPARK_BF16_EMBED_AR", False)
    utils.maybe_share_embeddings(draft_default, target, tp_layout_matches=True)
    assert draft_default.model.embed_tokens is target_embed

    monkeypatch.setattr(envs, "TPU_DSPARK_BF16_EMBED_AR", True)
    draft_dp_vocab = SimpleNamespace(
        has_own_embed_tokens=False, model=SimpleNamespace()
    )
    target_embed._tpu_dp_vocab = True
    utils.maybe_share_embeddings(draft_dp_vocab, target, tp_layout_matches=True)
    assert draft_dp_vocab.model.embed_tokens is target_embed

    target_embed._tpu_dp_vocab = False
    draft_wrapped = SimpleNamespace(has_own_embed_tokens=False, model=SimpleNamespace())
    utils.maybe_share_embeddings(draft_wrapped, target, tp_layout_matches=True)
    wrapper = draft_wrapped.model.embed_tokens
    assert isinstance(wrapper, utils._BF16AllReduceVocabParallelEmbedding)
    assert wrapper.weight is target_embed.weight

    # Rank 0 owns [0..8) with weight w0, rank 1 owns [8..16) with weight w1.
    w1 = torch.randn((8, 8), dtype=torch.float32)
    ids = torch.tensor([0, 3, 9, 14, 7], dtype=torch.int32)
    # Full reference: f32 shard -> f32 all_reduce -> bf16 cast.
    ref_out = torch.cat(
        [
            target_embed.weight[0:1],
            target_embed.weight[3:4],
            w1[1:2],
            w1[6:7],
            target_embed.weight[7:8],
        ],
        dim=0,
    ).to(torch.bfloat16)

    # Simulate rank 0 and rank 1 wrapper forward passes exchanging BF16 tensors.
    rank0_local: list[torch.Tensor] = []

    def _fake_ar_r0(x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == torch.bfloat16
        rank0_local.append(x.clone())
        return x

    with mock.patch(
        "vllm.distributed.tensor_model_parallel_all_reduce",
        side_effect=_fake_ar_r0,
    ):
        r0 = wrapper(ids)

    rank1_shard = torch.zeros_like(r0)
    mask1 = (ids >= 8) & (ids < 16)
    rank1_shard[mask1] = w1[(ids[mask1] - 8).long()].to(torch.bfloat16)
    combined = rank0_local[0] + rank1_shard
    assert combined.dtype == torch.bfloat16
    assert torch.equal(combined, ref_out)


def test_dspark_bf16_embed_ar_guards_reduce_results_and_parallel_group(monkeypatch):
    """DS-5b skips wrapping when reduce_results=False or parallel_group is set,
    and honors both attributes in _BF16AllReduceVocabParallelEmbedding.forward."""
    import torch.nn.functional as F
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    from vllm_torchtpu import envs

    target_embed = object.__new__(VocabParallelEmbedding)
    torch.nn.Module.__init__(target_embed)
    target_embed.quant_method = SimpleNamespace(
        embedding=lambda mod, idx: F.embedding(idx, mod.weight)
    )
    target_embed.weight = torch.nn.Parameter(
        torch.randn((8, 4), dtype=torch.float32), requires_grad=False
    )
    target_embed.tp_size = 2
    target_embed.org_vocab_start_index = 0
    target_embed.org_vocab_end_index = 8
    target_embed.num_org_vocab_padding = 0
    target_embed.added_vocab_start_index = 16
    target_embed.added_vocab_end_index = 16
    target_embed.shard_indices = SimpleNamespace(
        org_vocab_start_index=0,
        org_vocab_end_index=8,
        num_org_vocab_padding=0,
        added_vocab_start_index=16,
        added_vocab_end_index=16,
    )
    target_embed._tpu_dp_vocab = False
    monkeypatch.setattr(envs, "TPU_DSPARK_BF16_EMBED_AR", True)
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=target_embed))

    # Guard 1: reduce_results=False keeps target_embed unwrapped.
    target_embed.reduce_results = False
    target_embed.parallel_group = None
    draft_no_reduce = SimpleNamespace(
        has_own_embed_tokens=False, model=SimpleNamespace()
    )
    utils.maybe_share_embeddings(draft_no_reduce, target, tp_layout_matches=True)
    assert draft_no_reduce.model.embed_tokens is target_embed

    # Guard 2: non-None parallel_group keeps target_embed unwrapped.
    custom_group = SimpleNamespace(all_reduce=lambda x: x * 2)
    target_embed.reduce_results = True
    target_embed.parallel_group = custom_group
    draft_custom_group = SimpleNamespace(
        has_own_embed_tokens=False, model=SimpleNamespace()
    )
    utils.maybe_share_embeddings(draft_custom_group, target, tp_layout_matches=True)
    assert draft_custom_group.model.embed_tokens is target_embed

    # Direct wrapper forward honors both reduce_results=False and parallel_group.
    wrapper = utils._BF16AllReduceVocabParallelEmbedding(target_embed)
    ids = torch.tensor([1, 10], dtype=torch.int32)
    with mock.patch(
        "vllm.distributed.tensor_model_parallel_all_reduce",
        side_effect=AssertionError("default TP all_reduce should not be called"),
    ):
        target_embed.reduce_results = False
        out_no_reduce = wrapper(ids)
        assert out_no_reduce.dtype == torch.bfloat16
        assert torch.equal(out_no_reduce[0], target_embed.weight[1].to(torch.bfloat16))
        assert torch.all(out_no_reduce[1] == 0)

        target_embed.reduce_results = True
        target_embed.parallel_group = custom_group
        out_custom = wrapper(ids)
        assert torch.equal(out_custom[0], target_embed.weight[1].to(torch.bfloat16) * 2)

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
"""DSpark speculative decoding for TPU.

DSpark is semi-autoregressive parallel drafting: one DFlash-style parallel
block forward (anchor + noise tokens, non-causal within the block, context
KV precomputed from the target's aux hidden states), followed by a
lightweight sequential Markov head that biases each position's draft logits
on the previously sampled token. Upstream implements DSparkSpeculator as a
small DFlashSpeculator subclass; this proposer mirrors that on top of the
TPU DFlashProposer.

Dense-checkpoint layout (``sample_from_anchor`` absent or true, as in
upstream DSparkSpeculator): the query block is K tokens — the anchor is the
FIRST prediction position and every slot predicts the NEXT token — versus
DFlash's 1 + K (anchor is bonus only). Speculators-format checkpoints set
``sample_from_anchor=False`` and keep the DFlash layout.

PoC scope: greedy draft sampling only (argmax + d2t remap); probabilistic
Gumbel-coupled sampling is not implemented. Adaptive verification scores the
drafts with the checkpoint's confidence head (``adaptive_verification.py``).
"""

from __future__ import annotations

from typing import NamedTuple, cast

import torch
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import get_tp_group

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs

logger = init_logger(__name__)

_VALID_MARKOV_COLLECTIVES = frozenset(
    {"all_gather", "all_reduce_max", "all_reduce_sum"}
)


def _pack_f32_idx_i64(vals: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Bijectively pack ``(f32_val, int_idx)`` into signed ``int64`` for MAX
    all-reduce.

    Order-preserving for all finite and ``±inf`` IEEE-754 float32 values:
    ``-0.0`` is canonicalized to ``+0.0``, positive floats keep their bit order,
    and negative floats have their 31 non-sign bits inverted. The index is
    bitwise-inverted in the low 32 bits so signed ``int64`` ``MAX`` breaks ties
    in favor of the **lowest** token id, matching full-vocab ``torch.argmax``.
    """
    # Canonicalize -0.0 -> +0.0 so -0.0 and +0.0 tie identically to float compare.
    v = vals.to(torch.float32) + 0.0
    bits = v.view(torch.int32)
    ord_val = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    inv_idx = (~indices.to(torch.int64)) & 0xFFFFFFFF
    return (ord_val.to(torch.int64) << 32) | inv_idx


def _unpack_idx_i64(packed: torch.Tensor) -> torch.Tensor:
    """Recover the winning ``int64`` token index from ``_pack_f32_idx_i64``."""
    return (~packed) & 0xFFFFFFFF


def _tp_all_reduce_max_i64(packed: torch.Tensor) -> torch.Tensor:
    """Out-of-place TP ``all_reduce(MAX)`` traceable by ``torch.compile``."""
    from torch.distributed import _functional_collectives as funcol

    tp_group = get_tp_group()
    out = funcol.all_reduce(packed.contiguous(), "max", tp_group.device_group)
    if isinstance(out, funcol.AsyncCollectiveTensor):
        return funcol.wait_tensor(out)
    return out


class DraftConfidences(NamedTuple):
    """One proposal's per-chunk ``[rows, K]`` acceptance confidences at the
    chunk's bucketed rows, and each chunk's ``(start_index, num_reqs)`` span
    of the input batch."""

    chunks: list[torch.Tensor]
    spans: list[tuple[int, int]]


class DSparkProposer(DFlashProposer):
    def __init__(self, runner, vllm_config: VllmConfig):
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        hf_config = speculative_config.draft_model_config.hf_config
        hf_dict = hf_config.to_dict() if hasattr(hf_config, "to_dict") else {}

        super().__init__(runner, vllm_config)

        # Same key/default as upstream DSparkSpeculator: dense checkpoints
        # omit it (-> True); the speculators converter writes it explicitly.
        self.sample_from_anchor = bool(hf_dict.get("sample_from_anchor", True))
        K = self.speculative_config.num_speculative_tokens
        default_block = self._query_block_size(K)
        override_block = envs.VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE
        if override_block is not None:
            if override_block < default_block:
                raise ValueError(
                    f"VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE={override_block} must be "
                    f">= query block size {default_block} required for "
                    f"num_speculative_tokens={K} "
                    f"(sample_from_anchor={self.sample_from_anchor})."
                )
            self._draft_block_size = int(override_block)
        else:
            self._draft_block_size = default_block
        # vLLM 0.29 drafting options this proposer does not implement yet. They
        # are ignored, not rejected: drafting stays greedy over a fixed block.
        spec = self.speculative_config
        if spec.draft_sample_method != "greedy" or spec.dspark_draft_topk is not None:
            logger.warning(
                "DSpark on TPU does not support draft_sample_method=%r, "
                "dspark_draft_topk=%s; ignoring them and using greedy drafting "
                "of a fixed block.",
                spec.draft_sample_method,
                spec.dspark_draft_topk,
            )
        # Whether the compiled draft step scores its drafts; it traces against
        # this. Set by load_model once the checkpoint's heads are known.
        self.use_confidence_head = False
        self._draft_confidences: DraftConfidences | None = None
        # Vocab-parallel sharded Markov argmax state (set in load_model when
        # draft_tp > 1 with a TP-sharded lm_head and replicated unquantized
        # markov_w2). Avoids gathering [B*K, V] full logits across TP and cuts
        # sequential markov_w2 HBM reads by draft_tp while staying bit-exact.
        self._use_sharded_markov_argmax = False
        self._markov_vocab_start = 0
        self._markov_vocab_valid_len = 0
        self._markov_tp_size = 1
        self._markov_tp_rank = 0
        self._markov_logit_scale = 1.0
        self._markov_head_dtype: torch.dtype | None = None
        self._local_markov_w2_weight_t: torch.Tensor | None = None
        self._markov_collective = "all_gather"
        self._markov_rank_mask: torch.Tensor | None = None
        self._markov_vocab_start_t: torch.Tensor | None = None
        # By default the query block follows K, not the block length the
        # checkpoint was trained at; setting VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE
        # keeps the draft forward at its trained block length while verifying
        # only the first K drafted tokens. In-block attention is non-causal, so
        # a block-size mismatch shifts every slot's hidden state, not just the
        # slots past the trained length: outputs stay exact (the target verifies),
        # but acceptance can drop at every position.
        trained_block = hf_dict.get("dspark_block_size") or hf_dict.get("block_size")
        if trained_block is not None and int(trained_block) != self.block_size:
            logger.warning(
                "DSpark: num_speculative_tokens=%d gives a %d-token query "
                "block, but the checkpoint was trained with block size %s; "
                "every draft slot is out of the training distribution, so "
                "check the acceptance rate.",
                K,
                self.block_size,
                trained_block,
            )
        logger.info(
            "DSpark: sample_from_anchor=%s, K=%d, block_size=%d.",
            self.sample_from_anchor,
            K,
            self.block_size,
        )

    # A reduced-vocab DSpark checkpoint carries its own lm_head
    # ([draft_vocab, hidden] plus a d2t remap) and possibly its own
    # embed_tokens; force-sharing the target's would clobber them. Honor the
    # has_own_embed_tokens / has_own_lm_head flags the loader sets (upstream
    # load_dspark_model does the same via _should_share).
    _force_share_target_embeddings = False

    @property
    def block_size(self) -> int:
        """Query tokens per request in a draft forward (may exceed K when
        VLLM_TPU_DSPARK_DRAFT_BLOCK_SIZE runs a larger trained block and slices
        the first K drafted tokens)."""
        return self._draft_block_size

    def _query_block_size(self, K: int) -> int:
        # Dense layout: K query tokens (anchor + K-1 noise), every slot
        # predicts the next token. Speculators-format checkpoints keep the
        # DFlash 1 + K layout.
        return K if self.sample_from_anchor else K + 1

    def load_model(self, target_model) -> None:
        super().load_model(target_model)
        for attr in (
            "compute_draft_logits",
            "markov_embed",
            "markov_bias",
            "map_draft_to_target",
            "has_own_lm_head",
            "has_own_embed_tokens",
        ):
            if not hasattr(self.draft_model, attr):
                raise RuntimeError(
                    f"DSpark draft model lacks {attr}(); expected a "
                    "Qwen3DSpark/Gemma4DSpark-family model."
                )
        if self.speculative_config.enable_adaptive_verification:
            assert self.draft_model is not None
            # Every DSpark backbone declares confidence_head, None when the
            # checkpoint has none; upstream DSparkSpeculator reads it alike.
            self.use_confidence_head = (
                self.draft_model.model.confidence_head is not None
            )
            if not self.use_confidence_head:
                # TODO: estimate confidences from the draft logits, as
                # upstream's OnlineAcceptanceEstimator does without a head.
                logger.warning(
                    "Adaptive verification needs the DSpark checkpoint's "
                    "confidence head, which %s does not provide; verifying "
                    "every draft.",
                    type(self.draft_model).__name__,
                )
        self._init_sharded_markov_argmax()

    def _init_sharded_markov_argmax(self) -> None:
        """Enable vocab-parallel greedy Markov sampling when eligible.

        When the draft LM head is TP-sharded (``draft_tp > 1``) and ``markov_w2``
        is an unquantized replicated projection, each TP rank slices
        ``markov_w2.weight`` to its local vocab shard, adds local Markov bias
        to its local LM-head logits, and TP-reduces only the ``(max_val,
        global_idx)`` pair per request instead of gathering ``[B*K, V]`` logits
        and running full-vocab ``markov_w2`` redundantly on every rank. Ties
        resolve identically to full-vocab ``torch.argmax`` (lowest token id).
        """
        self._use_sharded_markov_argmax = False
        self._local_markov_w2_weight_t = None
        if not envs.TPU_DSPARK_SHARDED_MARKOV:
            return
        if self._draft_replicated or self.draft_model is None:
            return
        if not hasattr(self.draft_model, "compute_draft_logits_local"):
            return
        lm_head = getattr(self.draft_model, "lm_head", None)
        lp = getattr(self.draft_model, "logits_processor", None)
        markov_head = getattr(self.draft_model.model, "markov_head", None)
        markov_w2 = getattr(markov_head, "markov_w2", None)
        if lm_head is None or lp is None or markov_w2 is None:
            return
        tp_size = getattr(lm_head, "tp_size", 1)
        si = getattr(lm_head, "shard_indices", None)
        if tp_size <= 1 or si is None or si.num_added_elements > 0:
            return
        if (
            getattr(lp, "soft_cap", None) is not None
            or getattr(lp, "scale", 1.0) <= 0.0
        ):
            return
        if getattr(lp, "logits_as_input", False):
            return
        if (
            getattr(markov_w2, "tp_size", 1) != 1
            or getattr(markov_w2, "bias", None) is not None
        ):
            return
        qm = getattr(markov_w2, "quant_method", None)
        if qm is not None and type(qm).__name__ not in (
            "UnquantizedEmbeddingMethod",
            "UnquantizedLinearMethod",
        ):
            return
        raw_w2_weight = getattr(markov_w2, "weight", None)
        if not isinstance(raw_w2_weight, torch.Tensor):
            return
        w2_weight = cast(torch.Tensor, raw_w2_weight)
        if w2_weight.ndim != 2 or not w2_weight.is_floating_point():
            return
        collective = envs.TPU_DSPARK_MARKOV_COLLECTIVE.strip().lower() or "all_gather"
        if collective not in _VALID_MARKOV_COLLECTIVES:
            raise ValueError(
                f"TPU_DSPARK_MARKOV_COLLECTIVE={collective!r}: expected one of "
                f"{sorted(_VALID_MARKOV_COLLECTIVES)}."
            )
        start = int(si.org_vocab_start_index)
        org_vocab_size = int(getattr(lp, "org_vocab_size", si.org_vocab_end_index))
        shard_size = int(
            getattr(lm_head, "num_embeddings_per_partition", 0)
            or (int(si.org_vocab_end_index) - start)
        )
        eff_end = min(int(si.org_vocab_end_index), org_vocab_size)
        # int64 bit-packing holds exact uint32 ids up to 2^32; float32 pair
        # collectives represent integers exactly only up to 2^24.
        max_exact_vocab = (1 << 32) if collective == "all_reduce_max" else (1 << 24)
        # Evaluate global bounds uniformly so all TP ranks agree on enablement.
        if (
            org_vocab_size <= 0
            or shard_size <= 0
            or (int(tp_size) - 1) * shard_size >= org_vocab_size
            or org_vocab_size > w2_weight.shape[0]
            or org_vocab_size > max_exact_vocab
            or eff_end <= start
        ):
            return

        self._use_sharded_markov_argmax = True
        self._markov_vocab_start = start
        self._markov_vocab_valid_len = eff_end - start
        self._markov_tp_size = int(tp_size)
        tp_rank = getattr(lm_head, "tp_rank", None)
        if tp_rank is None:
            tp_rank = get_tensor_model_parallel_rank()
        self._markov_tp_rank = int(tp_rank)
        self._markov_collective = collective
        # Materialize rank/start as device buffers so compiled XLA HLOs contain
        # zero rank-specific Python literals (required for SparseCore collective
        # offload determinism across ranks and shared TIER3 reuse).
        mask = torch.zeros(
            (1, self._markov_tp_size, 1), dtype=torch.bool, device=w2_weight.device
        )
        mask[0, self._markov_tp_rank, 0] = True
        self._markov_rank_mask = mask
        self._markov_vocab_start_t = torch.tensor(
            start, dtype=torch.int64, device=w2_weight.device
        )
        self._markov_logit_scale = float(getattr(lp, "scale", 1.0))
        self._markov_head_dtype = getattr(lp, "head_dtype", None)
        # Transpose once to canonical (k, n) = [markov_rank, local_vocab] so
        # the K-step sequential Markov loop runs plain (m, k) @ (k, n) matmuls
        # with zero per-step transpose or weight dtype cast.
        w2_local_t = w2_weight[start:eff_end].transpose(0, 1).contiguous()
        if (
            self._markov_head_dtype is not None
            and self._markov_head_dtype != w2_local_t.dtype
        ):
            w2_local_t = w2_local_t.to(self._markov_head_dtype)
        self._local_markov_w2_weight_t = w2_local_t
        logger.info(
            "DSpark: enabled vocab-parallel sharded Markov argmax "
            "(tp=%d, local_vocab=[%d, %d), canonical_kn=%s, scale=%g, "
            "collective=%s).",
            self._markov_tp_size,
            start,
            eff_end,
            list(self._local_markov_w2_weight_t.shape),
            self._markov_logit_scale,
            self._markov_collective,
        )

    def _gather_tp_argmax(
        self, local_max_vals: torch.Tensor, global_indices: torch.Tensor
    ) -> torch.Tensor:
        """Reduce ``(max_val, global_idx)`` across TP and pick the global argmax.

        Mirrors ``LogitsProcessor.get_top_tokens``: lowest token id wins ties,
        matching full-vocab ``torch.argmax`` under all three collective modes:

        - ``all_gather`` (default): ``all_gather`` ``f32[B, 2]``.
        - ``all_reduce_max``: bit-pack ``(ord_f32, ~global_idx)`` into signed
          ``int64[B]`` (8 B/req) and run ``all_reduce(MAX)``.
        - ``all_reduce_sum``: scatter ``f32[B, 2]`` into a bool-masked
          ``f32[B, TP, 2]`` slot (no ``0 * -inf`` NaN) and call
          ``tensor_model_parallel_all_reduce``.
        """
        mode = getattr(self, "_markov_collective", "all_gather")
        if mode == "all_reduce_max":
            packed = _pack_f32_idx_i64(local_max_vals, global_indices)
            return _unpack_idx_i64(_tp_all_reduce_max_i64(packed))
        local_pair = torch.stack(
            [local_max_vals.float(), global_indices.float()], dim=-1
        )
        if mode == "all_reduce_sum":
            mask = self._markov_rank_mask
            assert mask is not None, "_markov_rank_mask unset for all_reduce_sum"
            local_buf = torch.where(mask, local_pair.unsqueeze(1), 0.0)
            gathered = tensor_model_parallel_all_reduce(local_buf)
        else:
            gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
            gathered = gathered.view(local_max_vals.shape[0], self._markov_tp_size, 2)
        max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
        return top_tokens.squeeze(-1).to(torch.int64)

    def _observe_draft_aux(
        self, aux: torch.Tensor, chunk_index: int, chunk: DraftChunkInputs
    ) -> None:
        if not self.use_confidence_head:
            return
        if chunk_index == 0:
            self._draft_confidences = DraftConfidences([], [])
        confidences = self._draft_confidences
        assert confidences is not None
        confidences.chunks.append(aux)
        confidences.spans.append((chunk.start_index, chunk.num_reqs))

    def take_draft_confidences(self) -> DraftConfidences | None:
        """The last proposal's confidences; None once taken."""
        confidences, self._draft_confidences = self._draft_confidences, None
        return confidences

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _dflash_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Backbone forward + sequential greedy Markov sampling, in-graph.

        Dense layout: every query slot predicts the token at its position + 1,
        so all block_size slots are sampled (DFlash samples only the mask
        slots). Bonus-anchor layout: the anchor is a pure bonus token, so only
        the K mask slots (1..block_size-1) are sampled. Either way the Markov
        chain seeds from the anchor input id and runs a static K-iteration
        loop: embedding gather + rank-r bias + argmax.

        With ``use_confidence_head`` the second output is each sampled slot's
        acceptance confidence ``[padded_num_reqs, K]`` instead of the hidden
        states. A slot's confidence reads its hidden state and the previous
        token, never the token it drafts.
        """
        return DSparkProposer._forward_and_sample_impl(
            self, input_ids, positions, block_size
        )

    def _forward_and_sample_impl(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unwrapped body shared by ``_dflash_forward_and_sample`` and the fused
        context-KV + draft graph."""
        assert self.draft_model is not None
        hidden = self.draft_model.model(
            input_ids=input_ids,
            positions=positions,
        )

        padded_num_reqs = hidden.shape[0] // block_size
        valid_hidden = hidden[: padded_num_reqs * block_size]

        ids_3d = input_ids[: padded_num_reqs * block_size].view(
            padded_num_reqs, block_size
        )
        prev = ids_3d[:, 0]
        draft_tokens = []
        markov_embeds = []
        sample_start = 0 if self.sample_from_anchor else 1
        sample_end = sample_start + self.speculative_config.num_speculative_tokens

        if self._use_sharded_markov_argmax:
            assert self._local_markov_w2_weight_t is not None
            # Keep logits vocab-sharded across TP; add this rank's slice of
            # markov_w2 and gather only (max_val, global_idx) per step.
            logits_local = self.draft_model.compute_draft_logits_local(valid_hidden)
            if logits_local.shape[-1] > self._markov_vocab_valid_len:
                logits_local = logits_local[..., : self._markov_vocab_valid_len]
            logits_3d = logits_local.view(
                padded_num_reqs, block_size, self._markov_vocab_valid_len
            )
            w2_local_t = self._local_markov_w2_weight_t
            head_dtype = self._markov_head_dtype
            start_dev = getattr(self, "_markov_vocab_start_t", None)
            if start_dev is None:
                start_dev = torch.tensor(
                    self._markov_vocab_start,
                    dtype=torch.int64,
                    device=valid_hidden.device,
                )
            for i in range(sample_start, sample_end):
                markov_embed = self.draft_model.markov_embed(prev)
                me = (
                    markov_embed.to(head_dtype)
                    if head_dtype is not None and head_dtype != markov_embed.dtype
                    else markov_embed
                )
                local_bias = torch.matmul(me, w2_local_t)
                if self._markov_logit_scale != 1.0:
                    local_bias = local_bias * self._markov_logit_scale
                local_vals, local_idx = (logits_3d[:, i] + local_bias).max(dim=-1)
                global_idx = local_idx.to(torch.int64) + start_dev
                draft_id = self._gather_tp_argmax(local_vals, global_idx)
                step = self.draft_model.map_draft_to_target(draft_id)
                draft_tokens.append(step)
                markov_embeds.append(markov_embed)
                prev = step
        else:
            # Draft-vocab logits for every slot; the Markov bias is added in
            # draft space and ids are remapped to target vocab after argmax.
            logits = self.draft_model.compute_draft_logits(valid_hidden)
            logits_3d = logits.view(padded_num_reqs, block_size, logits.shape[-1])
            for i in range(sample_start, sample_end):
                markov_embed = self.draft_model.markov_embed(prev)
                bias = self.draft_model.markov_bias(markov_embed)
                step = self.draft_model.map_draft_to_target(
                    (logits_3d[:, i] + bias).argmax(dim=-1)
                )
                draft_tokens.append(step)
                markov_embeds.append(markov_embed)
                prev = step
        draft_tokens_chunk = torch.stack(draft_tokens, dim=1)

        if not self.use_confidence_head:
            return draft_tokens_chunk, hidden
        sampled_hidden = valid_hidden.view(padded_num_reqs, block_size, -1)[
            :, sample_start:sample_end
        ]
        confidence = self.draft_model.compute_confidence(
            sampled_hidden.flatten(0, 1),
            torch.stack(markov_embeds, dim=1).flatten(0, 1),
        )
        return draft_tokens_chunk, confidence.view(padded_num_reqs, -1)

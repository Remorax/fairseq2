# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module
from typing_extensions import override

from fairseq2.assets import get_asset_store
from fairseq2.datasets import SequenceBatch
from fairseq2.generation.sampling import SamplingSequenceGenerator, TopPSampler
from fairseq2.metrics import MetricBag
from fairseq2.metrics.aggregation import Mean
from fairseq2.metrics.common import (
    add_nll_loss_metric,
    add_seq_batch_metrics,
    update_nll_loss_metric,
    update_seq_batch_metrics,
)
from fairseq2.models.clm import CausalLM

from ..sft.recipe import LMSFTUnit
from .config import LMDistillationConfig
from .utils import (
    compute_divergence,
    create_vllm_engine,
    generate_with_fs2,
    generate_with_vllm,
    sync_student_weights_to_vllm,
)

if TYPE_CHECKING:
    from fairseq2.data.tokenizers import Tokenizer


class OnPolicyDistillationUnit(LMSFTUnit):
    """GKD (Generalized Knowledge Distillation) training unit.

    Each step, with probability `opd_lambda` the response is replaced by a
    student rollout (on-policy) and the training loss is KD divergence
    (reverse KL / forward KL / JSD) between student and teacher over those
    rollout tokens.  Otherwise the dataset response is used and the training
    loss is standard NLL (cross-entropy) on the ground-truth tokens.

    On on-policy steps a no-grad NLL pass on the dataset batch is also logged
    so that student quality on gold responses is always visible.

    Rollouts can be cached for `opd_rollout_every_n_steps` consecutive
    on-policy steps before being regenerated, amortising the weight-sync +
    generation cost when using vLLM.
    """

    def __init__(
        self,
        model: Module,
        teacher: Module,
        config: LMDistillationConfig,
        tokenizer: "Tokenizer",
        model_holder: Any | None = None,
    ) -> None:
        super().__init__(model)
        self._teacher = teacher
        self._divergence = config.opd_divergence
        self._jsd_beta = config.opd_jsd_beta
        self._lambda = config.opd_lambda
        self._num_rollouts = config.opd_num_rollouts
        self._max_gen_len = config.opd_max_gen_len
        self._use_vllm = config.opd_use_vllm
        self._rollout_every_n_steps = config.opd_rollout_every_n_steps
        self._cached_rollout_batch: SequenceBatch | None = None
        self._rollout_cache_age: int = 0  # on-policy KD steps since last generation

        vocab_info = tokenizer.vocab_info
        self._pad_idx: int = vocab_info.pad_idx if vocab_info.pad_idx is not None else 0

        if config.opd_use_vllm:
            # Resolve the student's HuggingFace model name for vLLM init.
            model_name = config.opd_vllm_model
            if model_name is None:
                card = get_asset_store().maybe_retrieve_card(config.model.name)
                if card is None:
                    raise ValueError(
                        f"Cannot find asset card for '{config.model.name}' to infer vLLM model name."
                    )
                model_name = card.field("checkpoint").as_(str).removeprefix("hg://")

            self._vllm_model_name: str = model_name
            self._vllm_gpu_utilization: float = config.opd_vllm_gpu_utilization
            self._vllm_max_model_len: int = config.opd_vllm_max_model_len
            self._vllm_engine: object | None = None  # lazy: initialized on first rollout call

            # Needed to convert FSDP params → HF format for weight sync.
            self._model_config: Any | None = model_holder.config if model_holder is not None else None  # type: ignore[union-attr]
            self._model_family_name: str = model_holder.family.name if model_holder is not None else ""  # type: ignore[union-attr]
        else:
            # TopPSampler(p=1.0) samples from the full distribution — pure temperature-1 sampling.
            self._generator: object = SamplingSequenceGenerator(
                model=cast(CausalLM, model),
                vocab_info=vocab_info,
                sampler=TopPSampler(p=1.0),
                num_gens=config.opd_num_rollouts,
                max_gen_len=config.opd_max_gen_len,
                temperature=1.0,
                echo_prompt=False,
            )

    @override
    def prepare_metric_bag(self, metric_bag: MetricBag) -> None:
        add_nll_loss_metric(metric_bag)
        add_seq_batch_metrics(metric_bag)
        metric_bag.add("kd_loss", Mean())

    @override
    def process_batch(
        self, batch: SequenceBatch, metric_bag: MetricBag
    ) -> tuple[Tensor, int]:
        dataset_batch = batch

        if random.random() < self._lambda:
            # On-policy step: KD divergence on student rollouts is the training loss.
            # Regenerate rollouts when cache is empty or has been used for N KD steps.
            if self._cached_rollout_batch is None or self._rollout_cache_age >= self._rollout_every_n_steps:
                self._cached_rollout_batch = self._make_onpolicy_batch(batch)
                self._rollout_cache_age = 0
            self._rollout_cache_age += 1
            loss, n = self._compute_kd_loss(self._cached_rollout_batch, metric_bag)
        else:
            # Off-policy step: standard NLL on dataset responses is the training loss.
            loss, n = self._compute_nll_loss(dataset_batch, metric_bag)

        return loss, n

    # ── on-policy batch construction ──────────────────────────────────────────

    def _make_onpolicy_batch(self, batch: SequenceBatch) -> SequenceBatch:
        """Replace dataset responses with student-generated rollouts."""
        prompt_seqs, prompt_lens = self._extract_prompts(batch)
        if self._use_vllm:
            engine = self._get_vllm_engine()
            engine.wake_up(tags=["weights"])  # type: ignore[attr-defined]
            sync_student_weights_to_vllm(engine, self._model, self._model_family_name, self._model_config)
            engine.wake_up(tags=["kv_cache"])  # type: ignore[attr-defined]
            try:
                rollouts = generate_with_vllm(engine, prompt_seqs, prompt_lens, self._num_rollouts, self._max_gen_len)
            finally:
                engine.sleep(level=1)  # type: ignore[attr-defined]
        else:
            rollouts = generate_with_fs2(self._generator, prompt_seqs, prompt_lens, self._model)  # type: ignore[arg-type]
        return self._build_rollout_batch(prompt_seqs, prompt_lens, rollouts)

    def _get_vllm_engine(self) -> object:
        """Lazily initialize the vLLM engine on first rollout call."""
        if self._vllm_engine is None:
            self._vllm_engine = create_vllm_engine(
                self._vllm_model_name,
                self._vllm_gpu_utilization,
                self._vllm_max_model_len,
            )
        return self._vllm_engine

    def _extract_prompts(self, batch: SequenceBatch) -> tuple[Tensor, list[int]]:
        """Use target_mask (True = response) to isolate prompt token ids.

        Returns (prompt_seqs, prompt_lens) where prompt_seqs is a (B, max_p) tensor.
        """
        seqs = batch.seqs
        target_mask = batch.target_mask

        if target_mask is None:
            return seqs, list(batch.seq_lens)

        prompt_lens = (~target_mask.bool()).long().sum(dim=1).tolist()
        prompt_lens = [int(l) for l in prompt_lens]
        max_p = max(prompt_lens)
        return seqs[:, :max_p].contiguous(), prompt_lens

    def _build_rollout_batch(
        self,
        prompt_seqs: Tensor,           # (B, P_max)
        prompt_lens: list[int],
        rollouts: list[list[Tensor]],  # B × num_rollouts, each a 1-D token tensor
    ) -> SequenceBatch:
        """Concatenate prompt + rollout into a padded SequenceBatch.

        The returned batch has target_mask=True for rollout tokens, False for prompt.
        """
        device = prompt_seqs.device
        seqs_list: list[Tensor] = []
        mask_list: list[Tensor] = []

        for i, (p_len, hyps) in enumerate(zip(prompt_lens, rollouts)):
            prompt = prompt_seqs[i, :p_len]
            for hyp_seq in hyps:
                full = torch.cat([prompt, hyp_seq])
                mask = torch.cat([
                    torch.zeros(p_len, dtype=torch.bool, device=device),
                    torch.ones(len(hyp_seq), dtype=torch.bool, device=device),
                ])
                seqs_list.append(full)
                mask_list.append(mask)

        seq_lens = [int(s.shape[0]) for s in seqs_list]
        max_len = max(seq_lens)

        padded_seqs = torch.stack([
            F.pad(s, (0, max_len - s.shape[0]), value=self._pad_idx)
            for s in seqs_list
        ])  # (B*R, max_len)

        padded_mask = torch.stack([
            F.pad(m, (0, max_len - m.shape[0]), value=False)
            for m in mask_list
        ])  # (B*R, max_len)

        return SequenceBatch(padded_seqs, seq_lens, target_mask=padded_mask)

    # ── loss computation ──────────────────────────────────────────────────────

    def _compute_kd_loss(
        self, batch: SequenceBatch, metric_bag: MetricBag
    ) -> tuple[Tensor, int]:
        """KD divergence loss on `batch` (typically rollout sequences). Grad flows."""
        model = cast(CausalLM, self._model)
        teacher = cast(CausalLM, self._teacher)

        input_batch, target_batch = batch.as_auto_regressive()
        seqs, seqs_layout = input_batch.as_input()

        student_logits = model(seqs, seqs_layout)  # (B, S, V)

        with torch.no_grad():
            teacher_logits = teacher(seqs, seqs_layout)  # (B, S, V)

        if target_batch.target_mask is not None:
            mask = target_batch.target_mask.bool()
            student_logits = student_logits[mask]   # (num_targets, V)
            teacher_logits = teacher_logits[mask]   # (num_targets, V)

        kd_loss = compute_divergence(
            student_logits, teacher_logits, self._divergence, self._jsd_beta
        )

        n = target_batch.num_target_elements
        metric_bag.get("kd_loss", Mean).update(kd_loss.detach() / n, weight=n)
        update_seq_batch_metrics(metric_bag, target_batch)

        return kd_loss, n

    def _compute_nll_loss(
        self, batch: SequenceBatch, metric_bag: MetricBag
    ) -> tuple[Tensor, int]:
        """Standard NLL (cross-entropy) loss on `batch`. Grad flows."""
        model = cast(CausalLM, self._model)

        input_batch, target_batch = batch.as_auto_regressive()
        seqs, seqs_layout = input_batch.as_input()

        nll = model(
            seqs,
            seqs_layout,
            targets=target_batch.seqs,
            target_mask=target_batch.target_mask,
        )

        n = target_batch.num_target_elements
        update_nll_loss_metric(metric_bag, nll, num_targets=n)
        update_seq_batch_metrics(metric_bag, target_batch)

        return nll, n

    def _log_nll(self, batch: SequenceBatch, metric_bag: MetricBag) -> None:
        """Compute NLL on ground-truth dataset targets without gradient (logging only)."""
        model = cast(CausalLM, self._model)

        input_batch, target_batch = batch.as_auto_regressive()
        seqs, seqs_layout = input_batch.as_input()

        with torch.no_grad():
            nll = model(
                seqs,
                seqs_layout,
                targets=target_batch.seqs,
                target_mask=target_batch.target_mask,
            )

        update_nll_loss_metric(metric_bag, nll.detach(), num_targets=target_batch.num_target_elements)

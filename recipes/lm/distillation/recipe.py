# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module
from typing_extensions import override

from fairseq2.data.tokenizers import Tokenizer
from fairseq2.datasets import SequenceBatch
from fairseq2.gang import Gangs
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
from fairseq2.nn import BatchLayout
from fairseq2.nn.fsdp import FSDPWrapper, to_fsdp
from fairseq2.recipe.base import RecipeContext
from fairseq2.recipe.config import ReferenceModelSection
from fairseq2.recipe.evaluator import EvalUnit
from fairseq2.recipe.internal.config import _get_config_section
from fairseq2.recipe.internal.model import _ModelHolder
from fairseq2.recipe.internal.reference_model import _ReferenceModelBootstrapper
from fairseq2.recipe.trainer import TrainUnit

from ..sft.recipe import LMSFTRecipe, LMSFTUnit
from .config import LMDistillationConfig
from .hinton import HintonDistillationUnit
from .on_policy import OnPolicyDistillationUnit
from .utils import compute_divergence

_KD_ALGORITHMS: dict[str, type] = {}


class LMDistillationRecipe(LMSFTRecipe):
    # Set by _create_train_unit so _make_eval_unit can share the same teacher/tokenizer.
    _teacher: Module | None = None
    _distill_config: LMDistillationConfig | None = None
    _opd_delegate: OnPolicyDistillationUnit | None = None
    _tokenizer: Tokenizer | None = None

    @override
    def _create_train_unit(
        self, dp_model: Module, context: RecipeContext
    ) -> TrainUnit[SequenceBatch]:
        config = context.get_config_as(LMDistillationConfig)

        # Load teacher: rank 0 gets real weights, others get meta tensors (supports_meta=True for LLaMA).
        gangs = context._resolver.resolve(Gangs)
        bootstrapper = context._resolver.resolve(_ReferenceModelBootstrapper)
        teacher_section = _get_config_section(
            context._resolver, "teacher_model", ReferenceModelSection
        )
        teacher_holder = bootstrapper.bootstrap("teacher_model", teacher_section)

        def apply_teacher_fsdp(module: Module, wrapper: FSDPWrapper) -> Module:
            if teacher_holder.family.supports_fsdp:
                return teacher_holder.family.apply_fsdp(module, "layer", wrapper)
            return wrapper(module)

        mp_dtype = teacher_section.dtype if teacher_section.dtype != torch.float32 else None
        teacher = to_fsdp(
            teacher_holder.model,
            gangs,
            apply_teacher_fsdp,
            version="v1",
            mixed_precision_dtype=mp_dtype,
            fp32_reduce=False,
            broadcast_state=True,
            skip_init=False,
            reshard_after_forward=True,
        )
        teacher.requires_grad_(False)
        teacher.eval()

        # Store for _make_eval_unit, which is called later in create_task.
        self._teacher = teacher
        self._distill_config = config
        self._tokenizer = context.get_tokenizer()

        model_holder = context._resolver.resolve(_ModelHolder, key="model")
        tokenizer = context.get_tokenizer()
        train_unit = LMDistillationUnit(dp_model, teacher, config, tokenizer, model_holder)
        if isinstance(train_unit._delegate, OnPolicyDistillationUnit):
            self._opd_delegate = train_unit._delegate
        return train_unit

    @override
    def _make_eval_unit(self, dp_model: Module) -> EvalUnit[SequenceBatch]:
        if self._distill_config is not None and self._distill_config.eval_metrics and self._tokenizer is not None:
            return LMMetricsEvalUnit(
                dp_model,
                self._tokenizer,
                set(self._distill_config.eval_metrics),
                self._distill_config.eval_max_gen_len,
                judge_prompt=self._distill_config.eval_judge_prompt,
            )
        if self._teacher is None or self._distill_config is None:
            from ..sft.recipe import LMLossEvalUnit
            return LMLossEvalUnit(dp_model)
        return LMDistillationEvalUnit(dp_model, self._teacher, self._distill_config, self._opd_delegate)

    @property
    @override
    def config_kls(self) -> type[object]:
        return LMDistillationConfig


class LMDistillationUnit(LMSFTUnit):
    """Generic routing unit — delegates to the algorithm-specific unit."""

    def __init__(
        self,
        model: Module,
        teacher: Module,
        config: LMDistillationConfig,
        tokenizer: Tokenizer,
        model_holder: object | None = None,
    ) -> None:
        super().__init__(model)

        algo = config.kd_algorithm
        if algo not in _KD_ALGORITHMS:
            raise ValueError(
                f"Unknown kd_algorithm '{algo}'. Available: {list(_KD_ALGORITHMS)}"
            )

        self._delegate = _KD_ALGORITHMS[algo](model, teacher, config, tokenizer, model_holder)

    @override
    def prepare_metric_bag(self, metric_bag: MetricBag) -> None:
        self._delegate.prepare_metric_bag(metric_bag)

    @override
    def process_batch(
        self, batch: SequenceBatch, metric_bag: MetricBag
    ) -> tuple[Tensor, int]:
        return self._delegate.process_batch(batch, metric_bag)


class LMDistillationEvalUnit(EvalUnit[SequenceBatch]):
    """Validation unit that reports NLL and KD divergence on on-policy rollouts.

    When an OPD delegate is provided, the eval batch is a student rollout
    (cached from the last training step if val_skip_rollout=True, otherwise
    freshly generated). For non-OPD algorithms, falls back to ground-truth.
    """

    def __init__(
        self,
        model: Module,
        teacher: Module,
        config: LMDistillationConfig,
        opd_delegate: OnPolicyDistillationUnit | None = None,
    ) -> None:
        self._model = model
        self._teacher = teacher
        self._divergence = config.divergence
        self._jsd_beta = config.jsd_beta
        self._akl_mu = config.akl_mu
        self._akl_gap = config.akl_gap
        self._opd_delegate = opd_delegate
        # When val_skip_rollout=True we reuse the last training rollout. Process it
        # once per validation pass, not once per eval batch — otherwise every val
        # batch re-scores the same sequences and inflates the metric sample count.
        self._reported_cached_rollout_this_pass: bool = False

    @override
    def prepare_metric_bag(self, metric_bag: MetricBag) -> None:
        add_nll_loss_metric(metric_bag)
        add_seq_batch_metrics(metric_bag)
        metric_bag.add("kd_loss", Mean())

    @override
    def set_train_step_nr(self, step_nr: int) -> None:
        self._reported_cached_rollout_this_pass = False

    @override
    def process_batch(self, batch: SequenceBatch, metric_bag: MetricBag) -> None:
        model = cast(CausalLM, self._model)
        teacher = cast(CausalLM, self._teacher)

        if self._opd_delegate is not None:
            using_cached = self._opd_delegate._val_skip_rollout
            if using_cached and self._reported_cached_rollout_this_pass:
                return  # already scored the cached rollout once this pass
            eval_batch = self._opd_delegate.get_eval_rollout_batch(batch)
            if eval_batch is None:
                return  # no cached rollout yet (validation before first training step)
            if using_cached:
                self._reported_cached_rollout_this_pass = True
        else:
            eval_batch = batch

        input_batch, target_batch = eval_batch.as_auto_regressive()
        seqs, seqs_layout = input_batch.as_input()

        with torch.no_grad():
            student_logits = model(seqs, seqs_layout)

        # Move the masked student logits to CPU and delete the full tensor before
        # the teacher forward. The full logits are ~674 MiB (2624 tok × 128K vocab ×
        # bf16), and student intermediates left in the PyTorch cache add another
        # ~363 MiB. Together they prevent the teacher FSDP layer unshard (~418 MiB
        # contiguous) from succeeding. Offloading here frees ~1 GiB before the
        # teacher forward, more than enough headroom.
        if target_batch.target_mask is not None:
            mask = target_batch.target_mask.bool()
            student_logits_cpu = student_logits[mask].cpu()
            target_tokens = target_batch.seqs[mask]
        else:
            student_logits_cpu = student_logits.reshape(-1, student_logits.size(-1)).cpu()
            target_tokens = target_batch.seqs.reshape(-1)
            mask = None

        del student_logits
        torch.cuda.empty_cache()

        with torch.no_grad():
            teacher_logits = teacher(seqs, seqs_layout)

        if mask is not None:
            t_logits = teacher_logits[mask]
        else:
            t_logits = teacher_logits.reshape(-1, teacher_logits.size(-1))
        del teacher_logits

        s_logits = student_logits_cpu.to(t_logits.device)
        del student_logits_cpu

        n = target_batch.num_target_elements

        nll = F.cross_entropy(s_logits.float(), target_tokens, reduction="sum")
        update_nll_loss_metric(metric_bag, nll.detach(), num_targets=n)

        kd_loss = compute_divergence(
            s_logits, t_logits, self._divergence, self._jsd_beta, self._akl_mu, self._akl_gap
        )
        metric_bag.get("kd_loss", Mean).update(kd_loss.detach() / n, weight=n)

        update_seq_batch_metrics(metric_bag, target_batch)


_KD_ALGORITHMS["hinton"] = HintonDistillationUnit
_KD_ALGORITHMS["opd"] = OnPolicyDistillationUnit


def _extract_prompts_for_gen(batch: SequenceBatch) -> tuple[Tensor, list[int]]:
    """Return (prompt_seqs, prompt_lens) by splitting off non-target tokens."""
    seqs = batch.seqs
    target_mask = batch.target_mask
    if target_mask is None:
        return seqs, list(batch.seq_lens)
    seq_lens = torch.tensor(list(batch.seq_lens), device=target_mask.device, dtype=torch.long)
    has_target = target_mask.bool()
    first_true = torch.where(has_target.any(dim=1), has_target.int().argmax(dim=1), seq_lens)
    prompt_lens = [int(l) for l in first_true.tolist()]
    return seqs[:, :max(prompt_lens)].contiguous(), prompt_lens


class LMMetricsEvalUnit(EvalUnit[SequenceBatch]):
    """Generates responses on the validation set and reports text-quality metrics."""

    def __init__(
        self,
        model: Module,
        tokenizer: Tokenizer,
        metrics: set[str],
        max_gen_len: int = 512,
        judge_prompt: str = "",
    ) -> None:
        from fairseq2.metrics.text import (
            LangConsistencyChecker,
            LlmJudge,
            LlmJudgeConfig,
            _load_api_key,
            calculate_3gram_recall_score,
            calculate_em_score,
        )

        self._model = model
        self._metrics = metrics
        self._calc_recall = calculate_3gram_recall_score
        self._calc_em = calculate_em_score
        self._lang_checker = LangConsistencyChecker() if "lang" in metrics else None
        self._judge = (
            LlmJudge(LlmJudgeConfig(prompt=judge_prompt)) if "judge" in metrics else None
        )
        self._decoder = tokenizer.create_decoder(skip_special_tokens=True)
        self._generator = SamplingSequenceGenerator(
            model=cast(CausalLM, model),
            vocab_info=tokenizer.vocab_info,
            sampler=TopPSampler(p=1.0),
            num_gens=1,
            max_gen_len=max_gen_len,
            temperature=1.0,
            echo_prompt=False,
        )

        if "judge" in metrics:
            from openai import OpenAI  # type: ignore[import]
            self._judge_client = OpenAI(api_key=_load_api_key())
        else:
            self._judge_client = None

    @override
    def prepare_metric_bag(self, metric_bag: MetricBag) -> None:
        add_nll_loss_metric(metric_bag)
        add_seq_batch_metrics(metric_bag)
        if "recall" in self._metrics:
            metric_bag.add("acc_score", Mean())
        if "em" in self._metrics:
            metric_bag.add("em_score", Mean())
        if "lang" in self._metrics:
            metric_bag.add("lang_score", Mean())
        if "judge" in self._metrics:
            metric_bag.add("cta_score", Mean())

    @override
    def process_batch(self, batch: SequenceBatch, metric_bag: MetricBag) -> None:
        model = cast(CausalLM, self._model)

        # NLL pass (same as LMLossEvalUnit)
        input_batch, target_batch = batch.as_auto_regressive()
        seqs, seqs_layout = input_batch.as_input()
        with torch.no_grad():
            nll_loss = model(
                seqs, seqs_layout,
                targets=target_batch.seqs,
                target_mask=target_batch.target_mask,
            )
        update_nll_loss_metric(metric_bag, nll_loss, num_targets=target_batch.num_target_elements)
        update_seq_batch_metrics(metric_bag, target_batch)

        # Generate one response per prompt
        prompt_seqs, prompt_lens = _extract_prompts_for_gen(batch)
        prompt_layout = BatchLayout.of(prompt_seqs, prompt_lens)
        gen_output = self._generator(prompt_seqs, prompt_layout)

        seq_lens = list(batch.seq_lens)
        for i, (hyps, p_len, s_len) in enumerate(zip(gen_output.hypotheses, prompt_lens, seq_lens)):
            if not hyps:
                continue
            pred = self._decoder(hyps[0].seq)

            # Decode reference: target-masked tokens, or full sequence if no mask
            seq = batch.seqs[i]
            if batch.target_mask is not None:
                ref_toks = seq[batch.target_mask[i].bool()]
            else:
                ref_toks = seq[:s_len]
            ref = self._decoder(ref_toks)

            if "recall" in self._metrics:
                metric_bag.get("acc_score", Mean).update(self._calc_recall(pred, ref), weight=1)
            if "em" in self._metrics:
                metric_bag.get("em_score", Mean).update(self._calc_em(pred, ref), weight=1)
            if "lang" in self._metrics:
                score = 1.0 if self._lang_checker.check(pred, ref) else 0.0
                metric_bag.get("lang_score", Mean).update(score, weight=1)
            if "judge" in self._metrics:
                context_text = self._decoder(batch.seqs[i, :p_len])
                score, _ = self._judge.score(context_text, ref, pred, client=self._judge_client)
                metric_bag.get("cta_score", Mean).update(score, weight=1)

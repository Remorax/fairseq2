# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor
from torch.nn import Module
from typing_extensions import override

from fairseq2.data.tokenizers import Tokenizer
from fairseq2.datasets import SequenceBatch
from fairseq2.gang import Gangs
from fairseq2.metrics import MetricBag
from fairseq2.metrics.aggregation import Mean
from fairseq2.metrics.common import (
    add_nll_loss_metric,
    add_seq_batch_metrics,
    update_nll_loss_metric,
    update_seq_batch_metrics,
)
import torch.nn.functional as F
from fairseq2.models.clm import CausalLM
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
    # Set by _create_train_unit so _make_eval_unit can share the same teacher.
    _teacher: Module | None = None
    _distill_config: LMDistillationConfig | None = None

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

        model_holder = context._resolver.resolve(_ModelHolder, key="model")
        tokenizer = context.get_tokenizer()
        return LMDistillationUnit(dp_model, teacher, config, tokenizer, model_holder)

    @override
    def _make_eval_unit(self, dp_model: Module) -> EvalUnit[SequenceBatch]:
        if self._teacher is None or self._distill_config is None:
            from ..sft.recipe import LMLossEvalUnit
            return LMLossEvalUnit(dp_model)
        return LMDistillationEvalUnit(dp_model, self._teacher, self._distill_config)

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
    """Validation unit that logs both NLL loss and KD divergence.

    NLL measures how well the student fits the ground-truth responses.
    KD divergence measures alignment with the teacher on the same responses.
    Both are computed in a single student + teacher forward pass pair.
    """

    def __init__(
        self,
        model: Module,
        teacher: Module,
        config: LMDistillationConfig,
    ) -> None:
        self._model = model
        self._teacher = teacher
        self._divergence = config.opd_divergence
        self._jsd_beta = config.opd_jsd_beta

    @override
    def prepare_metric_bag(self, metric_bag: MetricBag) -> None:
        add_nll_loss_metric(metric_bag)
        add_seq_batch_metrics(metric_bag)
        metric_bag.add("kd_loss", Mean())

    @override
    def process_batch(self, batch: SequenceBatch, metric_bag: MetricBag) -> None:
        model = cast(CausalLM, self._model)
        teacher = cast(CausalLM, self._teacher)

        input_batch, target_batch = batch.as_auto_regressive()
        seqs, seqs_layout = input_batch.as_input()

        # Single student + teacher forward pass — reuse logits for both NLL and KD.
        with torch.no_grad():
            student_logits = model(seqs, seqs_layout)   # (B, S, V)
            teacher_logits = teacher(seqs, seqs_layout)  # (B, S, V)

        n = target_batch.num_target_elements

        # NLL loss on ground-truth targets.
        if target_batch.target_mask is not None:
            mask = target_batch.target_mask.bool()
            nll = F.cross_entropy(
                student_logits[mask].float(), target_batch.seqs[mask], reduction="sum"
            )
        else:
            nll = F.cross_entropy(
                student_logits.reshape(-1, student_logits.size(-1)).float(),
                target_batch.seqs.reshape(-1),
                reduction="sum",
            )
        update_nll_loss_metric(metric_bag, nll.detach(), num_targets=n)

        # KD divergence between student and teacher on ground-truth responses.
        if target_batch.target_mask is not None:
            mask = target_batch.target_mask.bool()
            s_logits = student_logits[mask]
            t_logits = teacher_logits[mask]
        else:
            s_logits = student_logits.reshape(-1, student_logits.size(-1))
            t_logits = teacher_logits.reshape(-1, teacher_logits.size(-1))

        kd_loss = compute_divergence(s_logits.detach(), t_logits, self._divergence, self._jsd_beta)
        metric_bag.get("kd_loss", Mean).update(kd_loss.detach() / n, weight=n)

        update_seq_batch_metrics(metric_bag, target_batch)


_KD_ALGORITHMS["hinton"] = HintonDistillationUnit
_KD_ALGORITHMS["opd"] = OnPolicyDistillationUnit

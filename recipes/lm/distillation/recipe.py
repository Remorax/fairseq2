# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import Module
from typing_extensions import override

from fairseq2.data.tokenizers import Tokenizer
from fairseq2.datasets import SequenceBatch
from fairseq2.gang import Gangs
from fairseq2.metrics import MetricBag
from fairseq2.nn.fsdp import FSDPWrapper, to_fsdp
from fairseq2.recipe.base import RecipeContext
from fairseq2.recipe.config import ReferenceModelSection
from fairseq2.recipe.internal.config import _get_config_section
from fairseq2.recipe.internal.model import _ModelHolder
from fairseq2.recipe.internal.reference_model import _ReferenceModelBootstrapper
from fairseq2.recipe.trainer import TrainUnit

from ..sft.recipe import LMSFTRecipe, LMSFTUnit
from .config import LMDistillationConfig
from .hinton import HintonDistillationUnit
from .on_policy import OnPolicyDistillationUnit

_KD_ALGORITHMS: dict[str, type] = {}


class LMDistillationRecipe(LMSFTRecipe):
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

        model_holder = context._resolver.resolve(_ModelHolder, key="model")
        tokenizer = context.get_tokenizer()
        return LMDistillationUnit(dp_model, teacher, config, tokenizer, model_holder)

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


_KD_ALGORITHMS["hinton"] = HintonDistillationUnit
_KD_ALGORITHMS["opd"] = OnPolicyDistillationUnit
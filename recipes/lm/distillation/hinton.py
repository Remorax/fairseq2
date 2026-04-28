# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor
from torch.nn import Module
from typing_extensions import override

from fairseq2.datasets import SequenceBatch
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
from .utils import compute_divergence

if TYPE_CHECKING:
    from fairseq2.data.tokenizers import Tokenizer


class HintonDistillationUnit(LMSFTUnit):
    """Hinton et al. logit distillation: L = (1-α)·L_NLL + α·L_KD.
    From: https://arxiv.org/abs/1503.02531"""

    def __init__(
        self, model: Module, teacher: Module, config: LMDistillationConfig, tokenizer: "Tokenizer", model_holder: Any | None = None
    ) -> None:
        super().__init__(model)
        self._teacher = teacher
        self._alpha = config.hinton_alpha
        self._temperature = config.temperature
        self._divergence = config.divergence
        self._jsd_beta = config.jsd_beta
        self._akl_mu = config.akl_mu
        self._akl_gap = config.akl_gap

    @override
    def prepare_metric_bag(self, metric_bag: MetricBag) -> None:
        add_nll_loss_metric(metric_bag)
        add_seq_batch_metrics(metric_bag)
        metric_bag.add("kd_loss", Mean())

    @override
    def process_batch(
        self, batch: SequenceBatch, metric_bag: MetricBag
    ) -> tuple[Tensor, int]:
        model = cast(CausalLM, self._model)
        teacher = cast(CausalLM, self._teacher)

        input_batch, target_batch = batch.as_auto_regressive()
        seqs, seqs_layout = input_batch.as_input()

        # Student: NLL loss + logits.
        nll_loss, student_logits = model(
            seqs,
            seqs_layout,
            targets=target_batch.seqs,
            target_mask=target_batch.target_mask,
            reduction="sum",
            return_logits=True,
        )

        # Teacher: logits only, no grad.
        with torch.no_grad():
            teacher_logits = teacher(
                seqs,
                seqs_layout,
                return_logits=True,
            )

        if target_batch.target_mask is not None:
            mask = target_batch.target_mask.bool()
            student_logits = student_logits[mask]   # (num_targets, vocab)
            teacher_logits = teacher_logits[mask]   # (num_targets, vocab)

        # Scale logits by temperature then compute divergence.
        # Rescale by T² to restore gradient magnitudes (Hinton et al. convention).
        kd_loss = compute_divergence(
            student_logits / self._temperature,
            teacher_logits / self._temperature,
            self._divergence,
            self._jsd_beta,
            self._akl_mu,
            self._akl_gap,
        ) * (self._temperature ** 2)

        loss = (1.0 - self._alpha) * nll_loss + self._alpha * kd_loss

        n = target_batch.num_target_elements
        update_nll_loss_metric(metric_bag, nll_loss, num_targets=n)
        metric_bag.get("kd_loss", Mean).update(float(kd_loss.detach() / n), weight=n)
        update_seq_batch_metrics(metric_bag, target_batch)

        return loss, n

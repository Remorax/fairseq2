# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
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
    compute_veto_divergence,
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
    
    From: https://arxiv.org/abs/2306.13649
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
        self._divergence = config.divergence
        self._jsd_beta = config.jsd_beta
        self._akl_mu = config.akl_mu
        self._akl_gap = config.akl_gap
        self._lambda = config.opd_lambda
        self._num_rollouts = config.num_rollouts
        self._max_gen_len = config.max_gen_len
        self._temperature = config.temperature
        self._use_vllm = config.use_vllm
        self._rollout_every_n_steps = config.rollout_every_n_steps
        self._val_skip_rollout = config.val_skip_rollout
        self._kd_chunk_size = config.kd_chunk_size
        self._cached_rollout_batch: SequenceBatch | None = None
        self._rollout_cache_age: int = 0  # on-policy KD steps since last generation

        self._use_veto = config.use_veto
        self._veto_beta = config.veto_beta
        self._veto_beta_decay = config.veto_beta_decay
        self._num_steps: int | None = config.regime.num_steps
        self._step_nr: int = 0

        vocab_info = tokenizer.vocab_info
        self._pad_idx: int = vocab_info.pad_idx if vocab_info.pad_idx is not None else 0

        if self._use_vllm:
            # Resolve the student's HuggingFace model name for vLLM init.
            model_name = config.vllm_model
            if model_name is None:
                card = get_asset_store().maybe_retrieve_card(config.model.name)
                if card is None:
                    raise ValueError(
                        f"Cannot find asset card for '{config.model.name}' to infer vLLM model name."
                    )
                model_name = card.field("checkpoint").as_(str).removeprefix("hg://")

            self._vllm_model_name: str = model_name
            self._vllm_gpu_utilization: float = config.vllm_gpu_utilization
            self._vllm_max_model_len: int = config.vllm_max_model_len
            self._vllm_engine: object | None = None  # lazy: initialized on first rollout call

            # Needed to convert FSDP params → HF format for weight sync.
            self._model_config: Any | None = model_holder.config if model_holder is not None else None  # type: ignore[union-attr]
            self._model_family_name: str = model_holder.family.name if model_holder is not None else ""  # type: ignore[union-attr]
        else:
            self._generator: object = SamplingSequenceGenerator(
                model=cast(CausalLM, model),
                vocab_info=vocab_info,
                sampler=TopPSampler(p=1.0),
                num_gens=config.num_rollouts,
                max_gen_len=config.max_gen_len,
                temperature=config.temperature,
                echo_prompt=False,
            )

    @override
    def prepare_metric_bag(self, metric_bag: MetricBag) -> None:
        add_nll_loss_metric(metric_bag)
        add_seq_batch_metrics(metric_bag)
        metric_bag.add("kd_loss", Mean())

    @override
    def set_step_nr(self, step_nr: int) -> None:
        self._step_nr = step_nr

    def _current_veto_beta(self) -> float:
        if not self._veto_beta_decay or not self._num_steps:
            return self._veto_beta
        # Linear decay from veto_beta at step 0 to 0 at step num_steps.
        frac = max(0.0, 1.0 - self._step_nr / self._num_steps)
        return self._veto_beta * frac

    @override
    def process_batch(
        self, batch: SequenceBatch, metric_bag: MetricBag
    ) -> tuple[Tensor, int]:
        dataset_batch = batch
        is_training = self._model.training

        if not is_training and self._val_skip_rollout:
            # Validation: reuse last cached training rollout to avoid waking vLLM.
            if self._cached_rollout_batch is not None:
                return self._compute_kd_loss(self._cached_rollout_batch, metric_bag)
            else:
                return self._compute_nll_loss(dataset_batch, metric_bag)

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

    def get_eval_rollout_batch(self, batch: SequenceBatch) -> SequenceBatch | None:
        """Return a rollout batch for validation.

        If val_skip_rollout is True, returns the cached batch from the last
        training step (no generation, no vLLM wake-up). Otherwise generates
        fresh rollouts from the validation batch's prompts.
        Returns None if val_skip_rollout is True but no rollout has been
        cached yet (i.e. validation runs before any training step).
        """
        if self._val_skip_rollout:
            return self._cached_rollout_batch
        return self._make_onpolicy_batch(batch)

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
                rollouts = generate_with_vllm(engine, prompt_seqs, prompt_lens, self._num_rollouts, self._max_gen_len, self._temperature)
            finally:
                engine.sleep(level=1)  # type: ignore[attr-defined]
                torch.cuda.empty_cache()  # flush vLLM's reserved-but-inactive CUDA pages
                if dist.is_initialized():
                    dist.barrier()  # resync ranks before FSDP forward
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

        seq_lens = torch.tensor(list(batch.seq_lens), device=target_mask.device, dtype=torch.long)
        has_target = target_mask.bool()
        first_true = torch.where(has_target.any(dim=1), has_target.int().argmax(dim=1), seq_lens)
        prompt_lens = [int(l) for l in first_true.tolist()]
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

        # Pad to max_p + max_gen_len, synced across DP ranks. Identical tensor
        # shapes on every rank eliminate FSDP allgather skew during the KD forward.
        max_p = prompt_seqs.size(1)
        if dist.is_initialized():
            m = torch.tensor([max_p], device=device)
            dist.all_reduce(m, op=dist.ReduceOp.MAX)
            max_p = int(m.item())
        max_len = max_p + self._max_gen_len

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
        """KD divergence loss on `batch` (typically rollout sequences). Grad flows.

        When kd_chunk_size > 0, processes the batch in sub-batches to bound peak
        memory when num_rollouts > 1 inflates the batch to B*R sequences.

        Three memory / correctness techniques are combined:
        - Backward-in-loop: call backward() on all but the last iteration
          immediately so each chunk's activation-checkpoint graph is freed before
          the next chunk starts. Only the last iteration's loss is returned for
          the trainer's backward().
        - Offload: del the full student logit tensor (B,S,V) after boolean masking,
          then empty_cache() before the teacher forward.  IndexBackward (bool mask)
          does not save the input data in saved_tensors, so the del truly frees the
          large allocation and gives the teacher FSDP layer-unshard room to succeed.
        - Cross-rank chunk-count sync: token-budget packing produces different
          per-rank batch sizes, which with num_rollouts > 1 translates to different
          per-rank chunk counts, which desyncs FSDP allgathers and triggers the
          NCCL watchdog. All ranks all_reduce(MAX) their local chunk count and
          loop that many times; ranks with fewer real chunks replay the last
          chunk with a zero-scaled loss so FSDP collectives match globally.
        """
        model = cast(CausalLM, self._model)
        teacher = cast(CausalLM, self._teacher)

        input_batch, target_batch = batch.as_auto_regressive()
        n = target_batch.num_target_elements

        def _forward_chunk(
            chunk_input: SequenceBatch,
            chunk_target: SequenceBatch,
        ) -> Tensor:
            c_seqs, c_layout = chunk_input.as_input()

            c_student_full = model(c_seqs, c_layout)
            if chunk_target.target_mask is not None:
                c_mask = chunk_target.target_mask.bool()
                c_student = c_student_full[c_mask]
            else:
                c_student = c_student_full.view(-1, c_student_full.size(-1))
            del c_student_full

            with torch.no_grad():
                c_teacher_full = teacher(c_seqs, c_layout)
                if chunk_target.target_mask is not None:
                    c_teacher = c_teacher_full[c_mask]
                else:
                    c_teacher = c_teacher_full.view(-1, c_teacher_full.size(-1))
                del c_teacher_full

            if self._use_veto:
                return compute_veto_divergence(
                    c_student, c_teacher, self._divergence, self._current_veto_beta(),
                    self._akl_mu, self._akl_gap,
                )
            return compute_divergence(
                c_student, c_teacher, self._divergence, self._jsd_beta, self._akl_mu, self._akl_gap
            )

        chunk_size = self._kd_chunk_size
        if chunk_size > 0:
            chunks_list = list(self._iter_chunks(batch, chunk_size))
        else:
            chunks_list = [batch]
        if not chunks_list:
            chunks_list = [batch]
        local_n_chunks = len(chunks_list)

        if dist.is_initialized():
            n_t = torch.tensor([local_n_chunks], device=batch.seqs.device, dtype=torch.long)
            dist.all_reduce(n_t, op=dist.ReduceOp.MAX)
            global_n_chunks = int(n_t.item())
        else:
            global_n_chunks = local_n_chunks

        kd_loss_total = 0.0
        kd_loss: Tensor | None = None
        for i in range(global_n_chunks):
            is_real = i < local_n_chunks
            chunk = chunks_list[i] if is_real else chunks_list[-1]
            c_input, c_target = chunk.as_auto_regressive()
            chunk_loss = _forward_chunk(c_input, c_target)
            if is_real:
                kd_loss_total += float(chunk_loss.detach())
            contribution = chunk_loss if is_real else chunk_loss * 0.0
            if i < global_n_chunks - 1:
                contribution.backward()  # free this chunk's activation graph immediately
            else:
                kd_loss = contribution    # trainer calls backward() on the last iteration

        assert kd_loss is not None
        metric_bag.get("kd_loss", Mean).update(kd_loss_total / n, weight=n)

        update_seq_batch_metrics(metric_bag, target_batch)
        torch.cuda.empty_cache()
        return kd_loss, n

    def _iter_chunks(self, batch: SequenceBatch, chunk_size: int):
        """Yield sub-batches of `chunk_size` sequences from `batch`."""
        total = batch.batch_size
        seqs = batch.seqs
        seq_lens = list(batch.seq_lens)
        target_mask = batch.target_mask
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            chunk_mask = target_mask[start:end] if target_mask is not None else None
            yield SequenceBatch(seqs[start:end], seq_lens[start:end], target_mask=chunk_mask)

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


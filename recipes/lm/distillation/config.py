# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass, field

from fairseq2.recipe.config import ReferenceModelSection

from ..sft.config import LMSFTConfig


@dataclass(kw_only=True)
class LMDistillationConfig(LMSFTConfig):
    teacher_model: ReferenceModelSection = field(
        default_factory=lambda: ReferenceModelSection(name="llama3_2_1b")
    )

    kd_algorithm: str = "hinton"
    """Which KD algorithm to use ('hinton' or 'opd')."""

    # ── General KD params (shared across algorithms) ──────────────────────────
    temperature: float = 1.0
    """Softmax temperature applied to logits before computing the KD divergence."""

    divergence: str = "forward_kl"
    """Divergence to minimise: 'forward_kl', 'reverse_kl', or 'jsd'."""

    jsd_beta: float = 0.5
    """Beta coefficient for JSD(beta); interpolates between forward KL (beta→1) and reverse KL (beta→0)."""

    akl_mu: float = 0.5
    """Head-mass threshold for AKL: head = smallest top-k of teacher whose cumulative prob ≥ akl_mu."""

    akl_gap: str = "abs"
    """Point-wise gap function for AKL: 'abs' for |p-q| (paper default) or 'sq' for (p-q)²."""

    num_rollouts: int = 1
    """Number of rollouts (or hypotheses) to generate per prompt."""

    max_gen_len: int = 256
    """Maximum number of tokens to generate per rollout."""

    # ── Hinton-specific ───────────────────────────────────────────────────────
    # From: https://arxiv.org/abs/1503.02531
    hinton_alpha: float = 0.5
    """Weight of the KD loss. Final loss = (1 - hinton_alpha) * NLL + hinton_alpha * KD."""

    # ── On-policy distillation (OPD) ─────────────────────────────────────────
    # From: https://arxiv.org/abs/2306.13649
    opd_lambda: float = 0.5
    """Fraction of steps that use student rollouts (on-policy). 0 = always dataset, 1 = always on-policy."""

    rollout_every_n_steps: int = 1
    """Regenerate rollouts every N on-policy steps; steps in between reuse cached rollouts."""

    # ── Veto (reformulated KD target) ─────────────────────────────────────────
    # From: https://arxiv.org/abs/2601.07155v1
    use_veto: bool = False
    """If True, replace the teacher distribution with Q ∝ exp(z_T + beta*z_S) as the KD target.
    Only meaningful when divergence is 'forward_kl' or 'reverse_kl'."""

    veto_beta: float = 0.5
    """Initial value of the veto coefficient beta (mixes student logits into the target)."""

    veto_beta_decay: bool = False
    """If True, linearly decay veto_beta to 0 over regime.num_steps training steps."""

    # ── vLLM generation ───────────────────────────────────────────────────────
    use_vllm: bool = False
    """Use a vLLM engine for rollout generation instead of fairseq2-native sampling."""

    vllm_model: str | None = None
    """HuggingFace model name for the vLLM engine. If None, inferred from the student asset card."""

    vllm_gpu_utilization: float = 0.4
    """GPU memory fraction for vLLM KV cache."""

    vllm_max_model_len: int = 4096
    """Maximum sequence length (prompt + generation) for vLLM."""

    val_skip_rollout: bool = True
    """If True, validation reuses the last cached training rollout instead of generating new ones.
    Prevents vLLM from waking up during validation, avoiding OOM when GPU memory is nearly full."""

    kd_chunk_size: int = 0
    """Number of sequences per forward pass in _compute_kd_loss. 0 = no chunking (single pass).
    Set to the per-rank dataset batch size to keep peak memory independent of num_rollouts."""

    eval_metrics: list[str] = field(default_factory=list)
    """Metrics to compute on the validation set via generation. Choices: recall, em, lang, judge. Empty = disabled."""

    eval_max_gen_len: int = 512
    """Max tokens to generate per example when eval_metrics is enabled."""

    eval_judge_prompt: str = ""
    """Prompt template for the LLM judge (only used when 'judge' is in eval_metrics).
    Must be a `.format()` template accepting `question`, `reference`, `model_response` keys."""


@dataclass(kw_only=True)
class HintonDistillationConfig(LMDistillationConfig):
    """Hinton distillation preset: sensible defaults for offline logit distillation."""

    kd_algorithm: str = "hinton"
    temperature: float = 2.0  # Hinton convention: higher T softens distributions


@dataclass(kw_only=True)
class OnPolicyDistillationConfig(LMDistillationConfig):
    """On-policy distillation (GKD) preset."""

    kd_algorithm: str = "opd"
    divergence: str = "reverse_kl"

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

    # ── Hinton distillation ───────────────────────────────────────────────────
    hinton_alpha: float = 0.5
    """Weight of the KD loss. Final loss = (1 - hinton_alpha) * NLL + hinton_alpha * KD."""

    hinton_temperature: float = 2.0
    """Softmax temperature for teacher and student logits in the KD loss."""

    # ── On-Policy Distillation (GKD) ─────────────────────────────────────────
    opd_lambda: float = 0.5
    """Fraction of steps that use student rollouts (on-policy). 0 = always dataset, 1 = always on-policy."""

    opd_divergence: str = "reverse_kl"
    """Divergence to minimise: 'forward_kl', 'reverse_kl', or 'jsd'."""

    opd_jsd_beta: float = 0.5
    """Beta coefficient for JSD(beta); interpolates between forward KL (beta→1) and reverse KL (beta→0)."""

    opd_num_rollouts: int = 1
    """Number of student rollouts to generate per prompt."""

    opd_max_gen_len: int = 256
    """Maximum number of tokens to generate per rollout."""

    opd_use_vllm: bool = False
    """Use a vLLM engine for rollout generation instead of fairseq2-native sampling."""

    opd_vllm_model: str | None = None
    """HuggingFace model name for the vLLM engine. If None, inferred from the student asset card's checkpoint field (strips 'hg://' prefix)."""

    opd_vllm_gpu_utilization: float = 0.4
    """GPU memory fraction for vLLM KV cache, between 0 and 1. Keep low enough to leave room for FSDP model shards and gradients on the same GPU."""

    opd_vllm_max_model_len: int = 4096
    """Maximum sequence length (prompt + generation) for vLLM. Determines KV cache size; set to max_seq_len + opd_max_gen_len, not the model's native max."""

    opd_rollout_every_n_steps: int = 1
    """Generate student rollouts every N training steps. Steps in between fall back to dataset responses. Set >1 to trade some on-policy-ness for speed (useful when weight sync + generation is expensive)."""

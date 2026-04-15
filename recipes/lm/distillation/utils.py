# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared utilities for on-policy KD algorithms.

Exportable building blocks so that future OPD variants can reuse generation,
weight-sync, and divergence logic without copying code.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module

from fairseq2.generation.sampling import SamplingSequenceGenerator
from fairseq2.nn import BatchLayout

if TYPE_CHECKING:
    pass


# ── Divergence functions ──────────────────────────────────────────────────────


def _forward_kl(student_log_probs: Tensor, teacher_probs: Tensor) -> Tensor:
    """KL(teacher || student): cross-entropy of teacher soft targets onto student.
    Summed over all target token positions."""
    return -(teacher_probs * student_log_probs).sum()


def _reverse_kl(
    student_log_probs: Tensor, student_probs: Tensor, teacher_log_probs: Tensor
) -> Tensor:
    """KL(student || teacher): summed over all target token positions."""
    return (student_probs * (student_log_probs - teacher_log_probs)).sum()


def _jsd(
    student_log_probs: Tensor,
    student_probs: Tensor,
    teacher_log_probs: Tensor,
    teacher_probs: Tensor,
    beta: float,
) -> Tensor:
    """JSD(beta)(teacher || student) = beta*KL(teacher||M) + (1-beta)*KL(student||M)
    where M = beta*teacher + (1-beta)*student.  Summed over all target token positions."""
    M = beta * teacher_probs + (1.0 - beta) * student_probs
    log_M = M.clamp(min=1e-12).log()
    kl_t = (teacher_probs * (teacher_log_probs - log_M)).sum()
    kl_s = (student_probs * (student_log_probs - log_M)).sum()
    return beta * kl_t + (1.0 - beta) * kl_s


def compute_divergence(
    student_logits: Tensor,
    teacher_logits: Tensor,
    divergence: str,
    jsd_beta: float,
) -> Tensor:
    """Route (student_logits, teacher_logits) → scalar divergence loss.

    Args:
        student_logits: (N, V) raw logits at target positions, requires_grad=True
        teacher_logits: (N, V) raw logits at target positions, no_grad
        divergence:     'forward_kl' | 'reverse_kl' | 'jsd'
        jsd_beta:       interpolation coefficient for JSD (ignored otherwise)
    """
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits.float(), dim=-1)
    teacher_probs = teacher_log_probs.exp()

    if divergence == "forward_kl":
        return _forward_kl(student_log_probs, teacher_probs)
    elif divergence == "reverse_kl":
        student_probs = student_log_probs.exp()
        return _reverse_kl(student_log_probs, student_probs, teacher_log_probs)
    elif divergence == "jsd":
        student_probs = student_log_probs.exp()
        return _jsd(student_log_probs, student_probs, teacher_log_probs, teacher_probs, jsd_beta)
    else:
        raise ValueError(
            f"Unknown divergence '{divergence}'. Choose from: forward_kl, reverse_kl, jsd"
        )


# ── Generation utilities ──────────────────────────────────────────────────────


def generate_with_fs2(
    generator: SamplingSequenceGenerator,
    prompt_seqs: Tensor,     # (B, P_max) padded
    prompt_lens: list[int],  # actual lengths
    model: Module,           # to restore train mode after generation
) -> list[list[Tensor]]:
    """Run fairseq2 sampling generator; restore model.train() afterwards.

    Returns list[B] of list[num_rollouts] of 1-D generated token id tensors.
    """
    prompt_layout = BatchLayout.of(prompt_seqs, prompt_lens)
    output = generator(prompt_seqs, prompt_layout)
    model.train()  # generator calls model.eval() — restore for subsequent training
    # Clone to escape no_grad: hyp.seq tensors are created under no_grad
    # inside the generator and cannot be saved for backward.
    return [
        [torch.empty_like(hyp.seq).copy_(hyp.seq) for hyp in hyps]
        for hyps in output.hypotheses
    ]


def generate_with_vllm(
    engine: object,
    prompt_seqs: Tensor,     # (B, P_max) padded
    prompt_lens: list[int],  # actual lengths
    num_rollouts: int,
    max_gen_len: int,
) -> list[list[Tensor]]:
    """Run vLLM generation using prompt token ids.

    The engine must already be awake with KV cache allocated.
    Returns list[B] of list[num_rollouts] of 1-D generated token id tensors.
    """
    from vllm import SamplingParams  # type: ignore[import]

    sampling_params = SamplingParams(temperature=1.0, max_tokens=max_gen_len, n=num_rollouts)
    prompts = [prompt_seqs[i, :l].tolist() for i, l in enumerate(prompt_lens)]

    outputs = engine.generate(  # type: ignore[attr-defined]
        prompts=prompts, sampling_params=sampling_params, use_tqdm=False
    )

    device = prompt_seqs.device
    return [
        [torch.tensor(out.token_ids, dtype=torch.long, device=device) for out in req.outputs]
        for req in outputs
    ]


# ── vLLM engine management ────────────────────────────────────────────────────


def create_vllm_engine(
    model_name: str,
    gpu_utilization: float,
    max_model_len: int,
    max_num_batched_tokens: int = 8192,
) -> object:
    """Create a vLLM LLM engine pinned to this rank's GPU, then put it to sleep.

    vLLM v1 spawns an EngineCore subprocess via multiprocessing.spawn.  That
    subprocess inherits the parent's environment at spawn time.  Two env
    variables need to be patched before the spawn:

    1. CUDA_VISIBLE_DEVICES — restricted to LOCAL_RANK so each training rank's
       vLLM subprocess lands on its own physical GPU rather than all defaulting
       to device 0.

    2. torch.distributed env vars (RANK, WORLD_SIZE, MASTER_ADDR, etc.) — the
       vLLM worker tries to initialise its own process group; if it inherits
       torchrun's values it will attempt to join the *training* group and hang
       waiting for other ranks that will never respond.  Clearing them lets
       vLLM form a clean single-rank group for its own use.

    Both sets of variables are restored after LLM() returns.
    The engine is immediately put to sleep (level=1) so GPU memory is freed
    until the first rollout call.
    """
    from vllm import LLM  # type: ignore[import]

    # Release PyTorch's caching allocator pages back to the CUDA driver so the
    # vLLM subprocess (fresh CUDA context) can see them as free memory.
    # During FSDP setup the full teacher model is temporarily resident on rank 0
    # before sharding; those ~14 GB of pages stay cached even after sharding.
    torch.cuda.empty_cache()

    # env vars that must be hidden from the vLLM subprocess
    _DIST_VARS = (
        "RANK", "LOCAL_RANK", "WORLD_SIZE",
        "MASTER_ADDR", "MASTER_PORT",
        "TORCHELASTIC_USE_AGENT_STORE",
        "TORCHELASTIC_WORKER_ID",
        "TORCHELASTIC_RESTART_COUNT",
        "TORCHELASTIC_MAX_RESTARTS",
        "TORCHELASTIC_RUN_ID",
    )

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    # snapshot & patch
    saved: dict[str, str] = {}
    for key in _DIST_VARS:
        val = os.environ.pop(key, None)
        if val is not None:
            saved[key] = val
    orig_cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(local_rank)

    try:
        engine = LLM(
            model=model_name,
            dtype="bfloat16",
            gpu_memory_utilization=gpu_utilization,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,  # caps peak prefill VRAM
            enforce_eager=True,        # no CUDA graphs — avoids extra memory overhead
            enable_sleep_mode=True,    # weights/KV cache can be offloaded between rollouts
            enable_prefix_caching=True,
            tensor_parallel_size=1,
            skip_tokenizer_init=True,  # we pass token IDs directly, never strings
            disable_log_stats=True,    # suppress per-iteration throughput logs
        )
    finally:
        # restore CUDA_VISIBLE_DEVICES
        if orig_cuda_vis is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = orig_cuda_vis
        else:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        # restore distributed env vars
        os.environ.update(saved)

    engine.sleep(level=1)  # type: ignore[attr-defined]
    return engine


def sync_student_weights_to_vllm(
    engine: object,
    model: Module,
    model_family_name: str,
    model_config: Any,
) -> None:
    """Sync current FSDP student weights into the vLLM engine.

    Gathers FSDPv2 DTensor parameters across all ranks (collective), converts
    from fairseq2 to HuggingFace parameter layout, and loads into vLLM's
    model runner.  Call after engine.wake_up(tags=["weights"]) and before
    engine.wake_up(tags=["kv_cache"]).
    """
    from torch.distributed.tensor import DTensor
    from fairseq2.models.hg import get_hugging_face_converter

    # Gather full student params — collective across FSDP ranks.
    full_sd: dict[str, Tensor] = {
        name: (param.full_tensor().detach() if isinstance(param, DTensor) else param.detach())
        for name, param in model.named_parameters()
    }

    # Rename keys and fix RoPE layout from fairseq2 → HuggingFace format.
    converter = get_hugging_face_converter(model_family_name)
    hg_sd = converter.to_hg_state_dict(full_sd, model_config)

    runner = engine.llm_engine.model_executor.driver_worker.model_runner  # type: ignore[attr-defined]
    runner.model.load_weights(((k, v) for k, v in hg_sd.items()))

    del full_sd, hg_sd
    torch.cuda.empty_cache()

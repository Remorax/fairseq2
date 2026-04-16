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

import logging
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

def _silence_vllm_loggers() -> None:
    """Silence all vLLM loggers registered so far.

    vLLM calls init_logger(__name__) in each submodule, creating individual
    Logger objects that ignore a level set on the "vllm" parent before import.
    This iterates the live logger registry and sets every vllm.* logger to
    ERROR so only genuine failures are shown.
    """
    for name, obj in logging.Logger.manager.loggerDict.items():
        if name.startswith("vllm") and isinstance(obj, logging.Logger):
            obj.setLevel(logging.ERROR)
    logging.getLogger("vllm").setLevel(logging.ERROR)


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
    from vllm.inputs.data import TokensPrompt

    sampling_params = SamplingParams(temperature=1.0, max_tokens=max_gen_len, n=num_rollouts)
    prompts = [TokensPrompt(prompt_token_ids=prompt_seqs[i, :l].tolist()) for i, l in enumerate(prompt_lens)]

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

    With VLLM_ENABLE_V1_MULTIPROCESSING=0 (InprocClient mode), vLLM runs in
    the same process as the training rank.  Two problems must be solved:

    1. GPU device selection — UniProcExecutor._distributed_args() computes
       local_rank from device_config.device, which is always "cuda" (no index),
       so it defaults to 0 for every training rank.  All 8 ranks would load
       their vLLM model on GPU 0 simultaneously → OOM.  We monkey-patch
       _distributed_args() to return the correct LOCAL_RANK so each rank's
       vLLM engine lands on its own GPU.

    2. torch.distributed env vars (RANK, WORLD_SIZE, MASTER_ADDR, etc.) — the
       vLLM worker tries to initialise its own process group; if it inherits
       torchrun's values it will attempt to join the training group and hang.
       We clear them so vLLM forms a clean single-rank group for its own use.

    Both patches are restored after LLM() returns.
    The engine is immediately put to sleep (level=1) so GPU memory is freed
    until the first rollout call.

    Note: VLLM_ENABLE_V1_MULTIPROCESSING=1 (subprocess mode) would allow
    CUDA_VISIBLE_DEVICES to correctly isolate each rank's GPU — but subprocess
    mode serialises apply_model() arguments via msgpack IPC, which cannot
    handle Python lambdas/closures.  InprocClient avoids this serialisation.
    """
    from vllm import LLM  # type: ignore[import]
    from vllm.v1.executor.uniproc_executor import UniProcExecutor  # type: ignore[import]

    # Release PyTorch's caching allocator pages back to the CUDA driver.
    # During FSDP setup the full teacher model is temporarily resident on rank 0
    # before sharding; those cached pages would otherwise inflate vLLM's
    # available-memory estimate.
    torch.cuda.empty_cache()

    # env vars that must be hidden from vLLM's distributed init.
    # VLLM_ENABLE_V1_MULTIPROCESSING=1 (the default) makes vLLM spawn a
    # subprocess EngineCore via SyncMPClient, which requires IPC serialization
    # for apply_model() calls — lambdas/closures can't cross that boundary.
    # Setting it to 0 forces InprocClient (same-process engine), which lets
    # apply_model() call the lambda directly.  enable_sleep_mode is designed
    # for exactly this in-process training+inference use case.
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

    # snapshot & patch env vars
    saved: dict[str, str] = {}
    for key in _DIST_VARS:
        val = os.environ.pop(key, None)
        if val is not None:
            saved[key] = val
    orig_v1_mp = os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    # Patch UniProcExecutor._distributed_args to return the correct GPU index.
    # In InprocClient mode the CUDA context is already initialised before
    # LLM() is called, so CUDA_VISIBLE_DEVICES changes have no effect.
    # _distributed_args() infers local_rank from device_config.device which is
    # always "cuda" (no index) → always 0.  We override it to inject the
    # training rank's LOCAL_RANK so vLLM calls set_device(local_rank) and
    # loads its model on the correct GPU.
    orig_distributed_args = UniProcExecutor._distributed_args

    def _patched_distributed_args(self):  # type: ignore[no-untyped-def]
        init_method, rank, _ = orig_distributed_args(self)
        return init_method, rank, local_rank

    UniProcExecutor._distributed_args = _patched_distributed_args  # type: ignore[method-assign]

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
        # Silence all vLLM loggers now that they've been registered by LLM().
        _silence_vllm_loggers()
        # restore monkey-patch
        UniProcExecutor._distributed_args = orig_distributed_args  # type: ignore[method-assign]
        # restore VLLM_ENABLE_V1_MULTIPROCESSING
        if orig_v1_mp is not None:
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = orig_v1_mp
        else:
            os.environ.pop("VLLM_ENABLE_V1_MULTIPROCESSING", None)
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
    # Strip ._checkpoint_wrapped_module. from keys: activation checkpointing
    # (CheckpointWrapper) inserts this attribute between layer indices and the
    # actual layer module, but to_hg_state_dict expects clean fairseq2 keys.
    full_sd: dict[str, Tensor] = {
        name.replace("._checkpoint_wrapped_module.", "."):
        (param.full_tensor().detach() if isinstance(param, DTensor) else param.detach())
        for name, param in model.named_parameters()
    }

    # Rename keys and fix RoPE layout from fairseq2 → HuggingFace format.
    converter = get_hugging_face_converter(model_family_name)
    hg_sd = converter.to_hg_state_dict(full_sd, model_config)

    # vLLM v1 (>= 0.7): use apply_model() — takes a callable that receives the
    # nn.Module and runs inside the engine's worker context.
    # Earlier vLLM: fall back to the driver_worker path.
    hg_items = list(hg_sd.items())
    del full_sd, hg_sd

    if hasattr(engine, "apply_model"):  # type: ignore[attr-defined]
        engine.apply_model(lambda m: m.load_weights(iter(hg_items)))  # type: ignore[attr-defined]
    else:
        runner = engine.llm_engine.model_executor.driver_worker.model_runner  # type: ignore[attr-defined]
        runner.model.load_weights(iter(hg_items))

    del hg_items
    torch.cuda.empty_cache()

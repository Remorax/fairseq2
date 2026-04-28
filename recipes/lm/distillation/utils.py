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

import heapq
import logging
import os
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module

from fairseq2.datasets import SequenceBatch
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
    Per-token (summed over vocab); shape (N,)."""
    return -(teacher_probs * student_log_probs).sum(dim=-1)


def _reverse_kl(
    student_log_probs: Tensor, student_probs: Tensor, teacher_log_probs: Tensor
) -> Tensor:
    """KL(student || teacher); per-token (summed over vocab); shape (N,)."""
    return (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1)


def _jsd(
    student_log_probs: Tensor,
    student_probs: Tensor,
    teacher_log_probs: Tensor,
    teacher_probs: Tensor,
    beta: float,
) -> Tensor:
    """JSD(beta)(teacher || student) = beta*KL(teacher||M) + (1-beta)*KL(student||M)
    where M = beta*teacher + (1-beta)*student.  Per-token (summed over vocab); shape (N,)."""
    M = beta * teacher_probs + (1.0 - beta) * student_probs
    log_M = M.clamp(min=1e-12).log()
    kl_t = (teacher_probs * (teacher_log_probs - log_M)).sum(dim=-1)
    kl_s = (student_probs * (student_log_probs - log_M)).sum(dim=-1)
    return beta * kl_t + (1.0 - beta) * kl_s


def _adaptive_kl(
    student_log_probs: Tensor,
    student_probs: Tensor,
    teacher_log_probs: Tensor,
    teacher_probs: Tensor,
    mu: float,
    gap: str,
) -> Tensor:
    """Adaptive KL (Wu et al., https://arxiv.org/abs/2404.02657).

    Per-token convex combination of FKL and RKL whose weights are determined by
    the head-vs-tail point-wise gap of the teacher distribution.  The "head" is
    the smallest top-k of teacher probs whose cumulative mass reaches `mu`.
    Weights are stop-grad: gradient flows only through FKL/RKL.
    """
    # Head mask M: 1 on the smallest top-k positions of teacher probs whose
    # cumulative mass ≥ mu.  Position i is in head iff prefix-mass before i < mu.
    sorted_probs, sorted_idx = teacher_probs.sort(dim=-1, descending=True)
    in_head_sorted = (sorted_probs.cumsum(dim=-1) - sorted_probs) < mu
    M = torch.zeros_like(teacher_probs).scatter_(
        -1, sorted_idx, in_head_sorted.to(teacher_probs.dtype)
    )

    with torch.no_grad():
        diff = teacher_probs - student_probs
        if gap == "abs":
            point_gap = diff.abs()
        elif gap == "sq":
            point_gap = diff * diff
        else:
            raise ValueError(f"Unknown akl_gap '{gap}'. Choose from: abs, sq")
        g_head = (M * point_gap).sum(dim=-1)
        g_tail = point_gap.sum(dim=-1) - g_head
        denom = (g_head + g_tail).clamp(min=1e-12)
        w_head = g_head / denom
        w_tail = g_tail / denom

    fkl = _forward_kl(student_log_probs, teacher_probs)
    rkl = _reverse_kl(student_log_probs, student_probs, teacher_log_probs)
    return (w_head * fkl + w_tail * rkl).sum()


def compute_veto_divergence(
    student_logits: Tensor,
    teacher_logits: Tensor,
    divergence: str,
    beta: float,
    akl_mu: float = 0.5,
    akl_gap: str = "abs",
) -> Tensor:
    """Veto divergence: uses Q ∝ exp(z_T + beta*z_S) as the KD target.

    Grad flows through `student_logits` only via the outer log-prob term; the
    mixed-target Q treats z_S as stop-grad (detached) so it acts as a fixed
    target per token, matching the algorithm's 'adaptive vetoing' semantics.
    Reuses the already-computed (student_logits, teacher_logits) — no extra
    model forward is needed.
    """
    # Upcast to fp32 (same reason as compute_divergence: 128K-vocab bf16
    # log_softmax accumulates significant error). log Q uses detached student
    # logits so Q is a stop-grad target; gradient flows only through
    # student_log_probs.
    log_q = F.log_softmax(
        teacher_logits.float() + beta * student_logits.detach().float(), dim=-1
    )
    q_probs = log_q.exp()
    student_log_probs = F.log_softmax(student_logits.float(), dim=-1)

    if divergence == "forward_kl":
        # KL(Q || P_theta): only the cross-entropy term has nonzero grad wrt theta.
        return _forward_kl(student_log_probs, q_probs).sum()
    elif divergence == "reverse_kl":
        student_probs = student_log_probs.exp()
        return _reverse_kl(student_log_probs, student_probs, log_q).sum()
    elif divergence == "akl":
        student_probs = student_log_probs.exp()
        return _adaptive_kl(student_log_probs, student_probs, log_q, q_probs, akl_mu, akl_gap)
    else:
        raise ValueError(
            f"Veto supports 'forward_kl', 'reverse_kl', or 'akl', got '{divergence}'."
        )


def compute_divergence(
    student_logits: Tensor,
    teacher_logits: Tensor,
    divergence: str,
    jsd_beta: float,
    akl_mu: float = 0.5,
    akl_gap: str = "abs",
) -> Tensor:
    """Route (student_logits, teacher_logits) → scalar divergence loss.

    Args:
        student_logits: (N, V) raw logits at target positions, requires_grad=True
        teacher_logits: (N, V) raw logits at target positions, no_grad
        divergence:     'forward_kl' | 'reverse_kl' | 'jsd' | 'akl'
        jsd_beta:       interpolation coefficient for JSD (ignored otherwise)
        akl_mu:         head-mass threshold for AKL (ignored otherwise)
        akl_gap:        point-wise gap function for AKL: 'abs' or 'sq' (ignored otherwise)
    """
    # Upcast both to fp32 before softmax. With a 128K Llama vocab, bf16 log_softmax
    # accumulates significant error in logsumexp; asymmetric precision (student bf16,
    # teacher fp32) also biases the gradient of reverse-KL / JSD.
    student_log_probs = F.log_softmax(student_logits.float(), dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits.float(), dim=-1)
    teacher_probs = teacher_log_probs.exp()

    if divergence == "forward_kl":
        return _forward_kl(student_log_probs, teacher_probs).sum()
    elif divergence == "reverse_kl":
        student_probs = student_log_probs.exp()
        return _reverse_kl(student_log_probs, student_probs, teacher_log_probs).sum()
    elif divergence == "jsd":
        student_probs = student_log_probs.exp()
        return _jsd(student_log_probs, student_probs, teacher_log_probs, teacher_probs, jsd_beta).sum()
    elif divergence == "akl":
        student_probs = student_log_probs.exp()
        return _adaptive_kl(student_log_probs, student_probs, teacher_log_probs, teacher_probs, akl_mu, akl_gap)
    else:
        raise ValueError(
            f"Unknown divergence '{divergence}'. Choose from: forward_kl, reverse_kl, jsd, akl"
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
    temperature: float = 1.0,
) -> list[list[Tensor]]:
    """Run vLLM generation using prompt token ids.

    The engine must already be awake with KV cache allocated.
    Returns list[B] of list[num_rollouts] of 1-D generated token id tensors.
    """
    from vllm import SamplingParams  # type: ignore[import]
    from vllm.inputs.data import TokensPrompt

    sampling_params = SamplingParams(temperature=temperature, max_tokens=max_gen_len, n=num_rollouts)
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
    # before sharding; those cached pages would otherwise affect vLLM's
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

    # Snapshot tensor IDs before conversion: to_hg_state_dict mutates full_sd
    # in-place for Q/K projections (RoPE permutation), so those will be new
    # tensor objects in hg_sd and won't match by id().
    fs2_id_to_key: dict[int, str] = {id(v): k for k, v in full_sd.items()}

    # Rename keys and fix RoPE layout from fairseq2 → HuggingFace format.
    converter = get_hugging_face_converter(model_family_name)
    hg_sd = converter.to_hg_state_dict(full_sd, model_config)

    # Audit key mapping using tensor identity: params that weren't modified
    # (non-Q/K) share the same tensor object in hg_sd, so we can recover the
    # exact fs2→hg key rename. Modified params (Q/K RoPE) appear as unmatched
    # on both sides and are paired by count since they're always 1-to-1.
    rename_map: dict[str, str] = {}
    unmatched_hg: list[str] = []
    matched_fs2: set[str] = set()
    for hg_k, hg_v in hg_sd.items():
        fs2_k = fs2_id_to_key.get(id(hg_v))
        if fs2_k is not None:
            matched_fs2.add(fs2_k)
            if fs2_k != hg_k:
                rename_map[fs2_k] = hg_k
        else:
            unmatched_hg.append(hg_k)
    unmatched_fs2 = [k for k in full_sd if k not in matched_fs2]

    assert len(hg_sd) == len(full_sd), (
        f"Parameter count mismatch after conversion: {len(full_sd)} fairseq2 params → {len(hg_sd)} HuggingFace params"
    )

    # vLLM v1 (>= 0.7): use apply_model() — takes a callable that receives the
    # nn.Module and runs inside the engine's worker context.
    # Earlier vLLM: fall back to the driver_worker path.
    hg_items = list(hg_sd.items())
    loaded_keys: list[str] = []

    def _load_and_track(m: Module) -> None:
        consumed = list(hg_items)
        m.load_weights(iter(consumed))
        loaded_keys.extend(k for k, _ in consumed)

    del full_sd, hg_sd

    if hasattr(engine, "apply_model"):  # type: ignore[attr-defined]
        engine.apply_model(_load_and_track)  # type: ignore[attr-defined]
    else:
        runner = engine.llm_engine.model_executor.driver_worker.model_runner  # type: ignore[attr-defined]
        _load_and_track(runner.model)

    assert len(loaded_keys) == len(hg_items), (
        f"Weight transfer incomplete: expected {len(hg_items)} params, loaded {len(loaded_keys)}"
    )

    del hg_items, loaded_keys
    torch.cuda.empty_cache()


# ── Cross-rank batch balancing ────────────────────────────────────────────────


def _karmarkar_karp_partitions(seqlen_list: list[int], k: int) -> list[list[int]]:
    """Equal-size Karmarkar-Karp partitioning — minimizes max partition sum.

    Vendored from verl/utils/seqlen_balancing.py (Apache 2.0, Bytedance).
    Returns k lists of indices, each of the same length; deterministic given
    the same inputs so every rank produces an identical assignment.
    """
    assert len(seqlen_list) % k == 0, f"{len(seqlen_list)} % {k} != 0"

    class _Set:
        def __init__(self) -> None:
            self.sum = 0
            self.items: list[tuple[int, int]] = []

        def add(self, idx: int, val: int) -> None:
            self.items.append((idx, val))
            self.sum += val

        def merge(self, other: "_Set") -> None:
            for idx, val in other.items:
                self.items.append((idx, val))
                self.sum += val

        def __lt__(self, other: "_Set") -> bool:
            if self.sum != other.sum:
                return self.sum < other.sum
            if len(self.items) != len(other.items):
                return len(self.items) < len(other.items)
            return self.items < other.items

    class _State:
        def __init__(self, items: list[tuple[int, int]], k: int) -> None:
            self.k = k
            self.sets = [_Set() for _ in range(k)]
            for i, (idx, v) in enumerate(items):
                self.sets[i].add(idx, v)
            self.sets.sort(reverse=True)

        def merge(self, other: "_State") -> None:
            for i in range(self.k):
                self.sets[i].merge(other.sets[self.k - 1 - i])
            self.sets.sort(reverse=True)

        @property
        def spread(self) -> int:
            return self.sets[0].sum - self.sets[-1].sum

        def __lt__(self, other: "_State") -> bool:
            if self.spread != other.spread:
                return self.spread > other.spread
            return self.sets[0] > other.sets[0]

    sorted_list = sorted([(s, i) for i, s in enumerate(seqlen_list)])
    pq: list[_State] = []
    for off in range(0, len(sorted_list), k):
        items = [(sorted_list[off + i][1], sorted_list[off + i][0]) for i in range(k)]
        heapq.heappush(pq, _State(items, k))
    while len(pq) > 1:
        a = heapq.heappop(pq)
        b = heapq.heappop(pq)
        a.merge(b)
        heapq.heappush(pq, a)
    return [[idx for idx, _ in s.items] for s in pq[0].sets]


def balance_sequences_across_ranks(batch: SequenceBatch) -> SequenceBatch:
    """Redistribute sequences across DP ranks so each rank has balanced total tokens.

    All ranks must call this. Requires input tensors (seqs, target_mask) to have
    identical shape on every rank — the caller must sync padding length first.
    No-op on single-rank runs.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return batch

    world = dist.get_world_size()
    rank = dist.get_rank()
    local_bsz = batch.batch_size
    device = batch.seqs.device

    seqs_buf = [torch.empty_like(batch.seqs) for _ in range(world)]
    dist.all_gather(seqs_buf, batch.seqs)
    all_seqs = torch.cat(seqs_buf, dim=0)

    all_mask: Tensor | None = None
    if batch.target_mask is not None:
        mask_buf = [torch.empty_like(batch.target_mask) for _ in range(world)]
        dist.all_gather(mask_buf, batch.target_mask)
        all_mask = torch.cat(mask_buf, dim=0)

    local_lens = torch.tensor(list(batch.seq_lens), device=device, dtype=torch.long)
    lens_buf = [torch.empty_like(local_lens) for _ in range(world)]
    dist.all_gather(lens_buf, local_lens)
    all_lens = torch.cat(lens_buf, dim=0).tolist()

    partitions = _karmarkar_karp_partitions(all_lens, world)
    my_idx = torch.tensor(partitions[rank], device=device, dtype=torch.long)

    new_seqs = all_seqs.index_select(0, my_idx).contiguous()
    new_mask = all_mask.index_select(0, my_idx).contiguous() if all_mask is not None else None
    new_lens = [all_lens[i] for i in partitions[rank]]

    assert len(new_lens) == local_bsz, f"{len(new_lens)} != {local_bsz}"

    return SequenceBatch(new_seqs, new_lens, target_mask=new_mask)

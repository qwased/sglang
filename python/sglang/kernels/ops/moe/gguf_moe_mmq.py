"""Direct JIT CUDA Grouped MMQ kernel for GGUF MoE (Q3_K, Q4_K, IQ3_S, IQ2_S)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MMQ_SUPPORTED_QUANT_TYPES = (11, 12, 21, 22)  # Q3_K=11, Q4_K=12, IQ3_S=21, IQ2_S=22


@cache_once
def _jit_gguf_moe_mmq_module(dtype: torch.dtype, quant_type: int) -> Module:
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported GGUF input dtype: {dtype}")
    if quant_type not in MMQ_SUPPORTED_QUANT_TYPES:
        raise ValueError(
            f"Unsupported GGUF MMQ quantization type: {quant_type}. "
            f"Supported: {MMQ_SUPPORTED_QUANT_TYPES}"
        )
    args = make_cpp_args(dtype, quant_type)
    return load_jit(
        "gguf_moe_mmq",
        *args,
        cuda_files=["moe/gguf_moe_mmq.cuh"],
        cuda_wrappers=[("project", f"gguf_moe_mmq<{args}>")],
    )


def _select_mmq_config(
    total_routes: int, num_experts: int, quant_type: int | None = None
) -> tuple[int, int]:
    """Select (block_m, config_id) based on route count, expert count and qtype."""
    avg_tokens_per_expert = total_routes / max(num_experts, 1)
    if quant_type == 11:
        # Q3_K: 8 K-lanes x 4 N-lanes (block_n=32, 8 warps) wins from tiny to
        # large batches; block_m grows once experts hold ~a full 32-route block.
        return (16, 1) if avg_tokens_per_expert <= 12.0 else (32, 1)
    if avg_tokens_per_expert <= 12.0:
        return 16, 4  # block_m=16, 8 warps, 4 K-lanes x 8 N-lanes (block_n=64)
    return 32, 8      # block_m=32, 8 warps, 2 K-lanes x 16 N-lanes (block_n=128)


@debug_kernel_api
def gguf_moe_mmq_aligned(
    input: torch.Tensor,
    weight: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    type: int,
    row: int,
    tokens: int,
    block_m: int,
    config_id: int = 0,
) -> torch.Tensor:
    """Project packed GGUF experts using pre-aligned MoE routing buffers."""
    output = torch.empty((tokens * top_k, row), dtype=input.dtype, device=input.device)
    if tokens == 0:
        return output
    k = input.shape[1]
    quantized_input = torch.empty(
        (tokens, k // 32 * 9), dtype=torch.int32, device=input.device
    )
    _jit_gguf_moe_mmq_module(input.dtype, int(type)).project(
        input,
        weight,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        output,
        quantized_input,
        top_k,
        row,
        tokens,
        block_m,
        config_id,
    )
    return output


@debug_kernel_api
def gguf_moe_mmq(
    input: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    type: int,
    row: int,
    tokens: int,
    *,
    block_m: int | None = None,
    config_id: int | None = None,
) -> torch.Tensor:
    """Project packed GGUF experts via grouped MMQ, writing zero for negative routes.

    Args:
        input: [tokens, K] contiguous fp16/bf16/fp32 tensor (K % 256 == 0).
        weight: [E, row, K_packed] contiguous uint8 tensor.
        topk_ids: int32/int64 routing indices of total numel == tokens * top_k (-1 sentinel).
        top_k: Number of routes per input row (8 for w13, 1 for w2 on expanded routes).
        type: GGUF quantization type (11=Q3_K, 12=Q4_K, 21=IQ3_S, 22=IQ2_S).
        row: Output hidden dimension N.
        tokens: Number of input rows.
        block_m: Optional override for alignment block size (16, 32, or 64).
        config_id: Optional override for warp/tile config (0, 1, or 2).
    """
    if tokens == 0:
        return torch.empty((0, row), dtype=input.dtype, device=input.device)

    num_experts = weight.shape[0]
    total_routes = tokens * top_k
    if block_m is None or config_id is None:
        auto_bm, auto_cfg = _select_mmq_config(
            total_routes, num_experts, quant_type=type
        )
        if block_m is None:
            block_m = auto_bm
        if config_id is None:
            config_id = auto_cfg

    safe_ids = (
        topk_ids.contiguous()
        if topk_ids.dtype == torch.int32
        else topk_ids.clamp_min(-1).to(torch.int32).contiguous()
    )
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        safe_ids, block_m, num_experts, pad_expert_ids=False
    )
    return gguf_moe_mmq_aligned(
        input,
        weight,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        top_k,
        type,
        row,
        tokens,
        block_m,
        config_id,
    )

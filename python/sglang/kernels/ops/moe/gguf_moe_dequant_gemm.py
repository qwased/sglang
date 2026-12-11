"""Fused shared-memory tile-dequant + Tensor Core mma.sync MoE GEMM for IQ2_S, IQ3_S, and Q4_K."""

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


_SUPPORTED_QUANT_TYPES = (11, 12, 21, 22)  # Q3_K=11, Q4_K=12, IQ3_S=21, IQ2_S=22


@cache_once
def _jit_gguf_moe_dequant_gemm_module(
    dtype: torch.dtype,
    quant_type: int,
    block_m: int,
    block_n: int = 64,
    block_k: int = 64,
    use_smem_grid: bool = True,
) -> Module:
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported GGUF dequant-GEMM dtype: {dtype}")
    if quant_type not in _SUPPORTED_QUANT_TYPES:
        raise ValueError(f"Unsupported GGUF dequant-GEMM quant type: {quant_type}")
    if block_m not in (16, 32, 64):
        raise ValueError(f"Unsupported block_m: {block_m}")
    if block_n not in (64, 128):
        raise ValueError(f"Unsupported block_n: {block_n}")
    if block_k not in (32, 64):
        raise ValueError(f"Unsupported block_k: {block_k}")
    args = make_cpp_args(dtype, quant_type, block_m, block_n, block_k, use_smem_grid)
    return load_jit(
        "gguf_moe_dequant_gemm",
        *args,
        cuda_files=["moe/gguf_moe_dequant_gemm.cuh"],
        cuda_wrappers=[("run", f"gguf_moe_dequant_gemm<{args}>")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def _select_tile_config(
    tokens: int, top_k: int, num_experts: int, quant_type: int
) -> tuple[int, int, int]:
    avg_m = (tokens * top_k) / max(1, num_experts)
    if avg_m <= 16:
        return (16, 64, 64)
    if quant_type in (11, 22) or avg_m <= 48:
        return (64, 64, 64)
    return (64, 128, 64)


@debug_kernel_api
def gguf_moe_dequant_gemm(
    input: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    type: int,
    row: int,
    tokens: int,
    block_m: int | None = None,
    block_n: int | None = None,
    block_k: int | None = None,
    use_smem_grid: bool = True,
) -> torch.Tensor:
    """Project GGUF MoE weights via fused shared-memory dequant + mma.sync Tensor Cores.

    Matches ``gguf_moe_a8_vec`` input/output contract while avoiding DRAM weight
    dequantization buffers: weights are dequantized tile-by-tile into shared memory
    (<= ~27 KiB smem/CTA) and consumed directly by Tensor Core ``mma.sync``.
    """
    if tokens == 0:
        return torch.empty((0, row), dtype=input.dtype, device=input.device)

    if not input.is_contiguous():
        input = input.contiguous()

    num_experts = weight.shape[0]
    def_m, def_n, def_k = _select_tile_config(tokens, top_k, num_experts, int(type))
    bm = def_m if block_m is None else int(block_m)
    bn = def_n if block_n is None else int(block_n)
    bk = def_k if block_k is None else int(block_k)

    ids_2d = topk_ids.reshape(tokens, top_k)
    if ids_2d.dtype != torch.int32 or not ids_2d.is_contiguous():
        ids_2d = ids_2d.clamp_min(-1).to(torch.int32).contiguous()

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        ids_2d, bm, num_experts, pad_expert_ids=False
    )

    output = torch.empty((tokens * top_k, row), dtype=input.dtype, device=input.device)
    _jit_gguf_moe_dequant_gemm_module(
        input.dtype, int(type), bm, bn, bk, bool(use_smem_grid)
    ).run(
        input,
        weight,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        output,
        top_k,
        row,
        tokens,
    )
    return output

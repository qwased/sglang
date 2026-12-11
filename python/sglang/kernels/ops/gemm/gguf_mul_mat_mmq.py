"""Dense split-K MMQ for GGUF k-quant weights (Q3_K / Q4_K / Q6_K / Q8_0), small M.

Complements ``ggml_mul_mat_vec_a8`` (M <= 6) and ``ggml_mul_mat_a8`` (M > 16)
by adding K-direction parallelism, so narrow-N projections (attn_k/v) and
medium-N projections (attn_q/o) stop being launch/latency bound during decode.

Reuses ``MoeMmqFormat<11/12>`` (Q3_K/Q4_K) plus ``MoeMmqFormat<8/14>``
(Q8_0/Q6_K, see ``gguf_dense_formats.cuh``) decode and the 256-aligned q8_1
activation quantizer from ``gguf_moe_mmq.cuh``; the MoE kernel itself is
untouched.

Stage 5 additions:
  * ``split_k=1`` writes ``output`` directly (no partial scratch, no reduction
    kernel) — required for the Q6_K ``lm_head`` (N=120832: a split_k=4 scratch
    would be 31 MB per captured graph).
  * ``out``/``out_n_offset`` let a projection write into a column slice of a
    preallocated buffer (k/v pair of a mixed-type QKV fusion).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, make_cpp_args, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Q8_0 = 8, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14.
# Stage 6 adds Q5_K (APEX shared-expert gate/up/down); it is compiled and
# prewarmed for the dense kernel but deliberately NOT added to the decode
# routing list in gguf.py (MMQ is slower than a8 for shexp at M<=6).
DENSE_MMQ_SUPPORTED_TYPES = (8, 11, 12, 13, 14)

# block_n per config_id: 0 -> 32, 1 -> 64, 2 -> 128, 3 -> 64 (kKLanes=4), 4 -> 128.
_CONFIG_BLOCK_N = {0: 32, 1: 64, 2: 128, 3: 64, 4: 128}


@cache_once
def _jit_gguf_mul_mat_mmq_module(dtype: torch.dtype, quant_type: int) -> "Module":
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported GGUF dense MMQ input dtype: {dtype}")
    if quant_type not in DENSE_MMQ_SUPPORTED_TYPES:
        raise ValueError(
            f"Unsupported GGUF dense MMQ quantization type: {quant_type}. "
            f"Supported: {DENSE_MMQ_SUPPORTED_TYPES}"
        )
    args = make_cpp_args(dtype, quant_type)
    return load_jit(
        "gguf_mul_mat_mmq",
        *args,
        cuda_files=["gemm/gguf_mul_mat_mmq.cuh"],
        cuda_wrappers=[("matmul", f"gguf_mul_mat_mmq<{args}>")],
    )


def prewarm_dense_mmq(dtype: torch.dtype) -> None:
    """Compile the JIT module ahead of CUDA graph capture (no launch)."""
    for quant_type in DENSE_MMQ_SUPPORTED_TYPES:
        _jit_gguf_mul_mat_mmq_module(dtype, quant_type)


def select_split_k(nrows: int, blocks_per_row: int) -> int:
    """Default K-split for the served decode shapes.

    Target is >= 2 full waves of CTAs on a 70-SM part while keeping the
    reduction scratch (split_k * 16 * N * 4 B) small. Tuned in
    stage4_dense_mmq_microbench.py.
    """
    if nrows >= 2048:
        split = 2
    elif nrows >= 1024:
        split = 4
    else:
        split = 8
    return max(1, min(split, blocks_per_row))


def gguf_mul_mat_mmq(
    input: torch.Tensor,
    weight: torch.Tensor,
    type: int,
    split_k: int | None = None,
    block_m: int = 16,
    config_id: int = 0,
    out: torch.Tensor | None = None,
    out_n_offset: int = 0,
    a8_min_term: bool = False,
) -> torch.Tensor:
    """Compute ``input @ weight.T`` for a GGUF-packed [N, K] weight.

    Args:
        input: [M, K] contiguous fp16/bf16/fp32 tensor (K % 256 == 0, M <= 32).
        weight: [N, K / 256 * block_bytes] contiguous uint8 packed tensor.
        type: GGUF quantization type (8 = Q8_0, 11 = Q3_K, 12 = Q4_K,
            13 = Q5_K, 14 = Q6_K).
        split_k: K-direction CTA split; defaults to ``select_split_k(N)``.
            ``split_k == 1`` writes the output directly (no fp32 scratch).
        block_m: rows per CTA block (16 or 32).
        config_id: warp-tile config (see _CONFIG_BLOCK_N).
        out: optional preallocated destination, contiguous [M, out_cols] with
            ``out_cols >= out_n_offset + N``; the result lands in columns
            ``[out_n_offset, out_n_offset + N)``.
        out_n_offset: destination column offset in ``out``.
    """
    m_rows, k = input.shape
    nrows = weight.shape[0]
    blocks_per_row = k // 256
    if split_k is None:
        split_k = select_split_k(nrows, blocks_per_row)
    split_k = max(1, min(int(split_k), blocks_per_row))

    if out is None:
        output = torch.empty((m_rows, nrows), dtype=input.dtype, device=input.device)
        out_n_offset = 0
    else:
        output = out
    if m_rows == 0:
        return output

    m_padded = (m_rows + block_m - 1) // block_m * block_m
    quantized_input = torch.empty(
        (m_rows, k // 32 * 9), dtype=torch.int32, device=input.device
    )
    # split_k == 1 has no partials: only a 1-element placeholder is needed.
    partial = torch.empty(
        (split_k, m_padded, nrows) if split_k > 1 else (1,),
        dtype=torch.float32,
        device=input.device,
    )
    _jit_gguf_mul_mat_mmq_module(input.dtype, int(type)).matmul(
        input,
        weight,
        output,
        quantized_input,
        partial,
        split_k,
        block_m,
        config_id,
        int(out_n_offset),
        int(bool(a8_min_term)),
    )
    return output
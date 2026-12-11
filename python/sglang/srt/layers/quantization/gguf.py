# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from: https://github.com/vllm-project/vllm/blob/ab3e80042eac24dd362408e6d63ad98768046359/vllm/model_executor/layers/quantization/gguf.py
from __future__ import annotations

import json
import logging
import os
import warnings
from typing import TYPE_CHECKING, Any, List, Optional

import gguf
import torch
from gguf import GGMLQuantizationType as WeightType
from torch.nn.parameter import Parameter, UninitializedParameter

from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUUnquantMoEMethod,
)
from sglang.srt.hardware_backend.npu.utils import npu_format_cast
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe.moe_runner import MoeRunner, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import is_cuda, is_hip, is_musa, is_npu

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_musa = is_musa()
_is_npu = is_npu()
_musa_apply_gguf_moe_weights = None

# Stage 4: dense split-K MMQ for small-M decode projections.
# Only attention-sized in-features (o_proj K=4096) are routed: the shared-expert
# MLPs (K=768/2048) are measurably faster on the native ggml_mul_mat_a8 path.
# Stage 5 adds Q6_K: the lm_head (K=2048, N=120832, 245 GB/s on a8) and the IQ2
# attention q/o projections. Q6_K never shows up in the shared-expert MLPs
# (Q4_K/Q5_K there), so the K guard exemption cannot pull shexp into MMQ.
# Stage 5b adds Q8_0 for the IQ2 k/v pair (fused into one launch).
DENSE_MMQ_QUANT_TYPES = (
    WeightType.Q3_K,
    WeightType.Q4_K,
    WeightType.Q6_K,
    WeightType.Q8_0,
)
# Types allowed below DENSE_MMQ_MIN_IN_FEATURES (all have K=2048 in these models).
DENSE_MMQ_K_GUARD_EXEMPT_TYPES = (WeightType.Q6_K, WeightType.Q8_0)
DENSE_MMQ_MIN_TOKENS = 7
DENSE_MMQ_MAX_TOKENS = 16
DENSE_MMQ_MIN_IN_FEATURES = 4096
DENSE_MMQ_SPLIT_K = 4
# Per-captured-graph fp32 partial budget (split_k * 16 * N * 4 B). Halving the
# split until it fits gives the Q6_K lm_head (N=120832) split_k == 1, where the
# kernel writes the output directly and allocates no scratch at all — a
# split_k=4 scratch there would be 31 MB per captured decode graph.
DENSE_MMQ_SCRATCH_BUDGET_BYTES = 4 << 20
# Wide-N projections (lm_head) are ~8% faster with block_n=64 (config_id 1).
DENSE_MMQ_WIDE_N = 16384
DENSE_MMQ_WIDE_N_CONFIG_ID = 1

# Stage 6: large-M prefill routing. DELIBERATELY SEPARATE from the decode
# constants above (7..16 decode is frozen; prefill must not change its split_k,
# block_m or eligibility rules). The existing dense MMQ kernel at block_m=32,
# split_k=1 (no fp32 scratch -> VRAM neutral for IQ2) beats native a8 by
# 3-4x at M=512..4096; per-token time is flat up to 4096 but the served chunk
# is 2048, so max_tokens is capped there and anything larger keeps a8 as a
# safety net (e.g. if a future experiment raises the chunk size).
# Q5_K (shared-expert gate/up/down) is prefill-only: at M<=6 MMQ is slower than
# the native path, so it must never enter DENSE_MMQ_QUANT_TYPES (decode).
DENSE_PREFILL_MMQ_TYPES = (
    WeightType.Q3_K,
    WeightType.Q4_K,
    WeightType.Q5_K,
    WeightType.Q6_K,
    WeightType.Q8_0,
)
DENSE_PREFILL_MIN_TOKENS = 17
DENSE_PREFILL_MAX_TOKENS = 2048
DENSE_PREFILL_BLOCK_M = 32
DENSE_PREFILL_SPLIT_K = 1
# config_id=1 (block_n=64) wins at every large-M shape measured (30.5 vs 26.6
# TFLOP/s for Q3_K, 33.2 vs 28.0 for Q6_K, 25.8 vs 23.6 for Q5_K at M=2048).
DENSE_PREFILL_CONFIG_ID = 1

# Deterministic prefill fallback for audits / bit-exact reproduction:
# `SGLANG_GGUF_PREFILL_MODE=a8` keeps every large-M projection on the native a8
# kernels, i.e. the Stage 5 prefill path. Default is "mmq" (stage 6).
_PREFILL_MODE = os.environ.get("SGLANG_GGUF_PREFILL_MODE", "mmq").strip().lower()
_USE_PREFILL_MMQ = _PREFILL_MODE != "a8"

# Stage 7 baseline: optional aggregate MoE routing stats (default off; audit only).
# Each line is one fused_moe_gguf call; no per-token detail. Requires running with
# --disable-cuda-graph so decode also goes through this Python entry point.
_ROUTE_STATS_PATH = os.environ.get("SGLANG_GGUF_ROUTE_STATS", "").strip()
_ROUTE_STATS_FH = None
_ROUTE_STATS_CALL = 0
if _ROUTE_STATS_PATH:
    _ROUTE_STATS_FH = open(_ROUTE_STATS_PATH, "a", buffering=1, encoding="utf-8")

if _is_cuda:
    from sgl_kernel import moe_sum
    from sgl_kernel.quantization import (
        ggml_dequantize,
        ggml_moe_a8,
        ggml_mul_mat_a8,
        ggml_mul_mat_vec_a8,
    )

    from sglang.kernels.ops.activation.activation import gelu_and_mul, silu_and_mul
    from sglang.kernels.ops.gemm.gguf_mul_mat_mmq import (
        gguf_mul_mat_mmq,
        prewarm_dense_mmq,
    )
    from sglang.kernels.ops.moe.gguf_moe_dequant_gemm import gguf_moe_dequant_gemm
    from sglang.kernels.ops.moe.gguf_moe_mmq import (
        _select_mmq_config,
        gguf_moe_mmq_aligned,
    )
    from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec as ggml_moe_a8_vec
    from sglang.kernels.ops.moe.gguf_moe_weights import apply_gguf_moe_weights
elif _is_musa:
    from sgl_kernel import gelu_and_mul, moe_sum, silu_and_mul
    from sgl_kernel.quantization import (
        ggml_dequantize,
        ggml_moe_a8,
        ggml_moe_a8_vec,
        ggml_mul_mat_a8,
        ggml_mul_mat_vec_a8,
    )

    from sglang.kernels.ops.moe.gguf_moe_weights_aot import resolve_gguf_moe_weights

    _musa_apply_gguf_moe_weights = resolve_gguf_moe_weights("musa")
elif _is_npu:
    from gguf import dequantize as gguf_dequantize

logger = logging.getLogger(__name__)


def _dense_mmq_in_features(qweight: torch.Tensor, qweight_type: int) -> int:
    block_size, type_size = gguf.GGML_QUANT_SIZES[int(qweight_type)]
    return qweight.shape[1] // type_size * block_size


def _dense_mmq_eligible(qweight: torch.Tensor, qweight_type: int) -> bool:
    """Whether `fused_mul_mat_gguf` may use the dense split-K MMQ kernel."""
    if not _is_cuda or qweight.dim() != 2:
        return False
    if qweight_type not in DENSE_MMQ_QUANT_TYPES:
        return False
    if qweight_type in DENSE_MMQ_K_GUARD_EXEMPT_TYPES:
        # Q6_K/Q8_0 are attention/lm_head-only in these models; the guard exists
        # purely to keep shared-expert MLPs (K=768/2048) on the native a8 path.
        return True
    return _dense_mmq_in_features(qweight, qweight_type) >= DENSE_MMQ_MIN_IN_FEATURES


def _dense_mmq_split_k(nrows: int) -> int:
    """split_k that keeps the fp32 partial scratch inside the graph budget."""
    split = DENSE_MMQ_SPLIT_K
    while split > 1 and split * 16 * nrows * 4 > DENSE_MMQ_SCRATCH_BUDGET_BYTES:
        split //= 2
    return split


def _dense_mmq_config_id(nrows: int) -> int:
    """Warp-tile config: wide-N (lm_head) prefers block_n=64."""
    if nrows >= DENSE_MMQ_WIDE_N:
        return DENSE_MMQ_WIDE_N_CONFIG_ID
    return 0


def _prefill_mmq_eligible(qweight: torch.Tensor, qweight_type: int) -> bool:
    """Whether a large-M prefill projection may use the dense MMQ kernel.

    No in-features guard: Q5_K shared experts (K=768/2048) are the point of the
    stage-6 addition, and at M>=17 the kernel is faster than a8 on all of them.
    """
    if not _USE_PREFILL_MMQ:
        return False
    if not _is_cuda or qweight.dim() != 2:
        return False
    return qweight_type in DENSE_PREFILL_MMQ_TYPES


def _prewarm_dense_mmq(dtype: torch.dtype) -> None:
    """Compile the dense MMQ JIT modules (Q3_K/Q4_K/Q6_K/Q8_0) before graph capture.

    Without this the first call lands inside the decode graph capture and its
    nvcc compile inflates the capture to tens of seconds (same failure mode as
    the Triton moe_align_block_size compile).
    """
    if not _is_cuda or dtype in _DENSE_MMQ_PREWARMED:
        return
    _DENSE_MMQ_PREWARMED.add(dtype)
    prewarm_dense_mmq(dtype)


_DENSE_MMQ_PREWARMED: set[torch.dtype] = set()


def _ordered_gguf_shard_ids(shard_ids: list) -> list:
    """Return checkpoint shards in the fused layer's logical output order."""
    if len(shard_ids) == 3 and set(shard_ids) == {"q", "k", "v"}:
        return ["q", "k", "v"]
    if all(isinstance(shard_id, int) for shard_id in shard_ids) and set(
        shard_ids
    ) == set(range(len(shard_ids))):
        return sorted(shard_ids)
    return list(shard_ids)


class GGUFConfig(QuantizationConfig):
    """Config class for GGUF."""

    def __init__(self, modules_to_not_convert: list[str] | None = None) -> None:
        super().__init__()
        if _is_hip or not (_is_cuda or _is_musa or _is_npu):
            warnings.warn(
                f"Only CUDA, MUSA and NPU support GGUF quantization currently."
            )
        self.modules_to_not_convert = modules_to_not_convert or []

    def __repr__(self) -> str:
        return "GGUFConfig()"

    def get_scaled_act_names(self) -> List[str]:
        return []

    def get_name(self) -> str:
        return "gguf"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60 if not _is_musa else 21

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []  # no extra configs.

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> GGUFConfig:
        modules_to_not_convert = cls.get_from_keys_or(
            config, ["modules_to_not_convert"], None
        )
        return cls(modules_to_not_convert)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        if isinstance(layer, LinearBase):
            if is_layer_skipped_gguf(prefix, self.modules_to_not_convert):
                return UnquantizedLinearMethod()
            if _is_npu:
                return GGUFLinearAscendMethod(self)
            return GGUFLinearMethod(self)
        elif isinstance(layer, VocabParallelEmbedding):
            if _is_npu:
                return GGUFEmbeddingAscendMethod(self)
            return GGUFEmbeddingMethod(self)
        elif isinstance(layer, FusedMoE):
            if _is_npu:
                return GGUFMoEAscendMethod(self)
            return GGUFMoEMethod(self)
        return None


def is_layer_skipped_gguf(prefix: str, modules_to_not_convert: list[str]):
    return any(module_name in prefix for module_name in modules_to_not_convert)


UNQUANTIZED_TYPES = {WeightType.F32, WeightType.F16, WeightType.BF16}
STANDARD_QUANT_TYPES = {
    WeightType.Q4_0,
    WeightType.Q4_1,
    WeightType.Q5_0,
    WeightType.Q5_1,
    WeightType.Q8_0,
    WeightType.Q8_1,
}
KQUANT_TYPES = {
    WeightType.Q2_K,
    WeightType.Q3_K,
    WeightType.Q4_K,
    WeightType.Q5_K,
    WeightType.Q6_K,
}
IMATRIX_QUANT_TYPES = {
    WeightType.IQ1_M,
    WeightType.IQ1_S,
    WeightType.IQ2_XXS,
    WeightType.IQ2_XS,
    WeightType.IQ2_S,
    WeightType.IQ3_XXS,
    WeightType.IQ3_S,
    WeightType.IQ4_XS,
    WeightType.IQ4_NL,
}
# TODO(Isotr0py): Currently, we don't have MMQ kernel for I-Matrix quantization.
# Consolidate DEQUANT_TYPES, MMVQ_QUANT_TYPES and MMQ_QUANT_TYPES after we add
# MMQ kernel for I-Matrix quantization.
DEQUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMVQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES
IMATRIX_MMQ_QUANT_TYPES = {WeightType.Q4_K, WeightType.IQ3_S, WeightType.IQ2_S}
# APEX-I-Mini tuning: Q3_K MoE uses the custom grouped MMQ kernel for
# 8 < tokens <= MOE_MMQ_MAX_TOKENS (dequant-GEMM above), and keeps the native
# `ggml_moe_a8_vec` kernel for <= 8 tokens so the Decode CUDA Graph is untouched.
MOE_MMQ_MAX_TOKENS = 384
Q3K_MMQ_MIN_TOKENS = 8


def ggml_moe_get_block_size(qweight_type: int) -> int:
    # MOE_X in the CUDA/MUSA GGUF MMQ kernels is 4. The released wheel's
    # Tensor-free metadata operator has no catch-all dispatch registration.
    return (
        (8 if _is_hip else 4)
        if qweight_type in MMQ_QUANT_TYPES and qweight_type != WeightType.Q8_1
        else 0
    )


def dequantize_gguf_weight(
    qweight: torch.Tensor, qweight_type: int, dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize a packed GGUF matrix using its inferred logical shape."""
    block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
    shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
    return ggml_dequantize(qweight, qweight_type, *shape, dtype)


def fused_mul_mat_gguf(
    x: torch.Tensor, qweight: torch.Tensor, qweight_type: int
) -> torch.Tensor:
    if qweight_type in IMATRIX_QUANT_TYPES:
        mmvq_safe = 8 if qweight.shape[0] > 5120 else 16
    else:
        mmvq_safe = 2 if qweight.shape[0] > 5120 else 6
    # HACK: when doing chunked prefill we don't generate output tokens
    # so input to logits generator is empty which causes invalid parameter
    if x.shape[0] == 0:
        return torch.empty(x.shape[0], qweight.shape[0], dtype=x.dtype, device=x.device)
    # there is no need to call any kernel for fp16/bf16
    if qweight_type in UNQUANTIZED_TYPES:
        if x.dtype != qweight.dtype:
            x = x.to(qweight.dtype)
        return x @ qweight.T
    # Stage 4: dense split-K MMQ for small-M decode (attention o_proj).
    # M <= 6 keeps ggml_mul_mat_vec_a8 (lower latency), M > 16 keeps
    # ggml_mul_mat_a8 (prefill throughput).
    if (
        DENSE_MMQ_MIN_TOKENS <= x.shape[0] <= DENSE_MMQ_MAX_TOKENS
        and _dense_mmq_eligible(qweight, qweight_type)
    ):
        nrows = qweight.shape[0]
        return gguf_mul_mat_mmq(
            x,
            qweight,
            int(qweight_type),
            split_k=_dense_mmq_split_k(nrows),
            config_id=_dense_mmq_config_id(nrows),
        )
    # Stage 6: large-M prefill (attention qkv/o + shared-expert MLPs + lm_head
    # if it ever sees a full chunk). One launch, split_k=1 (no scratch), block_m
    # =32, block_n=64. M > DENSE_PREFILL_MAX_TOKENS stays on a8 by design.
    if (
        DENSE_PREFILL_MIN_TOKENS <= x.shape[0] <= DENSE_PREFILL_MAX_TOKENS
        and x.dtype in (torch.bfloat16, torch.float16)
        and _prefill_mmq_eligible(qweight, qweight_type)
    ):
        return gguf_mul_mat_mmq(
            x,
            qweight,
            int(qweight_type),
            split_k=DENSE_PREFILL_SPLIT_K,
            block_m=DENSE_PREFILL_BLOCK_M,
            config_id=DENSE_PREFILL_CONFIG_ID,
            a8_min_term=True,
        )
    # enable MMVQ in contiguous batching with batch_size=1
    if x.shape[0] <= mmvq_safe and qweight_type in MMVQ_QUANT_TYPES:
        y = ggml_mul_mat_vec_a8(qweight, x, qweight_type, qweight.shape[0])
    # Use MMQ Kernel if it's available (standard + k-quants)
    elif qweight_type in MMQ_QUANT_TYPES:
        y = ggml_mul_mat_a8(qweight, x, qweight_type, qweight.shape[0])
    # If there is no available MMQ kernel, fallback to dequantize
    elif qweight_type in DEQUANT_TYPES:
        weight = dequantize_gguf_weight(qweight, qweight_type, x.dtype)
        y = x @ weight.T
    else:
        # Raise an error if the quantization type is not supported.
        # Might be useful if llama.cpp adds a new quantization type.
        # Wrap to GGMLQuantizationType IntEnum to make sure it's a valid type.
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")
    return y


def fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    is_gated: bool = True,
) -> torch.Tensor:
    global _ROUTE_STATS_CALL

    def relu2(x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x).square()

    def act(x: torch.Tensor, *, routed: bool = False):
        if not is_gated:
            if activation != "relu2":
                raise ValueError(f"Unsupported ungated activation: {activation}")
            activation_fn = relu2
        elif activation == "silu":
            activation_fn = silu_and_mul
        elif activation == "gelu":
            activation_fn = gelu_and_mul
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        if routed and _is_musa and not native_musa:
            x.masked_fill_(inactive.reshape(-1, 1), 0.0)
        return activation_fn(x)

    def sum_expert_outputs(out: torch.Tensor):
        if _is_cuda:
            apply_gguf_moe_weights(out, topk_weights, topk_ids)
        elif native_musa:
            _musa_apply_gguf_moe_weights(out, topk_weights, topk_ids)
        else:
            out.masked_fill_(inactive.reshape(-1, 1), 0.0)
            valid_weights = topk_weights.masked_fill(inactive, 0.0)
            out.view(*topk_ids.shape, -1).mul_(valid_weights.unsqueeze(-1))
        moe_sum(out.view(*topk_ids.shape, -1), out_hidden_states)

    native_musa = _is_musa and _musa_apply_gguf_moe_weights is not None
    if _is_musa and not native_musa:
        inactive = topk_ids < 0
    if _ROUTE_STATS_FH is not None and x.shape[0] > 0:
        try:
            with torch.no_grad():
                ids = topk_ids.detach().reshape(-1).to(torch.int64)
                valid = ids[ids >= 0]
                experts = int(w1.shape[0])
                rec = {
                    "call": _ROUTE_STATS_CALL,
                    "tokens": int(x.shape[0]),
                    "top_k": int(topk_ids.shape[1]),
                    "num_experts": experts,
                    "routes": int(valid.numel()),
                }
                if valid.numel():
                    counts = torch.bincount(valid, minlength=experts)
                    nz = counts[counts > 0].float().cpu()
                    srt = torch.sort(nz).values
                    rec.update(
                        {
                            "unique_experts": int(nz.numel()),
                            "min_per_expert": int(nz.min()),
                            "max_per_expert": int(nz.max()),
                            "p50_per_expert": float(torch.quantile(srt, 0.5)),
                            "p95_per_expert": float(torch.quantile(srt, 0.95)),
                            "blocks_16": int(((counts + 15) // 16).sum()),
                            "blocks_32": int(((counts + 31) // 32).sum()),
                        }
                    )
                _ROUTE_STATS_FH.write(json.dumps(rec) + "\n")
                _ROUTE_STATS_CALL += 1
        except Exception:
            pass
    out_hidden_states = torch.empty_like(x)
    if x.shape[0] == 0:
        return out_hidden_states
    # unless we decent expert reuse we are better off running moe_vec kernel
    if (
        qweight_type2 in MMQ_QUANT_TYPES
        and qweight_type in MMQ_QUANT_TYPES
        and x.shape[0] > 64
        and not (
            # Q3_K is always served by the custom MMQ / dequant-GEMM routing below.
            _is_cuda
            and qweight_type == WeightType.Q3_K
            and qweight_type2 == WeightType.Q3_K
        )
    ):
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]
        BLOCK_SIZE = ggml_moe_get_block_size(qweight_type)

        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids, BLOCK_SIZE, E, pad_expert_ids=_is_cuda
        )
        if _is_musa and not native_musa:
            # Released MMQ kernels inspect a slack block before their bound check.
            block_starts = (
                torch.arange(expert_ids.numel(), device=expert_ids.device) * BLOCK_SIZE
            )
            expert_ids.masked_fill_(block_starts >= num_tokens_post_padded, -1)
        out = ggml_moe_a8(
            x,
            w1,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type,
            N,
            top_k,
            num_tokens,
        )
        out = act(out, routed=True)
        out = ggml_moe_a8(
            out,
            w2,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type2,
            w2.shape[1],
            1,
            num_tokens * top_k,
        )
        # TODO(FlamingoPg): maybe we can use moe_sum_reduce here?
        sum_expert_outputs(out)
    elif (
        _is_cuda
        and (
            (qweight_type in IMATRIX_MMQ_QUANT_TYPES and qweight_type2 in IMATRIX_MMQ_QUANT_TYPES)
            or (
                qweight_type == WeightType.Q3_K
                and qweight_type2 == WeightType.Q3_K
                and x.shape[0] > Q3K_MMQ_MIN_TOKENS
            )
        )
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.shape[0] > 8
        and x.shape[1] % 256 == 0
        and (w1.shape[1] // 2) % 256 == 0
    ):
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]
        x_in = x if x.is_contiguous() else x.contiguous()
        if num_tokens > MOE_MMQ_MAX_TOKENS:
            out = gguf_moe_dequant_gemm(
                x_in, w1, topk_ids, top_k, qweight_type, N, num_tokens
            )
            out = act(out, routed=True)
            out = gguf_moe_dequant_gemm(
                out, w2, topk_ids, 1, qweight_type2, w2.shape[1], num_tokens * top_k
            )
        else:
            block_m, config_id = _select_mmq_config(
                num_tokens * top_k, E, qweight_type
            )
            safe_ids = (
                topk_ids.contiguous()
                if topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
                else topk_ids.clamp_min(-1).to(torch.int32).contiguous()
            ).reshape(num_tokens, top_k)
            sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
                safe_ids, block_m, E, pad_expert_ids=False
            )
            out = gguf_moe_mmq_aligned(
                x_in,
                w1,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                top_k,
                qweight_type,
                N,
                num_tokens,
                block_m,
                config_id,
            )
            out = act(out, routed=True)
            out = gguf_moe_mmq_aligned(
                out,
                w2,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                1,
                qweight_type2,
                w2.shape[1],
                num_tokens * top_k,
                block_m,
                config_id,
            )
        sum_expert_outputs(out)
    elif qweight_type2 in MMVQ_QUANT_TYPES and qweight_type in MMVQ_QUANT_TYPES:
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]

        if _is_cuda or native_musa:
            # The vector ABI reads compact int32 IDs. Normal routes keep their
            # storage; exceptional int64 routes canonicalize negative IDs.
            safe_ids = (
                topk_ids.contiguous()
                if topk_ids.dtype == torch.int32
                else topk_ids.clamp_min(-1).to(torch.int32).contiguous()
            )
        else:
            # Older vector kernels form weight addresses before checking -1.
            safe_ids = topk_ids.clamp_min(0)
        out = ggml_moe_a8_vec(x, w1, safe_ids, top_k, qweight_type, N, num_tokens)
        out = act(out, routed=True)

        out = ggml_moe_a8_vec(
            out, w2, safe_ids, 1, qweight_type2, w2.shape[1], num_tokens * top_k
        )
        sum_expert_outputs(out)
    else:
        logger.warning_once(
            "There is no support for fast MoE kernel "
            "for current quantization method. "
            "Falling back to slow implementation. "
        )
        for tok, (w, idx) in enumerate(zip(topk_weights, topk_ids)):
            inp = x[tok].reshape((1,) + x.shape[1:])
            current_hidden_state = None
            for ww, ii in zip(w, idx):
                if ii < 0:
                    continue
                expert_up = w1[ii]

                out = fused_mul_mat_gguf(inp, expert_up, qweight_type)
                out = act(out)

                expert_down = w2[ii]
                current_state = fused_mul_mat_gguf(
                    out, expert_down, qweight_type2
                ).mul_(ww)
                if current_hidden_state is None:
                    current_hidden_state = current_state
                else:
                    current_hidden_state.add_(current_state)
            if current_hidden_state is None:
                out_hidden_states[tok].zero_()
            else:
                out_hidden_states[tok] = current_hidden_state
    return out_hidden_states


def apply_gguf_embedding(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    hidden_size: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if qweight_type in UNQUANTIZED_TYPES:
        return torch.embedding(qweight, x)
    elif qweight_type in DEQUANT_TYPES:
        block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
        x_flat = x.flatten()
        assert hidden_size == qweight.shape[1] // type_size * block_size
        quant = torch.index_select(qweight, dim=0, index=x_flat)
        dequant = ggml_dequantize(
            quant, qweight_type, hidden_size, x_flat.shape[0], dtype
        )
        return dequant.view(*x.shape, hidden_size)
    else:
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")


class GGUFLinearMethod(LinearMethodBase):
    """Linear method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.params_dtype = params_dtype
        output_size_per_partition = sum(output_partition_sizes)

        tensor_shape = (output_size_per_partition, input_size_per_partition)
        qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
                "shard_id": [],
                "shard_id_map": {},
            },
        )
        set_weight_attrs(qweight, extra_weight_attrs)
        layer.register_parameter("qweight", qweight)

        qweight_type = Parameter(
            torch.empty(len(output_partition_sizes), dtype=torch.uint8),
            requires_grad=False,
        )
        set_weight_attrs(
            qweight_type,
            {
                "is_gguf_weight_type": True,
                "weight_type": 0,
                "shard_weight_type": {},
                "ignore_warning": True,
            },
        )
        set_weight_attrs(qweight_type, extra_weight_attrs)
        layer.register_parameter("qweight_type", qweight_type)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        qweight_type = layer.qweight_type.weight_type
        if not (qweight_type in UNQUANTIZED_TYPES or qweight_type in DEQUANT_TYPES):
            qweight_type = WeightType(qweight_type)
            raise ValueError(
                f"Unsupported GGUF quantization type {qweight_type} in layer {layer}."
            )
        # For MergedColumnParallelLinear and QKVParallelLinear, we need to
        # materialize the padded weight parameter for CUDA Graph compatibility.
        self._create_padded_weight_param(layer)
        _prewarm_dense_mmq(self.params_dtype)

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Create padded weight parameter for GGUF MergedLinear layer."""
        qweight = layer.qweight
        shard_id_map = qweight.shard_id_map
        shard_id = qweight.shard_id
        if len(data_container := qweight.data_container) > 1:
            dtype = {data.dtype for data in data_container}
            assert len(dtype) == 1, ValueError(
                f"Data container has mixed dtypes: {dtype}"
            )
            dtype = next(iter(dtype))
            # concat dim0 and pad dim1
            padded_side = max(x.size(1) for x in data_container)
            concat_side = sum(x.size(0) for x in data_container)
            # Pad the quantized weights to dense tensor, and create a map
            # with the location of each shard in the padded tensor.
            padded_data = torch.zeros(
                (concat_side, padded_side), dtype=dtype, device=qweight.device
            )
            # (dim0_start, dim0_end, dim1_size)
            shard_offset_map = dict[str, tuple[int, int, int]]()
            ordered_shard_ids = _ordered_gguf_shard_ids(shard_id)
            cursor = 0
            for idx in ordered_shard_ids:
                id_in_container = shard_id_map[idx]
                start = cursor
                end = start + data_container[id_in_container].size(0)
                size = data_container[id_in_container].size(1)
                padded_data[start:end, :size] = data_container[id_in_container]
                shard_offset_map[idx] = (start, end, size)
                cursor = end
            qweight.data_container.clear()
            padded_param = Parameter(padded_data, requires_grad=False)
            set_weight_attrs(padded_param, vars(qweight))
            padded_param.shard_id = ordered_shard_ids
            set_weight_attrs(padded_param, {"shard_offset_map": shard_offset_map})
            layer.register_parameter("qweight", padded_param)

    def _fused_qkv_mmq_eligible(self, x: torch.Tensor, layer: torch.nn.Module, shard_id: list) -> bool:
        """One dense-MMQ launch for q/k/v when they share one packed tensor.

        `_create_padded_weight_param` lays q, k, v out contiguously (same K), so
        the concatenated QKV projection is a single [Nq+Nk+Nv, K] matmul and the
        activation q8_1 quantization happens once instead of three times.
        """
        if not (_is_cuda and len(shard_id) == 3 and set(shard_id) == {"q", "k", "v"}):
            return False
        if not (DENSE_MMQ_MIN_TOKENS <= x.shape[0] <= DENSE_MMQ_MAX_TOKENS):
            return False
        if x.dtype not in (torch.bfloat16, torch.float16):
            return False
        qweight = layer.qweight
        if qweight.dim() != 2:
            return False
        types = {int(layer.qweight_type.shard_weight_type[idx]) for idx in shard_id}
        if len(types) != 1:
            return False
        qtype = types.pop()
        if qtype not in DENSE_MMQ_QUANT_TYPES:
            return False
        # NOTE: no DENSE_MMQ_MIN_IN_FEATURES guard here. That guard exists only
        # to keep shared-expert MLPs (K=768/2048, N=768/2048) on the native a8
        # path in fused_mul_mat_gguf; the fused QKV tensor (K=2048, N=5120) is
        # identified by its shard ids instead.
        offsets = layer.qweight.shard_offset_map
        if any(offsets[idx][2] != qweight.shape[1] for idx in shard_id):
            return False
        return offsets[shard_id[0]][0] == 0 and offsets[shard_id[-1]][1] == qweight.shape[0]

    def _mixed_qkv_mmq_eligible(
        self, x: torch.Tensor, layer: torch.nn.Module, shard_id: list
    ) -> bool:
        """Mixed-type QKV (IQ2: Q6_K q + Q8_0 k/v) through two MMQ launches.

        The k/v pair shares one quant type and is adjacent in the padded tensor,
        so it becomes a single [Nk+Nv, K] launch. Both launches write into one
        preallocated [M, Nq+Nk+Nv] buffer: `torch.cat` disappears, the k/v pair
        is quantized once, and the q slice is read in place (its packed row is
        narrower than the padded row, which the kernel handles as a row stride).
        """
        if not (_is_cuda and len(shard_id) == 3 and set(shard_id) == {"q", "k", "v"}):
            return False
        if not (DENSE_MMQ_MIN_TOKENS <= x.shape[0] <= DENSE_MMQ_MAX_TOKENS):
            return False
        if x.dtype not in (torch.bfloat16, torch.float16):
            return False
        qweight = layer.qweight
        if qweight.dim() != 2:
            return False
        types = layer.qweight_type.shard_weight_type
        try:
            q_type, k_type, v_type = (int(types[i]) for i in ("q", "k", "v"))
        except (KeyError, TypeError):
            return False
        if k_type != v_type or q_type == k_type:
            return False
        if q_type not in DENSE_MMQ_QUANT_TYPES or k_type not in DENSE_MMQ_QUANT_TYPES:
            return False
        offsets = layer.qweight.shard_offset_map
        try:
            q_start, q_end, _ = offsets["q"]
            k_start, k_end, k_cols = offsets["k"]
            v_start, v_end, v_cols = offsets["v"]
        except KeyError:
            return False
        return (
            q_start == 0
            and k_start == q_end
            and v_start == k_end
            and v_end == qweight.shape[0]
            and k_cols == v_cols
        )

    def _apply_mixed_qkv_mmq(
        self,
        x: torch.Tensor,
        layer: torch.nn.Module,
        shard_id: list,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        qweight = layer.qweight
        offsets = layer.qweight.shard_offset_map
        types = layer.qweight_type.shard_weight_type
        q_start, q_end, q_cols = offsets["q"]
        k_start, _, k_cols = offsets["k"]
        _, v_end, _ = offsets["v"]
        out = torch.empty(
            (x.shape[0], qweight.shape[0]), dtype=x.dtype, device=x.device
        )
        # q: its own type, read straight from the padded tensor (row strided).
        gguf_mul_mat_mmq(
            x,
            qweight[q_start:q_end, :q_cols],
            int(types["q"]),
            split_k=_dense_mmq_split_k(q_end - q_start),
            config_id=_dense_mmq_config_id(q_end - q_start),
            out=out,
            out_n_offset=q_start,
        )
        # k + v: one launch, one activation quantize, no torch.cat.
        n_kv = v_end - k_start
        gguf_mul_mat_mmq(
            x,
            qweight[k_start:v_end, :k_cols],
            int(types["k"]),
            split_k=_dense_mmq_split_k(n_kv),
            config_id=_dense_mmq_config_id(n_kv),
            out=out,
            out_n_offset=k_start,
        )
        if bias is not None:
            out.add_(bias)
        return out

    # ----- Stage 6: large-M prefill QKV fusion (independent of decode) -----
    def _prefill_qkv_mmq_eligible(
        self, x: torch.Tensor, layer: torch.nn.Module, shard_id: list
    ) -> bool:
        """One large-M prefill launch for q/k/v (uniform type) or q + k/v.

        This is a separate branch from `_fused_qkv_mmq_eligible` /
        `_mixed_qkv_mmq_eligible`, which stay decode-only (7..16). APEX has a
        uniform Q3_K/Q4_K QKV tensor -> one launch; IQ2 has Q6_K q + Q8_0 k/v
        -> two launches writing into one [M, N] buffer (same trick as decode,
        but with the prefill split_k/block_m/config).
        """
        if not _USE_PREFILL_MMQ:
            return False
        if not (_is_cuda and len(shard_id) == 3 and set(shard_id) == {"q", "k", "v"}):
            return False
        if not (DENSE_PREFILL_MIN_TOKENS <= x.shape[0] <= DENSE_PREFILL_MAX_TOKENS):
            return False
        if x.dtype not in (torch.bfloat16, torch.float16):
            return False
        qweight = layer.qweight
        if qweight.dim() != 2:
            return False
        types = layer.qweight_type.shard_weight_type
        try:
            q_type, k_type, v_type = (int(types[i]) for i in ("q", "k", "v"))
        except (KeyError, TypeError):
            return False
        if q_type not in DENSE_PREFILL_MMQ_TYPES:
            return False
        if k_type not in DENSE_PREFILL_MMQ_TYPES or v_type not in DENSE_PREFILL_MMQ_TYPES:
            return False
        offsets = layer.qweight.shard_offset_map
        try:
            q_start, q_end, q_cols = offsets["q"]
            k_start, k_end, k_cols = offsets["k"]
            v_start, v_end, v_cols = offsets["v"]
        except KeyError:
            return False
        if not (
            q_start == 0
            and k_start == q_end
            and v_start == k_end
            and v_end == qweight.shape[0]
        ):
            return False
        if q_type == k_type == v_type:
            # Same packed row width for all three -> the padded tensor is one
            # contiguous [Nq+Nk+Nv, packed_row] matrix.
            return q_cols == k_cols == v_cols == qweight.shape[1]
        # Mixed types (IQ2): q is alone, k/v share a type and are adjacent.
        return q_type != k_type and k_type == v_type and k_cols == v_cols

    def _apply_prefill_qkv_mmq(
        self,
        x: torch.Tensor,
        layer: torch.nn.Module,
        shard_id: list,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        qweight = layer.qweight
        offsets = layer.qweight.shard_offset_map
        types = layer.qweight_type.shard_weight_type
        q_start, q_end, q_cols = offsets["q"]
        k_start, _, k_cols = offsets["k"]
        _, v_end, _ = offsets["v"]
        q_type = int(types["q"])
        k_type = int(types["k"])
        if q_type == k_type == int(types["v"]):
            out = gguf_mul_mat_mmq(
                x,
                qweight,
                q_type,
                split_k=DENSE_PREFILL_SPLIT_K,
                block_m=DENSE_PREFILL_BLOCK_M,
                config_id=DENSE_PREFILL_CONFIG_ID,
                a8_min_term=True,
            )
        else:
            out = torch.empty(
                (x.shape[0], qweight.shape[0]), dtype=x.dtype, device=x.device
            )
            gguf_mul_mat_mmq(
                x,
                qweight[q_start:q_end, :q_cols],
                q_type,
                split_k=DENSE_PREFILL_SPLIT_K,
                block_m=DENSE_PREFILL_BLOCK_M,
                config_id=DENSE_PREFILL_CONFIG_ID,
                out=out,
                out_n_offset=q_start,
                a8_min_term=True,
            )
            gguf_mul_mat_mmq(
                x,
                qweight[k_start:v_end, :k_cols],
                k_type,
                split_k=DENSE_PREFILL_SPLIT_K,
                block_m=DENSE_PREFILL_BLOCK_M,
                config_id=DENSE_PREFILL_CONFIG_ID,
                out=out,
                out_n_offset=k_start,
                a8_min_term=True,
            )
        if bias is not None:
            out.add_(bias)
        return out

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shard_id = layer.qweight.shard_id

        if shard_id:
            # dequantize shard weights respectively
            shard_id = _ordered_gguf_shard_ids(shard_id)
            qweight = layer.qweight
            if self._prefill_qkv_mmq_eligible(x, layer, shard_id):
                return self._apply_prefill_qkv_mmq(x, layer, shard_id, bias)
            if self._fused_qkv_mmq_eligible(x, layer, shard_id):
                qtype = int(layer.qweight_type.shard_weight_type[shard_id[0]])
                nrows = qweight.shape[0]
                out = gguf_mul_mat_mmq(
                    x,
                    qweight,
                    qtype,
                    split_k=_dense_mmq_split_k(nrows),
                    config_id=_dense_mmq_config_id(nrows),
                )
                if bias is not None:
                    out.add_(bias)
                return out
            if self._mixed_qkv_mmq_eligible(x, layer, shard_id):
                return self._apply_mixed_qkv_mmq(x, layer, shard_id, bias)
            result = []
            for idx in shard_id:
                start, end, offset = layer.qweight.shard_offset_map[idx]
                qweight_type = layer.qweight_type.shard_weight_type[idx]
                result.append(
                    fused_mul_mat_gguf(
                        x, qweight[start:end, :offset].contiguous(), qweight_type
                    )
                )
            out = torch.cat(result, axis=1)
        else:
            qweight = layer.qweight
            qweight_type = layer.qweight_type.weight_type
            out = fused_mul_mat_gguf(x, qweight, qweight_type)
        if bias is not None:
            out.add_(bias)
        return out


class GGUFMoEMethod(FusedMoEMethodBase):
    """MoE method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        # gate up proj
        w13_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w13_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        # gate down proj
        w2_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w2_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )

        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config

    def process_weights_after_loading(self, layer: torch.nn.Module):
        if hasattr(layer, "materialize_gguf_weights"):
            layer.materialize_gguf_weights()
        for param_name in ("w13_qweight", "w2_qweight"):
            param = getattr(layer, param_name, None)
            if param is not None:
                if hasattr(param, "data_container"):
                    param.data_container.clear()
                if hasattr(param, "expert_data_map"):
                    param.expert_data_map.clear()
        valid_types = UNQUANTIZED_TYPES | DEQUANT_TYPES
        for type_name in ("w13_qweight_type", "w2_qweight_type"):
            type_param = getattr(layer, type_name, None)
            if type_param is not None:
                qtype = type_param.weight_type
                if qtype not in valid_types:
                    raise ValueError(
                        f"Unsupported GGUF quantization type {WeightType(qtype)} in layer {layer}."
                    )

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        assert self.moe_runner_config.activation == "silu", (
            "Only SiLU activation is supported."
        )

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        moe_runner_config = self.moe_runner_config

        topk_weights, topk_ids, _ = topk_output
        output = fused_moe_gguf(
            x=x,
            w1=layer.w13_qweight,
            w2=layer.w2_qweight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            qweight_type=layer.w13_qweight_type.weight_type,
            qweight_type2=layer.w2_qweight_type.weight_type,
            activation=moe_runner_config.activation,
        )
        return StandardCombineInput(hidden_states=output)


class GGUFEmbeddingMethod(GGUFLinearMethod):
    """Embedding method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        qweight = layer.qweight
        qweight_type = layer.qweight_type.weight_type
        hidden_size = qweight.tensor_shape[1]

        return apply_gguf_embedding(
            x, qweight, qweight_type, hidden_size, dtype=self.params_dtype
        )


class GGUFUninitializedParameter(UninitializedParameter):
    cls_to_become = Parameter
    data_container: list[torch.Tensor]


# =============================================================================
# NPU-specific implementations for Ascend hardware
# =============================================================================
def ggml_dequantize_ascend(
    qweight: torch.Tensor,
    qweight_type: int,
    rows: int,
    cols: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize GGML quantized weights for NPU.

    Uses gguf library's reference implementation which supports all GGML formats
    and is guaranteed to be correct. The dequantization runs on CPU during model
    loading, then the dequantized weights are transferred to NPU for inference.
    """

    # Move to CPU for dequantization using gguf library
    qweight_cpu = qweight.cpu().numpy()

    # Use gguf library's dequantize (supports all GGML formats)
    dequant_np = gguf_dequantize(qweight_cpu, qweight_type)

    # Convert to torch and move to target device
    result = torch.from_numpy(dequant_np).to(dtype=dtype, device=qweight.device)
    result = result.reshape(rows, cols)

    return result


class GGUFLinearAscendMethod(LinearMethodBase):
    """Linear method for GGUF on Ascend NPU."""

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.params_dtype = params_dtype
        output_size_per_partition = sum(output_partition_sizes)

        tensor_shape = (output_size_per_partition, input_size_per_partition)
        qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
                "shard_id": [],
                "shard_id_map": {},
            },
        )
        set_weight_attrs(qweight, extra_weight_attrs)
        layer.register_parameter("qweight", qweight)

        qweight_type = Parameter(
            torch.empty(len(output_partition_sizes), dtype=torch.uint8),
            requires_grad=False,
        )
        set_weight_attrs(
            qweight_type,
            {
                "is_gguf_weight_type": True,
                "weight_type": 0,
                "shard_weight_type": {},
                "ignore_warning": True,
            },
        )
        set_weight_attrs(qweight_type, extra_weight_attrs)
        layer.register_parameter("qweight_type", qweight_type)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        qweight_type = layer.qweight_type.weight_type
        if not (qweight_type in UNQUANTIZED_TYPES or qweight_type in DEQUANT_TYPES):
            raise ValueError(
                f"Unsupported GGUF quantization type {WeightType(qweight_type)} in layer."
            )
        self._create_padded_weight_param(layer)
        # Pre-dequantize weights for faster inference
        self._pre_dequantize_weights(layer)

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Create padded weight parameter for GGUF MergedLinear layer."""
        qweight = layer.qweight
        shard_id_map = qweight.shard_id_map
        shard_id = qweight.shard_id
        if len(data_container := qweight.data_container) > 1:
            dtype = {data.dtype for data in data_container}
            assert len(dtype) == 1
            dtype = next(iter(dtype))
            padded_side = max(x.size(1) for x in data_container)
            concat_side = sum(x.size(0) for x in data_container)
            padded_data = torch.zeros(
                (concat_side, padded_side), dtype=dtype, device=qweight.device
            )
            shard_offset_map = dict[str, tuple[int, int, int]]()
            for idx in shard_id:
                id_in_container = shard_id_map[idx]
                start = sum(x.size(0) for x in data_container[:id_in_container])
                end = start + data_container[id_in_container].size(0)
                size = data_container[id_in_container].size(1)
                padded_data[start:end, :size] = data_container[id_in_container]
                shard_offset_map[idx] = (start, end, size)
            qweight.data_container.clear()
            padded_param = Parameter(padded_data, requires_grad=False)
            set_weight_attrs(padded_param, vars(qweight))
            set_weight_attrs(padded_param, {"shard_offset_map": shard_offset_map})
            layer.register_parameter("qweight", padded_param)

    def _pre_dequantize_weights(self, layer: torch.nn.Module):
        """Pre-dequantize GGML weights to FP16 for faster inference.

        This eliminates runtime dequantization overhead at the cost of more memory.
        """
        qweight = layer.qweight
        qweight_type = layer.qweight_type.weight_type

        if qweight_type in UNQUANTIZED_TYPES and qweight.dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            layer.dequantized_weight = qweight
            return

        shard_id = getattr(qweight, "shard_id", None)
        has_shard_offset = hasattr(qweight, "shard_offset_map")

        if shard_id and has_shard_offset:
            # Handle sharded weights (QKV merged)
            shard_id = ["q", "k", "v"] if "q" in shard_id else shard_id
            dequant_shards = []
            for idx in shard_id:
                start, end, offset = qweight.shard_offset_map[idx]
                shard_qtype = layer.qweight_type.shard_weight_type[idx]
                shard_data = qweight[start:end, :offset].contiguous()

                block_size, type_size = gguf.GGML_QUANT_SIZES[shard_qtype]
                shape = (
                    shard_data.shape[0],
                    shard_data.shape[1] // type_size * block_size,
                )
                dequant = ggml_dequantize_ascend(
                    shard_data, shard_qtype, *shape, self.params_dtype
                )
                dequant_shards.append(dequant)

            dequant_weight = torch.cat(dequant_shards, dim=0)
        else:
            # Handle single weight
            block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
            shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
            dequant_weight = ggml_dequantize_ascend(
                qweight, qweight_type, *shape, self.params_dtype
            )

        layer.dequantized_weight = dequant_weight

        if hasattr(layer, "qweight"):
            del layer.qweight
        if hasattr(layer, "qweight_type"):
            del layer.qweight_type

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Use pre-dequantized weight (always available after process_weights_after_loading)
        weight = layer.dequantized_weight
        out = x @ weight.T
        if bias is not None:
            out.add_(bias)
        return out


class GGUFMoEAscendMethod(FusedMoEMethodBase):
    """MoE method for GGUF on Ascend NPU."""

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config
        self.w13_kernel = NPUUnquantMoEMethod()
        self.w2_kernel = NPUUnquantMoEMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        w13_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w13_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        w2_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w2_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

        # Store params_dtype for pre-dequantization
        self.params_dtype = params_dtype

    def process_weights_after_loading(self, layer: torch.nn.Module):
        """Pre-dequantize MoE weights to FP16 for faster inference."""

        if hasattr(layer, "materialize_gguf_weights"):
            layer.materialize_gguf_weights()

        # Check if weights are actually loaded (not still UninitializedParameter/empty)
        w13_qweight = layer.w13_qweight
        w13_qtype = layer.w13_qweight_type.weight_type

        # Pre-dequantize w13 weights (gate+up projections)
        if w13_qtype not in UNQUANTIZED_TYPES:
            num_experts = w13_qweight.shape[0]
            w13_dequant_list = []

            block_size, type_size = gguf.GGML_QUANT_SIZES[w13_qtype]

            for e in range(num_experts):
                qweight_cpu = w13_qweight[e].cpu().numpy()
                rows = w13_qweight[e].shape[0]
                cols = w13_qweight[e].shape[1] // type_size * block_size

                dequant_np = gguf_dequantize(qweight_cpu.flatten(), w13_qtype)
                dequant = (
                    torch.from_numpy(dequant_np)
                    .to(dtype=self.params_dtype, device=w13_qweight.device)
                    .reshape(rows, cols)
                    .contiguous()
                )
                w13_dequant_list.append(dequant)

            w13_full = torch.stack(w13_dequant_list, dim=0)
            layer.register_buffer(
                "w13_dequant", npu_format_cast(w13_full), persistent=False
            )
        else:
            layer.register_buffer(
                "w13_dequant", npu_format_cast(w13_qweight.data), persistent=False
            )

        # Pre-dequantize w2 weights (down projection)
        w2_qweight = layer.w2_qweight
        w2_qtype = layer.w2_qweight_type.weight_type

        if w2_qtype not in UNQUANTIZED_TYPES:
            num_experts = w2_qweight.shape[0]
            w2_dequant_list = []

            block_size, type_size = gguf.GGML_QUANT_SIZES[w2_qtype]

            for e in range(num_experts):
                qweight_cpu = w2_qweight[e].cpu().numpy()
                rows = w2_qweight[e].shape[0]
                cols = w2_qweight[e].shape[1] // type_size * block_size

                dequant_np = gguf_dequantize(qweight_cpu.flatten(), w2_qtype)
                dequant = (
                    torch.from_numpy(dequant_np)
                    .to(dtype=self.params_dtype, device=w2_qweight.device)
                    .reshape(rows, cols)
                    .contiguous()
                )
                w2_dequant_list.append(dequant)

            w2_full = torch.stack(w2_dequant_list, dim=0)

            layer.register_buffer(
                "w2_dequant", npu_format_cast(w2_full), persistent=False
            )
        else:
            layer.register_buffer(
                "w2_dequant", npu_format_cast(w2_qweight.data), persistent=False
            )

        if hasattr(layer, "w2_qweight"):
            del layer.w2_qweight
        if hasattr(layer, "w13_qweight"):
            del layer.w13_qweight

        # GGUF keeps full (non-intermediate-sharded) expert weights, so the
        # Ascend finalize has to all-gather the hidden dim on its own.
        from sglang.srt.hardware_backend.npu.moe import (
            standard_dispatch as ascend_dispatch,
        )

        ascend_dispatch.set_finalize_all_gather(layer)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        layer.w13_kernel = self.w13_kernel
        layer.w2_kernel = self.w2_kernel
        moe_runner_config.layer = layer
        moe_runner_config.use_tp_all_gather_activation = True
        self.moe_runner_config = moe_runner_config
        backend = get_moe_runner_backend()
        if backend.is_auto():
            backend = MoeRunnerBackend.ASCEND
        self.runner = MoeRunner(backend, moe_runner_config)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo

        quant_info = AscendQuantInfo(
            w13_weight=layer.w13_dequant,
            w2_weight=layer.w2_dequant,
            w13_weight_bias=getattr(layer, "w13_weight_bias", None),
            w2_weight_bias=getattr(layer, "w2_weight_bias", None),
            w13_scale_bias=getattr(layer, "w13_scale_bias", None),
            w2_scale_bias=getattr(layer, "w2_scale_bias", None),
        )
        return self.runner.run(dispatch_output, quant_info)


class GGUFEmbeddingAscendMethod(GGUFLinearAscendMethod):
    """Embedding method for GGUF on Ascend NPU."""

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        return torch.embedding(layer.dequantized_weight, x)

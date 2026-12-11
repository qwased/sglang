# Hy-MT3 GGUF 16 GB VRAM integration branch

This branch is a **local integration / optimization baseline**, not an upstream PR
branch. It combines:

- the four upstream-ready model-support changes (#57378–#57381);
- the Stage 4–6 dense/MoE MMQ performance work from the `sglang==1.0.0`
  deployment;
- the upstream IQ3_S table correction from PR #47642 (open, applied here as a
  local patch).

The goal is a reproducible single source tree for continued 16 GB-VRAM tuning on
`Hy-MT3-30B-A3B-IQ2.gguf` and `APEX-I-Mini` GGUF.

## Baseline results (IQ2, RTX 5070 Ti 16 GiB, c12)

| Metric | Before | Current |
|---|---:|---:|
| MoE kernel, 47 layers, tokens=2048 | 2499.33 ms | 154.04 ms (16.23×) |
| Prefill 2048-token chunk | 702.96 tok/s | 3003.80 tok/s |
| `agg_decode` | 145.93 tok/s | 388.97 tok/s (2.67×) |
| `agg_total` | 456.06 tok/s | 1190.30 tok/s (2.61×) |
| TTFT avg | 16.19 s | 2.29 s |
| Peak VRAM | 15945 MiB | 16061 / 16303 MiB |

Stage 6 is accepted with `SGLANG_GGUF_PREFILL_MODE=a8` retained as a fallback.
See `/home/yangz/hymt3/docs/performance/GGUF_IQ2_PERF_OPT.md` and `/home/yangz/hymt3/reports/`
for the full logs.

## What is in the tree

- Model support: HYV3 GGUF name map, native config/tokenizer builder, embedding
  `quant_config`, unquantized matmul dtype alignment.
- `srt/layers/quantization/gguf.py`: dense split-K MMQ (Stage 4/5), large-M
  prefill MMQ (Stage 6), IQ2/IQ3 MoE MMQ/dequant-GEMM routing, MoE weight
  materialization, optional route-stats hook.
- New JIT kernels:
  - `kernels/ops/gemm/gguf_mul_mat_mmq.py`
  - `kernels/ops/moe/gguf_moe_mmq.py`
  - `kernels/ops/moe/gguf_moe_dequant_gemm.py`
  - `kernels/jit/csrc/gemm/gguf_mul_mat_mmq.cuh`
  - `kernels/jit/csrc/gemm/gguf_dense_formats.cuh`
  - `kernels/jit/csrc/moe/gguf_moe_mmq.cuh`
  - `kernels/jit/csrc/moe/gguf_moe_dequant_gemm.cuh`
- `srt/model_loader/weight_utils.py`: BF16/F16 raw-byte handling for both normal
  and packed-expert weights.
- `kernels/aot/.../ggml-common.h`: corrected `iq3xs_grid` table from #47642.

## Upstream PR map

| PR | Status | Handling here |
|---|---|---|
| #57378 | open (ours) | Included as commit `feat(gguf): add HYV3 tensor name map` |
| #57379 | open (ours) | Included as commit `feat(gguf): reconstruct HYV3 config and tokenizer` |
| #57380 | open (ours) | Included as commit `fix(hunyuan_v3): pass quant_config` |
| #57381 | open (ours) | Included as commit `fix(gguf): align unquantized dtype` |
| #53166 | open | Equivalent CUDA MoE materialization is present locally; Qwen3-specific changes are not cherry-picked |
| #52756 | merged | Already in `main` |
| #47642 | open | Applied as a local patch (IQ3_S table) |
| #36122 / #43650 / #46428 | closed, unmerged | Not cherry-picked; kept as reference for the later performance PR |

Do **not** open a new upstream PR from this branch directly. Split model-support
changes into #57378–#57381-style focused PRs; performance changes need a separate
issue and maintainer agreement first.

## Next optimization targets

1. Reproduce the Stage 6 baseline from this branch on a clean server start.
2. Re-profile Stage 7 buckets: MoE is near the bandwidth wall; focus on
   non-MoE launch overhead, Q8 quantize/copy, and attention.
3. Evaluate whether Q5_K/Q6_K/Q8_0 prefill routes help APEX and IQ2 without
   increasing peak VRAM above the 16 GB safety margin.
4. Keep `SGLANG_GGUF_PREFILL_MODE=a8` as the deterministic audit fallback.

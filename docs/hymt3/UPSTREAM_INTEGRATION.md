# Upstream integration notes

## Why this branch exists

The deployed performance stack lived only in
`/home/yangz/sglang-env/lib/python3.12/site-packages/sglang` plus loose patch
files. That is fragile:

- four source files and seven kernel files must match exactly;
- Stage 6 and route-stats hooks are interleaved with the Stage 1–5 code;
- a site-packages refresh can silently lose the performance work;
- benchmark results cannot be tied to a git commit.

This branch makes that state reproducible and reviewable. It is **not** a
replacement for the focused upstream PRs: upstream review should stay small
(#57378–#57381), while performance code remains local until maintainers agree on
the kernel direction.

## Why not put everything into one upstream PR

- #36122, #43650 and #46428 show that large I-quant MMQ PRs are not merged
  without prior design agreement.
- #47642 (IQ3_S table) and #53166 (CUDA MoE materialization) are still open and
  will change the surrounding code.
- A combined PR would mix model support (low-risk, reviewable) with 1k+ lines of
  JIT kernels (needs benchmarks and numerical review).

## Merge mechanics

`gguf.py` and `weight_utils.py` were merged with a three-way merge:

- base: the stock `sglang==1.0.0` file from the review package;
- ours: the current production snapshot from site-packages;
- upstream: `main@d8fff3b`.

This preserves upstream changes that landed after the local package snapshot
(for example the `is_gated` / `relu2` MoE path in `fused_moe_gguf`) while adding
the Stage 4–6 performance code.

## Validation status

- `gguf.py`, `weight_utils.py` and all new kernel modules import successfully
  with `PYTHONPATH=/home/yangz/hymt3/sglang/python`.
- CPU model-support tests from #57378–#57381 pass.
- GPU kernel boundary suite: **9/9 passed** (`test/manual/kernels/quantization/test_gguf_boundary_fixes.py`, RTX 5070 Ti, 30.7 s).
- Full server smoke test from this branch passed on 2026-12-12:
  - weight load 113.34 s, 12.41 GB loaded;
  - 24576-token FP8 KV cache allocated;
  - decode CUDA graph bs=1..12 captured;
  - `POST /v1/chat/completions` returned a correct translation (`今天天气不错。`).

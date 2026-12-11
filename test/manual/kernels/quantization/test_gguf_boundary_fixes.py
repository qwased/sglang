"""Boundary & regression test suite for Hy-MT3 GGUF MMQ / MoE kernel fixes.

Covers the fixes adopted in ``FIX_AND_STAGE7_PLAN.md`` (Phase 1):

* P0 #1  ``split_k`` clamping to ``active_splits`` (no uninitialized partial read)
* P0 #3  reduce ``vec4`` path requires an 8-byte aligned ``output`` base pointer
* P0 #4  MoE dequant-GEMM ``expert_id`` upper bound + negative ``tok_slot`` guard
* P1 #6  ``gguf_moe_mmq()`` forwards ``quant_type`` to ``_select_mmq_config``
* P1 #7  ``_DENSE_MMQ_PREWARMED`` is a per-dtype ``set``
* P2 #11 ``m_rows == 0`` returns before any allocation / JIT launch

Deliberately **not** tested as a patch regression (see plan §2.1/§2.4):
the redundant ``weight_row_stride`` CHECK added by patch 01 — the pre-existing
``TensorMatcher::ensure_alignment`` already enforces it.  The documenting test
below behaves identically before and after the patch.

Run on the RTX 5070 Ti environment:
    cd /home/yangz/hymt3/sglang
    PYTHONPATH=python /home/yangz/sglang-env/bin/python -m pytest -v \
        test/manual/kernels/quantization/test_gguf_boundary_fixes.py
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA GPU required for GGUF kernel tests"
)


# --------------------------------------------------------------------------- #
# Packed-weight helpers
# --------------------------------------------------------------------------- #
def _make_random_q3k_weight(nrows: int, k: int, device: str = "cuda") -> torch.Tensor:
    """Create a valid-size packed Q3_K weight tensor (110 B per 256 weights)."""
    assert k % 256 == 0
    packed_cols = (k // 256) * 110
    # Small deterministic byte patterns; d at bytes 108..109 is overwritten with 0.01.
    w = torch.randint(0, 64, (nrows, packed_cols), dtype=torch.uint8, device=device)
    w_blocks = w.view(nrows, k // 256, 110)
    w_blocks[:, :, 108] = 0x1E  # fp16 0.01, little endian
    w_blocks[:, :, 109] = 0x21
    return w.contiguous()


def _make_random_q4k_weight(nrows: int, k: int, device: str = "cuda") -> torch.Tensor:
    """Create a valid-size packed Q4_K weight tensor (144 B per 256 weights)."""
    assert k % 256 == 0
    packed_cols = (k // 256) * 144
    w = torch.randint(0, 64, (nrows, packed_cols), dtype=torch.uint8, device=device)
    w_blocks = w.view(nrows, k // 256, 144)
    # dm (half2) at bytes 0..3: d = 0.01, dmin = 0.005
    w_blocks[:, :, 0] = 0x1E
    w_blocks[:, :, 1] = 0x21
    w_blocks[:, :, 2] = 0x1E
    w_blocks[:, :, 3] = 0x1D
    return w.contiguous()


# --------------------------------------------------------------------------- #
# P0 #1 -- split_k on a K that is not divisible by split_k
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "qtype,make_weight",
    [(11, _make_random_q3k_weight), (12, _make_random_q4k_weight)],
    ids=["q3k", "q4k"],
)
def test_p0_split_k_non_divisible_k_no_uninitialized_garbage(qtype, make_weight):
    """K=1536 (6 blocks) with split_k=4: previously split 3 was empty but still
    summed by the reduce kernel, reading uninitialized ``partial[3]``.

    With the ``active_splits`` clamp the launch uses 3 splits and only
    initialized slices are reduced.
    """
    from sglang.kernels.ops.gemm.gguf_mul_mat_mmq import gguf_mul_mat_mmq

    nrows = 512
    x = torch.randn(16, 1536, dtype=torch.bfloat16, device="cuda")
    w = make_weight(nrows, 1536)
    assert w.shape[1] in (660, 864)  # 6 * 110 / 6 * 144 bytes

    ref = gguf_mul_mat_mmq(x, w, type=qtype, split_k=1, block_m=16, config_id=0)
    assert torch.isfinite(ref).all(), "reference split_k=1 produced non-finite values"

    # Poison the allocator block that the split_k=4 `partial` scratch will reuse,
    # so any read of an unwritten split shows up as NaN instead of luck.
    poison = torch.full(
        (4, 16, nrows), float("nan"), dtype=torch.float32, device="cuda"
    )
    del poison

    got = gguf_mul_mat_mmq(x, w, type=qtype, split_k=4, block_m=16, config_id=0)
    assert torch.isfinite(got).all(), (
        "split_k=4 produced NaN/Inf from an uninitialized partial slice!"
    )
    cos = F.cosine_similarity(got.flatten().float(), ref.flatten().float(), dim=0).item()
    assert cos > 0.99999, f"split_k=4 diverged from split_k=1: cos={cos}"


# --------------------------------------------------------------------------- #
# P0 #3 -- vec4 reduce store alignment
# --------------------------------------------------------------------------- #
def test_p0_reduce_vec4_misaligned_output_base_pointer():
    """A 2-byte aligned ``output`` base must take the scalar reduce path."""
    from sglang.kernels.ops.gemm.gguf_mul_mat_mmq import gguf_mul_mat_mmq

    x = torch.randn(16, 2048, dtype=torch.bfloat16, device="cuda")
    w = _make_random_q3k_weight(256, 2048)

    # Shift the storage offset by 1 bf16 (2 bytes) -> not 8-byte aligned.
    backing = torch.empty((16 * 256 + 1,), dtype=torch.bfloat16, device="cuda")
    misaligned_out = backing[1:].view(16, 256)
    assert (misaligned_out.data_ptr() & 7) != 0

    ref = gguf_mul_mat_mmq(x, w, type=11, split_k=4, block_m=16, config_id=0)
    got = gguf_mul_mat_mmq(
        x, w, type=11, split_k=4, block_m=16, config_id=0, out=misaligned_out
    )
    torch.cuda.synchronize()
    assert torch.allclose(got, ref, atol=1e-2, rtol=1e-2)


def test_stage5_out_n_offset_matches_plain_output():
    """``out_n_offset`` (k/v column slice of a preallocated QKV buffer) matches."""
    from sglang.kernels.ops.gemm.gguf_mul_mat_mmq import gguf_mul_mat_mmq

    x = torch.randn(16, 2048, dtype=torch.bfloat16, device="cuda")
    w = _make_random_q3k_weight(256, 2048)
    nrows, offset = 256, 64

    ref = gguf_mul_mat_mmq(x, w, type=11, split_k=4, block_m=16, config_id=0)
    out = torch.empty((16, nrows + offset), dtype=torch.bfloat16, device="cuda")
    got = gguf_mul_mat_mmq(
        x, w, type=11, split_k=4, block_m=16, config_id=0, out=out, out_n_offset=offset
    )
    assert got is out
    torch.cuda.synchronize()
    assert torch.equal(got[:, offset:], ref), "out_n_offset slice differs from plain output"


# --------------------------------------------------------------------------- #
# Plan §2.4 -- documents existing ensure_alignment behaviour (NOT a patch test)
# --------------------------------------------------------------------------- #
def test_weight_row_stride_alignment_is_enforced_by_matcher():
    """Documents the pre-existing ``TensorMatcher::ensure_alignment`` contract.

    Q3_K/Q4_K blocks: Q4_K has ``half2 dm`` so ``alignof(block_q4_K) == 4``, Q3_K
    only ``half d`` so ``alignof == 2``.  A row stride that violates that
    alignment is rejected on the host side before any launch.  This is
    identical before and after patch 01 and must not be read as a regression
    test for the redundant ``CHECK_HOST(weight_row_stride % ...)``.
    """
    from sglang.kernels.ops.gemm.gguf_mul_mat_mmq import gguf_mul_mat_mmq

    x = torch.randn(16, 768, dtype=torch.bfloat16, device="cuda")
    # Q4_K (type 12): packed row length = 3 * 144 = 432 B; pad the row to 434 B.
    # 434 is even but not a multiple of 4 -> ensure_alignment must reject it.
    w_pad = torch.zeros((64, 434), dtype=torch.uint8, device="cuda")
    w_view = w_pad[:, :432]
    assert w_view.stride(0) == 434, "test precondition: 2-byte, not 4-byte aligned stride"

    with pytest.raises(Exception):
        gguf_mul_mat_mmq(x, w_view, type=12, split_k=1, block_m=16, config_id=0)


# --------------------------------------------------------------------------- #
# P0 #4 -- MoE dequant-GEMM routing guards
# --------------------------------------------------------------------------- #
def test_p0_moe_dequant_gemm_out_of_range_expert_and_negative_tok_slot():
    """``expert_id >= num_experts`` and ``tok_slot < 0`` must not touch memory."""
    from sglang.kernels.ops.moe.gguf_moe_dequant_gemm import (
        _jit_gguf_moe_dequant_gemm_module,
    )

    num_experts, n, k, tokens, top_k = 4, 128, 256, 4, 2
    x = torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
    w = _make_random_q3k_weight(num_experts * n, k).view(num_experts, n, -1)
    # Deliberately inject expert_id == num_experts (out of bounds) and tok_slot == -1.
    sorted_token_ids = torch.full((16,), -1, dtype=torch.int32, device="cuda")
    sorted_token_ids[0] = 0
    expert_ids = torch.tensor([num_experts], dtype=torch.int32, device="cuda")
    num_tokens_post_padded = torch.tensor([16], dtype=torch.int32, device="cuda")
    # Canary row directly in front of `out`: tok_slot == -1 writes to
    # `out[-1 * n + col]`, which lands inside this prefix if the guard is missing.
    rows = tokens * top_k
    buf = torch.full((n + rows * n,), 99.0, dtype=torch.bfloat16, device="cuda")
    out = buf[n:].view(rows, n)

    mod = _jit_gguf_moe_dequant_gemm_module(torch.bfloat16, 11, 16, 64, 32, False)
    mod.run(
        x,
        w,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        out,
        top_k,
        n,
        tokens,
    )
    torch.cuda.synchronize()
    assert (out[0] == 0).all(), "out-of-range expert_id should zero the valid route cleanly"
    assert (out[1:] == 99.0).all(), "negative tok_slot routes must not write to output"
    assert (buf[:n] == 99.0).all(), "negative tok_slot wrote before the output buffer"


# --------------------------------------------------------------------------- #
# P1 #6 -- quant_type forwarding into config selection
# --------------------------------------------------------------------------- #
def test_p1_gguf_moe_mmq_forwards_quant_type(monkeypatch):
    """``gguf_moe_mmq()`` must pass ``quant_type=type`` into ``_select_mmq_config``."""
    import sglang.kernels.ops.moe.gguf_moe_mmq as moe_mmq

    tokens, top_k, row, experts = 12, 8, 256, 128
    total_routes = tokens * top_k  # 96 -> avg 0.75 routes/expert

    seen: dict = {}
    real_select = moe_mmq._select_mmq_config

    def spy_select(total_routes, num_experts, quant_type=None):
        seen["select"] = (total_routes, num_experts, quant_type)
        return real_select(total_routes, num_experts, quant_type=quant_type)

    def fake_align(ids_2d, block_m, num_experts, pad_expert_ids=False):
        return (
            torch.zeros((total_routes,), dtype=torch.int32, device="cuda"),
            torch.zeros((1,), dtype=torch.int32, device="cuda"),
            torch.ones((1,), dtype=torch.int32, device="cuda"),
        )

    def fake_aligned(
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
        config_id=0,
    ):
        seen["aligned"] = {"block_m": block_m, "config_id": config_id, "type": type}
        return torch.empty(
            (tokens * top_k, row), dtype=input.dtype, device=input.device
        )

    monkeypatch.setattr(moe_mmq, "_select_mmq_config", spy_select)
    monkeypatch.setattr(moe_mmq, "moe_align_block_size", fake_align)
    monkeypatch.setattr(moe_mmq, "gguf_moe_mmq_aligned", fake_aligned)

    x = torch.randn(tokens, 256, dtype=torch.bfloat16, device="cuda")
    w = _make_random_q3k_weight(experts * row, 256).view(experts, row, -1)
    topk_ids = torch.zeros((tokens, top_k), dtype=torch.int32, device="cuda")

    out = moe_mmq.gguf_moe_mmq(
        x, w, topk_ids, top_k=top_k, type=11, row=row, tokens=tokens
    )

    assert seen["select"] == (total_routes, experts, 11), (
        f"_select_mmq_config did not receive quant_type=11: {seen['select']}"
    )
    # Q3_K routing table -> (block_m=16, config_id=1) at avg 0.75 routes/expert.
    assert seen["aligned"]["block_m"] == 16
    assert seen["aligned"]["config_id"] == 1
    assert out.shape == (total_routes, row)


# --------------------------------------------------------------------------- #
# P1 #7 -- per-dtype prewarm bookkeeping
# --------------------------------------------------------------------------- #
def test_p1_prewarm_dense_mmq_tracks_per_dtype(monkeypatch):
    """``_prewarm_dense_mmq`` must prewarm *both* dtypes and be idempotent."""
    from sglang.srt.layers.quantization import gguf as gguf_mod

    assert isinstance(gguf_mod._DENSE_MMQ_PREWARMED, set)

    gguf_mod._DENSE_MMQ_PREWARMED.clear()
    warmed: list = []
    monkeypatch.setattr(gguf_mod, "prewarm_dense_mmq", lambda dt: warmed.append(dt))

    gguf_mod._prewarm_dense_mmq(torch.bfloat16)
    gguf_mod._prewarm_dense_mmq(torch.float16)
    gguf_mod._prewarm_dense_mmq(torch.bfloat16)  # must be a no-op now

    assert gguf_mod._DENSE_MMQ_PREWARMED == {torch.bfloat16, torch.float16}
    assert warmed == [torch.bfloat16, torch.float16]


# --------------------------------------------------------------------------- #
# P2 #11 -- M == 0 must not reach the JIT module
# --------------------------------------------------------------------------- #
def test_p2_dense_mmq_zero_rows_early_return(monkeypatch):
    """``m_rows == 0`` returns an empty [0, N] tensor without launching or
    allocating the q8_1 / split-K scratch buffers.

    Asserting on the ``torch.empty`` call sites is what distinguishes the fix:
    the pre-patch code also skipped the *launch*, but still allocated
    ``quantized_input`` and ``partial`` before the M == 0 check.
    """
    import sglang.kernels.ops.gemm.gguf_mul_mat_mmq as m

    def boom(*args, **kwargs):
        raise AssertionError("JIT module must not be called for M=0")

    monkeypatch.setattr(m, "_jit_gguf_mul_mat_mmq_module", boom)

    x = torch.empty((0, 2048), dtype=torch.bfloat16, device="cuda")
    w = _make_random_q3k_weight(256, 2048)

    allocations: list = []
    real_empty = torch.empty

    def spy_empty(*args, **kwargs):
        shape = args[0] if args else kwargs.get("size")
        allocations.append((tuple(shape) if isinstance(shape, (tuple, list)) else shape,
                            kwargs.get("dtype")))
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", spy_empty)
    out = m.gguf_mul_mat_mmq(x, w, type=11)
    monkeypatch.undo()

    assert out.shape == (0, 256)
    assert out.dtype == torch.bfloat16
    assert out.device == x.device
    assert allocations == [((0, 256), torch.bfloat16)], (
        f"M=0 must only allocate the output tensor, got {allocations}"
    )
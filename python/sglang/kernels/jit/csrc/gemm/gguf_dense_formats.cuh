#pragma once

// Dense (non-grouped) MMQ weight decoders for the dense split-K kernel.
//
// Kept in a separate header on purpose: `gguf_moe_mmq.cuh` owns the grouped MoE
// specialisations (Q3_K<11>/Q4_K<12>/IQ3_S<21>/IQ2_S<22>) and must stay
// untouched. Only the `MoeMmqFormat` primary template + the shared smem/q8_1
// helpers are reused from there.
//
// Contract consumed by gguf_mul_mat_mmq.cuh (see MoeMmqFormat<11>):
//   block_t / kBlockSize / kBlockBytes / kAlignment
//   decode(w_ptr, ib32 = 0..7, int (&w)[8], float& sc1, float& sc2)
//     w[0..3] -> weights 4k..4k+3 of the group's first 16 (q8 bytes 0..15)
//     w[4..7] -> weights 4k..4k+3 of the group's second 16 (q8 bytes 16..31)
//   dot(w, sc1, sc2, q8_0, q8_1, ds8)
//
//   14 = Q6_K : ql[128] + qh[64] + int8 scales[16] + half d  (210 B / 256 w)
//   13 = Q5_K : dm(half2) + scales[12] + qh[32] + qs[128]       (176 B / 256 w)
//    8 = Q8_0 : packed as 8 consecutive 34-byte blocks per 256 weights so the
//               plain Q8_0 layout can ride the same 256-element super-block
//               contract (272 B / 256 w); the dense kernel is unchanged.

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/quantization/gguf/vecdotq.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>

#include "../moe/gguf_moe_mmq.cuh"

namespace sglang {
namespace gguf {

// ---------------------------------------------------------------------------
// Q6_K (GGML type 14).
//
// Bit order, per ggml `dequantize_row_q6_K` (authoritative, same as
// `vec_dot_q6_K_q8_1` in vecdotq.cuh):
//   ql[l + 0]  low  nibble + (qh[l] >> 0 & 3) << 4 -> weights l        (l = 0..31)
//   ql[l + 32] low  nibble + (qh[l] >> 2 & 3) << 4 -> weights l + 32
//   ql[l + 0]  high nibble + (qh[l] >> 4 & 3) << 4 -> weights l + 64
//   ql[l + 32] high nibble + (qh[l] >> 6 & 3) << 4 -> weights l + 96
// with two int8 scales per 32-weight group (`scales[2*ib32]`, `scales[2*ib32+1]`)
// and the -32 zero point baked into the int8 lane (same trick as Q3_K), so the
// dot product stays a pure dp4a chain.
// ---------------------------------------------------------------------------
template <>
struct MoeMmqFormat<14> {
  using block_t = block_q6_K;
  static constexpr int kBlockSize = QK_K;
  static constexpr int kBlockBytes = sizeof(block_q6_K);
  static constexpr int kAlignment = alignof(block_q6_K);

  static __device__ __forceinline__ void decode(
      const void* __restrict__ w_ptr,
      int ib32,
      int (&w)[8],
      float& sc1,
      float& sc2) {
    static_assert(sizeof(block_q6_K) == 210, "unexpected block_q6_K size");
    const block_q6_K* bq6 = reinterpret_cast<const block_q6_K*>(w_ptr);
    // ib32 -> 128-element half (0/1), 32-element group g (0..3):
    //   g&1 selects the ql byte window (+0 / +32), g>=2 selects the high nibble,
    //   2*g is the qh bit-pair shift.
    const int half = ib32 >> 2;
    const int g = ib32 & 3;
    const int nib = (g >= 2) ? 4 : 0;
    const int qh_shift = 2 * g;

    const uint8_t* ql = bq6->ql + 64 * half + 32 * (g & 1);
    const uint8_t* qh = bq6->qh + 32 * half;

    const float d = __half2float(bq6->d);
    sc1 = d * static_cast<float>(static_cast<int>(bq6->scales[2 * ib32]));
    sc2 = d * static_cast<float>(static_cast<int>(bq6->scales[2 * ib32 + 1]));

    // First 16 weights -> w[0..3], next 16 -> w[4..7]. `get_int_b2` keeps the
    // 2-byte alignment contract of the packed weight rows.
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t ql4 = static_cast<uint32_t>(get_int_b2(ql + 16 * t, i));
        const uint32_t qh4 = static_cast<uint32_t>(get_int_b2(qh + 16 * t, i));
        const uint32_t q = ((ql4 >> nib) & 0x0F0F0F0Fu) |
                           (((qh4 >> qh_shift) & 0x03030303u) << 4);
        // 0..63 -> -32..31 per int8 lane, so dp4a needs no min term.
        w[4 * t + i] = static_cast<int>(__vsub4(q, 0x20202020u));
      }
    }
  }

  static __device__ __forceinline__ float dot(
      const int (&w)[8],
      float sc1,
      float sc2,
      const int4& q8_0,
      const int4& q8_1,
      const half2& ds8) {
    int sumi1 = __dp4a(w[0], q8_0.x, 0);
    sumi1 = __dp4a(w[1], q8_0.y, sumi1);
    sumi1 = __dp4a(w[2], q8_0.z, sumi1);
    sumi1 = __dp4a(w[3], q8_0.w, sumi1);
    int sumi2 = __dp4a(w[4], q8_1.x, 0);
    sumi2 = __dp4a(w[5], q8_1.y, sumi2);
    sumi2 = __dp4a(w[6], q8_1.z, sumi2);
    sumi2 = __dp4a(w[7], q8_1.w, sumi2);
    const float d8 = __low2float(ds8);
    return d8 * (sc1 * static_cast<float>(sumi1) + sc2 * static_cast<float>(sumi2));
  }
};

// ---------------------------------------------------------------------------
// Q5_K (GGML type 13).
//
// Bit order, verified against `dequantize_row_q5_K` (block 176 B, 8 groups of
// 32 weights). For group g = 0..7 and element l = 0..31 (weight e = 32*g + l):
//   low 4 bits : qs[32*(g>>1) + l], nibble g&1     (same packing as Q4_K)
//   high bit   : (qh[l] >> g) & 1                  (byte e&31, bit e>>5)
//   scale/min  : 6-bit `scales[]` unpack of get_scale_min_k4(g), applied as
//                dm.x * sc and dm.y * m (dm = half2 at the block start)
// so the dot keeps the Q4_K shape: d8*(sc1*sumi_d - sc2*sumi_m).
// The qh layout was checked with a numpy decoder against `ggml_dequantize`
// (max |diff| 2.5e-5 on blk.1.ffn_gate_shexp row 0); the alternative
// "qh word = e>>5, bit = e&31" reading gives cos 0.059, i.e. is wrong.
// ---------------------------------------------------------------------------
template <>
struct MoeMmqFormat<13> {
  using block_t = block_q5_K;
  static constexpr int kBlockSize = QK_K;
  static constexpr int kBlockBytes = sizeof(block_q5_K);
  static constexpr int kAlignment = alignof(block_q5_K);

  static __device__ __forceinline__ void decode(
      const void* __restrict__ w_ptr,
      int ib32,
      int (&w)[8],
      float& sc1,
      float& sc2) {
    static_assert(sizeof(block_q5_K) == 176, "unexpected block_q5_K size");
    const block_q5_K* bq5 = reinterpret_cast<const block_q5_K*>(w_ptr);
    const float2 dmf = __half22float2(bq5->dm);
    uint8_t sc_u8, mn_u8;
    if (ib32 < 4) {
      sc_u8 = bq5->scales[ib32] & 0x3f;
      mn_u8 = bq5->scales[ib32 + 4] & 0x3f;
    } else {
      const int r = ib32 - 4;
      sc_u8 = (bq5->scales[ib32 + 4] & 0x0f) | ((bq5->scales[r] & 0xc0) >> 2);
      mn_u8 = (bq5->scales[ib32 + 4] >> 4) | ((bq5->scales[r + 4] & 0xc0) >> 2);
    }
    sc1 = dmf.x * static_cast<float>(sc_u8);
    sc2 = dmf.y * static_cast<float>(mn_u8);

    const uint8_t* qs = bq5->qs + 32 * (ib32 >> 1);
    const int shift = 4 * (ib32 & 1);
    const uint8_t* qh = bq5->qh;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      // `get_int_b2` keeps the 2-byte alignment contract of packed weight rows:
      // 4 consecutive low-nibble bytes and 4 consecutive qh bytes.
      const uint32_t q4 = static_cast<uint32_t>(get_int_b2(qs + 4 * i, 0));
      const uint32_t h4 = static_cast<uint32_t>(get_int_b2(qh + 4 * i, 0));
      const uint32_t hm = ((h4 >> ib32) & 0x01010101u) << 4;
      w[i] = static_cast<int>(((q4 >> shift) & 0x0F0F0F0Fu) | hm);
    }
  }

  static __device__ __forceinline__ float dot(
      const int (&w)[8],
      float sc1,
      float sc2,
      const int4& q8_0,
      const int4& q8_1,
      const half2& ds8) {
    int sumi_d = __dp4a(w[0], q8_0.x, 0);
    sumi_d = __dp4a(w[1], q8_0.y, sumi_d);
    sumi_d = __dp4a(w[2], q8_0.z, sumi_d);
    sumi_d = __dp4a(w[3], q8_0.w, sumi_d);
    sumi_d = __dp4a(w[4], q8_1.x, sumi_d);
    sumi_d = __dp4a(w[5], q8_1.y, sumi_d);
    sumi_d = __dp4a(w[6], q8_1.z, sumi_d);
    sumi_d = __dp4a(w[7], q8_1.w, sumi_d);
    // Min term exactly like ggml's MMQ path (vec_dot_q5_K_q8_1_impl_mmq uses
    // ds8.y, the fp16-rounded sum of the *float* activations) -- not
    // d8*sum(q8). This keeps the served prefill numerics on top of the native
    // a8 path (quality sha1), unlike the MoE-side Q4_K decoder's d8*sumi_m.
    const float d8 = __low2float(ds8);
    const float s8 = __high2float(ds8);
    return d8 * (sc1 * static_cast<float>(sumi_d)) - sc2 * s8;
  }
};

// ---------------------------------------------------------------------------
// Q8_0 (GGML type 8) as a pseudo 256-weight super block: eight consecutive
// 34-byte `block_q8_0` rows (272 B), i.e. the native GGUF row layout.
// `decode(ib32)` reads block #ib32, which owns exactly the 32 weights that the
// dense kernel pairs with q8_1 block `ib32`. No zero point, one fp16 scale.
// ---------------------------------------------------------------------------
struct alignas(2) block_q8_0_x8 {
  block_q8_0 blk[8];
};
static_assert(sizeof(block_q8_0_x8) == 8 * sizeof(block_q8_0), "Q8_0 pseudo block");

template <>
struct MoeMmqFormat<8> {
  using block_t = block_q8_0_x8;
  static constexpr int kBlockSize = QK_K;
  static constexpr int kBlockBytes = sizeof(block_q8_0_x8);
  static constexpr int kAlignment = 2;

  static __device__ __forceinline__ void decode(
      const void* __restrict__ w_ptr,
      int ib32,
      int (&w)[8],
      float& sc1,
      float& sc2) {
    const block_q8_0* bq8 =
        reinterpret_cast<const block_q8_0_x8*>(w_ptr)->blk + ib32;
    const float d = __half2float(bq8->d);
    sc1 = d;
    sc2 = d;
    // qs is only 2-byte aligned inside the packed row (half d first).
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w[i] = get_int_from_int8(bq8->qs, i);
      w[4 + i] = get_int_from_int8(bq8->qs, 4 + i);
    }
  }

  static __device__ __forceinline__ float dot(
      const int (&w)[8],
      float sc1,
      float sc2,
      const int4& q8_0,
      const int4& q8_1,
      const half2& ds8) {
    (void)sc2;
    int sumi = __dp4a(w[0], q8_0.x, 0);
    sumi = __dp4a(w[1], q8_0.y, sumi);
    sumi = __dp4a(w[2], q8_0.z, sumi);
    sumi = __dp4a(w[3], q8_0.w, sumi);
    sumi = __dp4a(w[4], q8_1.x, sumi);
    sumi = __dp4a(w[5], q8_1.y, sumi);
    sumi = __dp4a(w[6], q8_1.z, sumi);
    sumi = __dp4a(w[7], q8_1.w, sumi);
    const float d8 = __low2float(ds8);
    return (d8 * sc1) * static_cast<float>(sumi);
  }
};

}  // namespace gguf
}  // namespace sglang
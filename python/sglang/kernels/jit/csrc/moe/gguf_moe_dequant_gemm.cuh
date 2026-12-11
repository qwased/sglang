#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cstring>
#include <limits>

namespace sglang {
namespace gguf_dequant_gemm {

template <int kQuantType>
struct DequantFormat;

template <>
struct DequantFormat<11> {
  static constexpr int kBlockSize = QK_K;
  static constexpr int kBlockBytes = sizeof(block_q3_K);
  static constexpr int kAlignment = alignof(block_q3_K);
  static constexpr int kGridBytes = 0;
  using block_t = block_q3_K;
};

template <>
struct DequantFormat<12> {
  static constexpr int kBlockSize = QK_K;
  static constexpr int kBlockBytes = sizeof(block_q4_K);
  static constexpr int kAlignment = alignof(block_q4_K);
  static constexpr int kGridBytes = 0;
  using block_t = block_q4_K;
};

template <>
struct DequantFormat<21> {
  static constexpr int kBlockSize = QK_K;
  static constexpr int kBlockBytes = sizeof(block_iq3_s);
  static constexpr int kAlignment = alignof(block_iq3_s);
  static constexpr int kGridBytes = 512 * sizeof(uint32_t);
  using block_t = block_iq3_s;
};

template <>
struct DequantFormat<22> {
  static constexpr int kBlockSize = QK_K;
  static constexpr int kBlockBytes = sizeof(block_iq2_s);
  static constexpr int kAlignment = alignof(block_iq2_s);
  static constexpr int kGridBytes = 1024 * sizeof(uint64_t);
  using block_t = block_iq2_s;
};

template <typename scalar_t>
SGL_DEVICE uint32_t pack_pair(float v0, float v1) {
  if constexpr (std::is_same_v<scalar_t, bf16_t>) {
    bf16x2_t p = __floats2bfloat162_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&p);
  } else {
    fp16x2_t p = __floats2half2_rn(v0, v1);
    return *reinterpret_cast<const uint32_t*>(&p);
  }
}

template <typename scalar_t>
SGL_DEVICE void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (std::is_same_v<scalar_t, bf16_t>) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
#endif
}

template <int kQuantType, typename scalar_t, bool kUseSmemGrid>
SGL_DEVICE uint4 dequant_8_weights(
    const typename DequantFormat<kQuantType>::block_t* __restrict__ bq,
    int ib32,
    int l,
    const void* __restrict__ smem_grid) {
  uint32_t out[4];
  if constexpr (kQuantType == 11) {
    // Q3_K: 8 sub-blocks of 32 elements. Unscramble the 16 6-bit scales
    // from the packed 12-byte header exactly like ggml dequantize_row_q3_K.
    uint32_t aux[4];
    memcpy(aux, bq->scales, 12);
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
    const int g = ib32;              // 32-element group: 0..7
    const int half = g >> 2;         // 0..1, 128-element half
    const int j = g & 3;             // 2-bit plane within the group
    const int is = half * 8 + j * 2 + (l >> 1);
    const float d_sub =
        __half2float(bq->d) * static_cast<float>(static_cast<int>(scales[is]) - 32);
    const int shift = 2 * j;
    const uint8_t* qptr =
        bq->qs + 32 * half + (l >= 2 ? 16 : 0) + (l & 1) * 8;
    const uint8_t* hmptr =
        bq->hmask + (l >= 2 ? 16 : 0) + (l & 1) * 8;
    const uint8_t mbit = static_cast<uint8_t>(1u << g);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e0 = 2 * i;
      const int e1 = e0 + 1;
      const int q0 = (qptr[e0] >> shift) & 3;
      const int q1 = (qptr[e1] >> shift) & 3;
      const int h0 = (hmptr[e0] & mbit) ? 0 : 4;
      const int h1 = (hmptr[e1] & mbit) ? 0 : 4;
      out[i] = pack_pair<scalar_t>(d_sub * static_cast<float>(q0 - h0),
                                   d_sub * static_cast<float>(q1 - h1));
    }
  } else if constexpr (kQuantType == 12) {
    // Q4_K: 8 sub-blocks of 32 elements. j = ib32 / 2, is_high = ib32 & 1
    const int j = ib32 >> 1;
    const int is_high = ib32 & 1;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq->scales);
    uint16_t aux0, aux1;
    if (j < 2) {
      aux0 = scales[j] & 0x3f3f;
      aux1 = scales[j + 2] & 0x3f3f;
    } else {
      aux0 = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
      aux1 = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
    }
    const uint8_t sc = is_high ? (aux0 >> 8) : (aux0 & 0xff);
    const uint8_t m  = is_high ? (aux1 >> 8) : (aux1 & 0xff);
    const float2 dm = __half22float2(bq->dm);
    const float d_sub = dm.x * static_cast<float>(sc);
    const float m_sub = dm.y * static_cast<float>(m);
    const int shift = 4 * is_high;
    const uint8_t* qs = bq->qs + 32 * j + 8 * l;
    const uint32_t q_lo = *reinterpret_cast<const uint32_t*>(qs);
    const uint32_t q_hi = *reinterpret_cast<const uint32_t*>(qs + 4);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float w0 = d_sub * static_cast<float>((q_lo >> (16 * i + 0 + shift)) & 0x0f) - m_sub;
      const float w1 = d_sub * static_cast<float>((q_lo >> (16 * i + 8 + shift)) & 0x0f) - m_sub;
      out[i] = pack_pair<scalar_t>(w0, w1);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float w0 = d_sub * static_cast<float>((q_hi >> (16 * i + 0 + shift)) & 0x0f) - m_sub;
      const float w1 = d_sub * static_cast<float>((q_hi >> (16 * i + 8 + shift)) & 0x0f) - m_sub;
      out[2 + i] = pack_pair<scalar_t>(w0, w1);
    }
  } else if constexpr (kQuantType == 22) {
    // IQ2_S: 8 sub-blocks of 32, l in 0..3 selects 8 weights
    const uint64_t* grid = kUseSmemGrid ? reinterpret_cast<const uint64_t*>(smem_grid) : iq2s_grid;
    const uint8_t sc_byte = bq->scales[ib32];
    const uint8_t ls = (l < 2) ? (sc_byte & 0x0f) : (sc_byte >> 4);
    const float d_sub = __half2float(bq->d) * 0.25f * (0.5f + static_cast<float>(ls));
    const int grid_idx =
        static_cast<int>(bq->qs[4 * ib32 + l]) |
        ((static_cast<int>(bq->qh[ib32]) << (8 - 2 * l)) & 0x300);
    const uint64_t gval = kUseSmemGrid ? grid[grid_idx] : SGLANG_LDG(&grid[grid_idx]);
    const uint32_t g_lo = static_cast<uint32_t>(gval);
    const uint32_t g_hi = static_cast<uint32_t>(gval >> 32);
    const uint8_t sbyte = bq->qs[QK_K / 8 + 4 * ib32 + l];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float m0 = static_cast<float>((g_lo >> (16 * i + 0)) & 0xff);
      const float m1 = static_cast<float>((g_lo >> (16 * i + 8)) & 0xff);
      const float w0 = ((sbyte >> (2 * i + 0)) & 1) ? -(d_sub * m0) : (d_sub * m0);
      const float w1 = ((sbyte >> (2 * i + 1)) & 1) ? -(d_sub * m1) : (d_sub * m1);
      out[i] = pack_pair<scalar_t>(w0, w1);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float m0 = static_cast<float>((g_hi >> (16 * i + 0)) & 0xff);
      const float m1 = static_cast<float>((g_hi >> (16 * i + 8)) & 0xff);
      const float w0 = ((sbyte >> (4 + 2 * i + 0)) & 1) ? -(d_sub * m0) : (d_sub * m0);
      const float w1 = ((sbyte >> (4 + 2 * i + 1)) & 1) ? -(d_sub * m1) : (d_sub * m1);
      out[2 + i] = pack_pair<scalar_t>(w0, w1);
    }
  } else if constexpr (kQuantType == 21) {
    // IQ3_S: 8 sub-blocks of 32, l in 0..3 selects 8 weights (2 grid entries)
    const uint32_t* grid = kUseSmemGrid ? reinterpret_cast<const uint32_t*>(smem_grid) : iq3xs_grid;
    const uint8_t ls = (bq->scales[ib32 >> 1] >> (4 * (ib32 & 1))) & 0x0f;
    const float d_sub = __half2float(bq->d) * 0.5f * (0.5f + static_cast<float>(ls));
    const int qh_val = static_cast<int>(bq->qh[ib32]);
    const int idx0 = static_cast<int>(bq->qs[8 * ib32 + 2 * l + 0]) | ((qh_val << (8 - 2 * l)) & 256);
    const int idx1 = static_cast<int>(bq->qs[8 * ib32 + 2 * l + 1]) | ((qh_val << (7 - 2 * l)) & 256);
    const uint32_t g0 = kUseSmemGrid ? grid[idx0] : SGLANG_LDG(&grid[idx0]);
    const uint32_t g1 = kUseSmemGrid ? grid[idx1] : SGLANG_LDG(&grid[idx1]);
    const uint8_t sbyte = bq->signs[4 * ib32 + l];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float m0 = static_cast<float>((g0 >> (16 * i + 0)) & 0xff);
      const float m1 = static_cast<float>((g0 >> (16 * i + 8)) & 0xff);
      const float w0 = ((sbyte >> (2 * i + 0)) & 1) ? -(d_sub * m0) : (d_sub * m0);
      const float w1 = ((sbyte >> (2 * i + 1)) & 1) ? -(d_sub * m1) : (d_sub * m1);
      out[i] = pack_pair<scalar_t>(w0, w1);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float m0 = static_cast<float>((g1 >> (16 * i + 0)) & 0xff);
      const float m1 = static_cast<float>((g1 >> (16 * i + 8)) & 0xff);
      const float w0 = ((sbyte >> (4 + 2 * i + 0)) & 1) ? -(d_sub * m0) : (d_sub * m0);
      const float w1 = ((sbyte >> (4 + 2 * i + 1)) & 1) ? -(d_sub * m1) : (d_sub * m1);
      out[2 + i] = pack_pair<scalar_t>(w0, w1);
    }
  }
  return make_uint4(out[0], out[1], out[2], out[3]);
}

template <typename scalar_t, int kQuantType, int kBlockM, int kBlockN, int kBlockK, bool kUseSmemGrid = true>
__global__ void __launch_bounds__(256) gguf_moe_dequant_gemm_kernel(
    const scalar_t* __restrict__ input,
    const uint8_t* __restrict__ weights,
    scalar_t* __restrict__ output,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    int total_routes,
    int num_experts,
    int top_k,
    int N,
    int K) {
  static_assert(kBlockN == 64 || kBlockN == 128);
  static_assert(kBlockK == 32 || kBlockK == 64);
  using Format = DequantFormat<kQuantType>;
  using block_t = typename Format::block_t;

  const int n_tile = blockIdx.x;
  const int m_block = blockIdx.y;

  if (m_block * kBlockM >= *num_tokens_post_padded) {
    return;
  }

  const int tid = threadIdx.x;
  const int expert_id = expert_ids[m_block];
  const int n_base = n_tile * kBlockN;

  // Handle sentinel (-1) and out-of-range expert routes cleanly without touching weights.
  if (expert_id < 0 || expert_id >= num_experts) {
    const int m_local = tid >> 2;
    const int n_off = (tid & 3) * (kBlockN / 4);
    if (m_local < kBlockM) {
      const int tok_slot = sorted_token_ids[m_block * kBlockM + m_local];
      if (tok_slot >= 0 && tok_slot < total_routes) {
        for (int i = 0; i < (kBlockN / 4); i += 2) {
          const int n_col = n_base + n_off + i;
          if (n_col < N) {
            *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(tok_slot) * N + n_col]) = 0;
          }
        }
      }
    }
    return;
  }

  // Stride kBlockK + 8 guarantees 16B alignment and zero bank conflicts across 8 rows.
  constexpr int kSmemStride = kBlockK + 8;
  constexpr int kWarpsM = (kBlockM == 16) ? 1 : 2;
  constexpr int kWarpsN = (kBlockM == 16) ? 8 : 4;
  constexpr int kTilesM = (kBlockM == 64) ? 2 : 1;
  constexpr int kTilesN = kBlockN / (kWarpsN * 8);

  extern __shared__ uint8_t smem_raw[];
  scalar_t* smem_A = reinterpret_cast<scalar_t*>(smem_raw);
  scalar_t* smem_B = smem_A + kBlockM * kSmemStride;
  void* smem_grid = reinterpret_cast<void*>(smem_B + kBlockN * kSmemStride);

  // Load lookup grid into shared memory once per CTA when enabled.
  if constexpr (kUseSmemGrid && kQuantType == 22) {
    uint64_t* dst_grid = reinterpret_cast<uint64_t*>(smem_grid);
    for (int i = tid; i < 1024; i += 256) {
      dst_grid[i] = iq2s_grid[i];
    }
  } else if constexpr (kUseSmemGrid && kQuantType == 21) {
    uint32_t* dst_grid = reinterpret_cast<uint32_t*>(smem_grid);
    for (int i = tid; i < 512; i += 256) {
      dst_grid[i] = iq3xs_grid[i];
    }
  }

  // Precompute input row indices for loading A.
  // Each chunk of 8 bf16s along K: total chunks = kBlockM * (kBlockK / 8).
  constexpr int kKChunks = kBlockK / 8;
  constexpr int kTotalAChunks = kBlockM * kKChunks;
  constexpr int kAIters = (kTotalAChunks + 255) / 256;
  int a_src_row[kAIters];
  bool a_valid[kAIters];
#pragma unroll
  for (int it = 0; it < kAIters; ++it) {
    const int idx = it * 256 + tid;
    a_valid[it] = false;
    a_src_row[it] = 0;
    if (idx < kTotalAChunks) {
      const int m_row = idx / kKChunks;
      const int tok_slot = sorted_token_ids[m_block * kBlockM + m_row];
      if (tok_slot >= 0 && tok_slot < total_routes) {
        a_valid[it] = true;
        a_src_row[it] = (top_k == 1) ? tok_slot : (tok_slot / top_k);
      }
    }
  }

  // Dequant mapping for B: total 8-weight chunks = kBlockN * (kBlockK / 8).
  // For kBlockN=64, kBlockK=32: 256 chunks (1 iter).
  // For kBlockN=128, kBlockK=64: 1024 chunks (4 iters).
  // Keep 4 chunks per sub-block of 32 consecutive along thread-chunks so each row's
  // 4 or 8 chunks are adjacent or handled cleanly:
  // Map idx -> n_local = idx / kKChunks, k_chunk = idx % kKChunks (k_chunk in 0..kKChunks-1).
  constexpr int kTotalBChunks = kBlockN * kKChunks;
  constexpr int kBIters = kTotalBChunks / 256;
  const int blocks_per_row = K / QK_K;
  const block_t* w_expert_base =
      reinterpret_cast<const block_t*>(weights) +
      static_cast<int64_t>(expert_id) * N * blocks_per_row;

  int b_n_local[kBIters];
  int b_k_chunk[kBIters];
  const block_t* b_bq_row[kBIters];
#pragma unroll
  for (int it = 0; it < kBIters; ++it) {
    const int idx = it * 256 + tid;
    const int n_loc = idx / kKChunks;
    const int k_chk = idx % kKChunks;
    const int n_glob = n_base + n_loc;
    b_n_local[it] = n_loc;
    b_k_chunk[it] = k_chk;
    b_bq_row[it] = (n_glob < N) ? (w_expert_base + static_cast<int64_t>(n_glob) * blocks_per_row) : nullptr;
  }

  float acc[kTilesM][kTilesN][4];
#pragma unroll
  for (int tm = 0; tm < kTilesM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < kTilesN; ++tn) {
      acc[tm][tn][0] = 0.0f;
      acc[tm][tn][1] = 0.0f;
      acc[tm][tn][2] = 0.0f;
      acc[tm][tn][3] = 0.0f;
    }
  }

  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid_in_group = lane & 3;
  const int warp_m = warp_id / kWarpsN;
  const int warp_n = warp_id % kWarpsN;
  const int warp_m_base = warp_m * (kTilesM * 16);
  const int warp_n_base = warp_n * (kTilesN * 8);

  if constexpr (kUseSmemGrid && (kQuantType == 21 || kQuantType == 22)) {
    __syncthreads();
  }

  for (int k0 = 0; k0 < K; k0 += kBlockK) {
    // Load A tile [kBlockM x kBlockK]
#pragma unroll
    for (int it = 0; it < kAIters; ++it) {
      const int idx = it * 256 + tid;
      if (idx < kTotalAChunks) {
        const int m_row = idx / kKChunks;
        const int k_chk = idx % kKChunks;
        const uint4 vec = a_valid[it]
            ? *reinterpret_cast<const uint4*>(&input[static_cast<int64_t>(a_src_row[it]) * K + k0 + k_chk * 8])
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&smem_A[m_row * kSmemStride + k_chk * 8]) = vec;
      }
    }

    // Dequantize B tile [kBlockN x kBlockK]
    const int blk_idx = k0 >> 8;
    const int ib32_base = (k0 >> 5) & 7;
#pragma unroll
    for (int it = 0; it < kBIters; ++it) {
      const block_t* row_ptr = b_bq_row[it];
      if (row_ptr != nullptr) {
        const int k_chk = b_k_chunk[it];
        const int ib32 = ib32_base + (k_chk >> 2);
        const int l = k_chk & 3;
        const uint4 dq = dequant_8_weights<kQuantType, scalar_t, kUseSmemGrid>(row_ptr + blk_idx, ib32, l, smem_grid);
        *reinterpret_cast<uint4*>(&smem_B[b_n_local[it] * kSmemStride + k_chk * 8]) = dq;
      }
    }

    __syncthreads();

    // Execute m16n8k16 steps along kBlockK
#pragma unroll
    for (int k_sub = 0; k_sub < kBlockK; k_sub += 16) {
      const int k_off0 = k_sub + 2 * tid_in_group;
      const int k_off1 = k_sub + 2 * tid_in_group + 8;

      uint32_t a_frag[kTilesM][4];
#pragma unroll
      for (int tm = 0; tm < kTilesM; ++tm) {
        const int m0 = warp_m_base + tm * 16 + groupID;
        const int m1 = m0 + 8;
        a_frag[tm][0] = *reinterpret_cast<const uint32_t*>(&smem_A[m0 * kSmemStride + k_off0]);
        a_frag[tm][1] = *reinterpret_cast<const uint32_t*>(&smem_A[m1 * kSmemStride + k_off0]);
        a_frag[tm][2] = *reinterpret_cast<const uint32_t*>(&smem_A[m0 * kSmemStride + k_off1]);
        a_frag[tm][3] = *reinterpret_cast<const uint32_t*>(&smem_A[m1 * kSmemStride + k_off1]);
      }

      uint32_t b_frag[kTilesN][2];
#pragma unroll
      for (int tn = 0; tn < kTilesN; ++tn) {
        const int n0 = warp_n_base + tn * 8 + groupID;
        b_frag[tn][0] = *reinterpret_cast<const uint32_t*>(&smem_B[n0 * kSmemStride + k_off0]);
        b_frag[tn][1] = *reinterpret_cast<const uint32_t*>(&smem_B[n0 * kSmemStride + k_off1]);
      }

#pragma unroll
      for (int tm = 0; tm < kTilesM; ++tm) {
#pragma unroll
        for (int tn = 0; tn < kTilesN; ++tn) {
          mma_m16n8k16<scalar_t>(
              acc[tm][tn][0], acc[tm][tn][1], acc[tm][tn][2], acc[tm][tn][3],
              a_frag[tm][0], a_frag[tm][1], a_frag[tm][2], a_frag[tm][3],
              b_frag[tn][0], b_frag[tn][1]);
        }
      }
    }

    __syncthreads();
  }

  // Epilogue: store [kBlockM x kBlockN] to output[tok_slot, n_col]
#pragma unroll
  for (int tm = 0; tm < kTilesM; ++tm) {
    const int m0 = warp_m_base + tm * 16 + groupID;
    const int m1 = m0 + 8;
    const int tok0 = sorted_token_ids[m_block * kBlockM + m0];
    const int tok1 = sorted_token_ids[m_block * kBlockM + m1];
#pragma unroll
    for (int tn = 0; tn < kTilesN; ++tn) {
      const int n_col = n_base + warp_n_base + tn * 8 + 2 * tid_in_group;
      if (n_col < N) {
        if (tok0 >= 0 && tok0 < total_routes) {
          *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(tok0) * N + n_col]) =
              pack_pair<scalar_t>(acc[tm][tn][0], acc[tm][tn][1]);
        }
        if (tok1 >= 0 && tok1 < total_routes) {
          *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(tok1) * N + n_col]) =
              pack_pair<scalar_t>(acc[tm][tn][2], acc[tm][tn][3]);
        }
      }
    }
  }
}

}  // namespace gguf_dequant_gemm

template <typename scalar_t, int kQuantType, int kBlockM, int kBlockN, int kBlockK, bool kUseSmemGrid = true>
void gguf_moe_dequant_gemm(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    tvm::ffi::TensorView output,
    int64_t top_k,
    int64_t row,
    int64_t tokens) {
  using namespace host;
  using Format = gguf_dequant_gemm::DequantFormat<kQuantType>;
  static_assert(kBlockM == 16 || kBlockM == 32 || kBlockM == 64);
  static_assert(kBlockN == 64 || kBlockN == 128);
  static_assert(kBlockK == 32 || kBlockK == 64);

  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  CHECK_HOST(tokens >= 0 && tokens <= kMaxIndex && top_k > 0 && top_k <= kMaxIndex);
  CHECK_HOST(row > 0 && row % 2 == 0 && row <= kMaxIndex);

  auto device = SymbolicDevice{};
  auto columns = SymbolicSize{"columns"};
  auto experts = SymbolicSize{"experts"};
  auto max_padded = SymbolicSize{"max_padded"};
  auto max_blocks = SymbolicSize{"max_blocks"};

  TensorMatcher({tokens, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k <= kMaxIndex && k % Format::kBlockSize == 0);

  const int64_t packed_columns = k / Format::kBlockSize * Format::kBlockBytes;
  TensorMatcher({experts, row, packed_columns})
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(std::max(2, Format::kAlignment))
      .verify(weight);

  TensorMatcher({max_padded}).with_dtype<int32_t>().with_device(device).verify(sorted_token_ids);
  TensorMatcher({max_blocks}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_tokens_post_padded);
  TensorMatcher({tokens * top_k, row}).with_dtype<scalar_t>().with_device(device).verify(output);

  if (tokens == 0) return;

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  const int num_n_tiles = static_cast<int>((row + kBlockN - 1) / kBlockN);
  const int num_m_blocks = static_cast<int>(max_blocks.unwrap());
  const dim3 grid(num_n_tiles, num_m_blocks, 1);
  const dim3 block(256, 1, 1);
  constexpr int smem_bytes =
      (kBlockM + kBlockN) * (kBlockK + 8) * sizeof(scalar_t) + (kUseSmemGrid ? Format::kGridBytes : 0);

  gguf_dequant_gemm::gguf_moe_dequant_gemm_kernel<scalar_t, kQuantType, kBlockM, kBlockN, kBlockK, kUseSmemGrid>
      <<<grid, block, smem_bytes, stream>>>(
          static_cast<const scalar_t*>(input.data_ptr()),
          static_cast<const uint8_t*>(weight.data_ptr()),
          static_cast<scalar_t*>(output.data_ptr()),
          static_cast<const int32_t*>(sorted_token_ids.data_ptr()),
          static_cast<const int32_t*>(expert_ids.data_ptr()),
          static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
          static_cast<int>(tokens * top_k),
          static_cast<int>(experts.unwrap()),
          static_cast<int>(top_k),
          static_cast<int>(row),
          static_cast<int>(k));
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang

#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/quantization/gguf/vecdotq.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cstring>
#include <limits>

namespace sglang {
namespace gguf {

template <int kQuantType>
struct MoeMmqFormat;

// Q3_K (GGML type 11): hmask[32] + qs[64] + scales[12] (16 x 6-bit) + half d.
template <>
struct MoeMmqFormat<11> {
  using block_t = block_q3_K;
  static constexpr int kBlockSize = QK_K;
  static constexpr int kBlockBytes = sizeof(block_q3_K);
  static constexpr int kAlignment = alignof(block_q3_K);

  static __device__ __forceinline__ void decode(
      const void* __restrict__ w_ptr,
      int ib32,
      int (&w)[8],
      float& sc1,
      float& sc2) {
    const block_q3_K* bq3 = reinterpret_cast<const block_q3_K*>(w_ptr);
    // ib32 -> 128-element half (0/1) and 2-bit plane j (0..3)
    const int half = ib32 >> 2;
    const int j = ib32 & 3;
    const int shift_bits = 2 * j;

    // Unscramble the 16 6-bit scales of the 12-byte header (ggml dequantize_row_q3_K)
    uint32_t aux[4];
    memcpy(aux, bq3->scales, 12);
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

    const float d_all = __half2float(bq3->d);
    const int is = half * 8 + 2 * j;
    sc1 = d_all * static_cast<float>(static_cast<int>(scales[is]) - 32);
    sc2 = d_all * static_cast<float>(static_cast<int>(scales[is + 1]) - 32);

    // hmask is a 32-byte bit plane: high bit of element e lives in hmask[e & 31], bit (e >> 5).
    const uint8_t* qp = bq3->qs + 32 * half;
    const uint8_t* hp = bq3->hmask;
    // First 16 weights -> w[0..3], next 16 -> w[4..7] (w[0..3] dot q8 bytes 0..15).
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t q4 = static_cast<uint32_t>(get_int_b2(qp + 16 * t, i));
        const uint32_t h4 = static_cast<uint32_t>(get_int_b2(hp + 16 * t, i));
        // 2-bit quant (0..3) minus 4 when the hmask bit is clear -> range -4..3
        const uint32_t v = (q4 >> shift_bits) & 0x03030303u;
        const uint32_t m = (h4 >> ib32) & 0x01010101u;
        w[4 * t + i] = static_cast<int>(__vsub4(v, 0x04040404u - (m << 2)));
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

template <>
struct MoeMmqFormat<12> {
  using block_t = block_q4_K;
  static constexpr int kBlockSize = QK_K;
  static constexpr int kBlockBytes = sizeof(block_q4_K);
  static constexpr int kAlignment = alignof(block_q4_K);

  static __device__ __forceinline__ void decode(
      const void* __restrict__ w_ptr,
      int ib32,
      int (&w)[8],
      float& sc1,
      float& sc2) {
    const block_q4_K* bq4 = reinterpret_cast<const block_q4_K*>(w_ptr);
    const float2 dmf = __half22float2(bq4->dm);
    uint8_t sc_u8, mn_u8;
    if (ib32 < 4) {
      sc_u8 = bq4->scales[ib32] & 0x3f;
      mn_u8 = bq4->scales[ib32 + 4] & 0x3f;
    } else {
      const int r = ib32 - 4;
      sc_u8 = (bq4->scales[ib32 + 4] & 0x0f) | ((bq4->scales[r] & 0xc0) >> 2);
      mn_u8 = (bq4->scales[ib32 + 4] >> 4) | ((bq4->scales[r + 4] & 0xc0) >> 2);
    }
    sc1 = dmf.x * static_cast<float>(sc_u8);
    sc2 = dmf.y * static_cast<float>(mn_u8);
    const uint8_t* qs = bq4->qs + 32 * (ib32 >> 1);
    const int shift = 4 * (ib32 & 1);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      w[k] = (get_int_b2(qs + 4 * k, 0) >> shift) & 0x0F0F0F0F;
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
    int sumi_m = __dp4a(0x01010101, q8_0.x, 0);
    sumi_m = __dp4a(0x01010101, q8_0.y, sumi_m);
    sumi_m = __dp4a(0x01010101, q8_0.z, sumi_m);
    sumi_m = __dp4a(0x01010101, q8_0.w, sumi_m);
    sumi_m = __dp4a(0x01010101, q8_1.x, sumi_m);
    sumi_m = __dp4a(0x01010101, q8_1.y, sumi_m);
    sumi_m = __dp4a(0x01010101, q8_1.z, sumi_m);
    sumi_m = __dp4a(0x01010101, q8_1.w, sumi_m);
    const float d8 = __low2float(ds8);
    return d8 * (sc1 * static_cast<float>(sumi_d) - sc2 * static_cast<float>(sumi_m));
  }
};

template <>
struct MoeMmqFormat<21> {
  using block_t = block_iq3_s;
  static constexpr int kBlockSize = QK_K;
  static constexpr int kBlockBytes = sizeof(block_iq3_s);
  static constexpr int kAlignment = alignof(block_iq3_s);

  static __device__ __forceinline__ void decode(
      const void* __restrict__ w_ptr,
      int ib32,
      int (&w)[8],
      float& sc1,
      float& sc2) {
    (void)sc2;
    const block_iq3_s* bq3 = reinterpret_cast<const block_iq3_s*>(w_ptr);
    const uint32_t qs_u32_0 = static_cast<uint32_t>(get_int_b2(bq3->qs, 2 * ib32 + 0));
    const uint32_t qs_u32_1 = static_cast<uint32_t>(get_int_b2(bq3->qs, 2 * ib32 + 1));
    const uint32_t sg_u32 = static_cast<uint32_t>(get_int_b2(bq3->signs, ib32));
    const uint32_t qh_val = bq3->qh[ib32];
    const uint8_t sc_nibble = (bq3->scales[ib32 >> 1] >> (4 * (ib32 & 1))) & 0xf;
    sc1 = __half2float(bq3->d) * (0.5f + static_cast<float>(sc_nibble)) * 0.5f;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t qs_pair = (l < 2) ? (qs_u32_0 >> (16 * l)) : (qs_u32_1 >> (16 * (l - 2)));
      const uint32_t q0 = qs_pair & 0xffu;
      const uint32_t q1 = (qs_pair >> 8) & 0xffu;
      const uint32_t g0 = iq3xs_grid[q0 | ((qh_val << (8 - 2 * l)) & 256u)];
      const uint32_t g1 = iq3xs_grid[q1 | ((qh_val << (7 - 2 * l)) & 256u)];
      const uint32_t sg_l = (sg_u32 >> (8 * l)) & 0xffu;
      const uint32_t signs0 = __vcmpeq4(((sg_l & 0xfu) * 0x01010101u) & 0x08040201u, 0x08040201u);
      const uint32_t signs1 = __vcmpeq4(((sg_l >> 4) * 0x01010101u) & 0x08040201u, 0x08040201u);
      w[2 * l + 0] = __vsub4(g0 ^ signs0, signs0);
      w[2 * l + 1] = __vsub4(g1 ^ signs1, signs1);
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
    return (sc1 * d8) * static_cast<float>(sumi);
  }
};

template <>
struct MoeMmqFormat<22> {
  using block_t = block_iq2_s;
  static constexpr int kBlockSize = QK_K;
  static constexpr int kBlockBytes = sizeof(block_iq2_s);
  static constexpr int kAlignment = alignof(block_iq2_s);

  static __device__ __forceinline__ void decode(
      const void* __restrict__ w_ptr,
      int ib32,
      int (&w)[8],
      float& sc1,
      float& sc2) {
    const block_iq2_s* bq2 = reinterpret_cast<const block_iq2_s*>(w_ptr);
    const uint32_t qs_u32 = static_cast<uint32_t>(get_int_b2(bq2->qs, ib32));
    const uint32_t sg_u32 = static_cast<uint32_t>(get_int_b2(bq2->qs + 32, ib32));
    const uint32_t qh_val = bq2->qh[ib32];
    const uint8_t sc_byte = bq2->scales[ib32];
    const float dw = __half2float(bq2->d) * 0.25f;
    sc1 = dw * (0.5f + static_cast<float>(sc_byte & 0xf));
    sc2 = dw * (0.5f + static_cast<float>(sc_byte >> 4));
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t qs_l = (qs_u32 >> (8 * l)) & 0xffu;
      const uint32_t grid_idx = qs_l | ((qh_val << (8 - 2 * l)) & 0x300u);
      const uint32_t* grid = reinterpret_cast<const uint32_t*>(iq2s_grid + grid_idx);
      const uint32_t sg_l = (sg_u32 >> (8 * l)) & 0xffu;
      const uint32_t signs0 = __vcmpeq4(((sg_l & 0xfu) * 0x01010101u) & 0x08040201u, 0x08040201u);
      const uint32_t signs1 = __vcmpeq4(((sg_l >> 4) * 0x01010101u) & 0x08040201u, 0x08040201u);
      w[2 * l + 0] = __vsub4(grid[0] ^ signs0, signs0);
      w[2 * l + 1] = __vsub4(grid[1] ^ signs1, signs1);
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

template <typename scalar_t>
__global__ void quantize_q8_1_256_kernel(
    const scalar_t* __restrict__ x,
    void* __restrict__ vy,
    const int kx) {
  const int row = blockIdx.x;
  const int kb = blockIdx.y;
  const int ix = kb * QK_K + threadIdx.x;
  const float xi = static_cast<float>(x[static_cast<int64_t>(row) * kx + ix]);
  float amax = fabsf(xi);
  float sum = xi;
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, SGLANG_SHFL_XOR_SYNC_WIDTH(uint32_t(-1), amax, mask, 32));
    sum += SGLANG_SHFL_XOR_SYNC_WIDTH(uint32_t(-1), sum, mask, 32);
  }
  const float d = amax / 127.0f;
  const int8_t q = amax == 0.0f ? 0 : static_cast<int8_t>(roundf(xi / d));
  const int ib = row * (kx / QK8_1) + kb * 8 + (threadIdx.x >> 5);
  const int iqs = threadIdx.x & 31;
  block_q8_1* y = reinterpret_cast<block_q8_1*>(vy);
  y[ib].qs[iqs] = q;
  if (iqs == 0) {
    y[ib].ds.x = __float2half(d);
    y[ib].ds.y = __float2half(sum);
  }
}

template <typename scalar_t>
static void quantize_row_q8_1_256_cuda(
    const scalar_t* x,
    void* vy,
    const int kx,
    const int ky,
    cudaStream_t stream) {
  if (ky == 0) return;
  const dim3 grid(ky, kx / QK_K, 1);
  const dim3 block(QK_K, 1, 1);
  quantize_q8_1_256_kernel<scalar_t><<<grid, block, 0, stream>>>(x, vy, kx);
}

template <int kBlockM>
struct alignas(16) MMQSmem {
  int4 qs[kBlockM][2][8];
  half2 ds[kBlockM][8];
  int32_t tok_idx[kBlockM];
  int32_t out_row[kBlockM];
};

// Unified K-lane x N-lane warp-tiled MMQ kernel.
// kKLanes in {1, 2, 4, 8}; kNLanes = 32 / kKLanes; kSub = 8 / kKLanes.
// kBlockN = kNLanes * kNumWarps * kRowsPerLane.
template <typename scalar_t, int kQuantType, int kBlockM, int kNumWarps, int kRowsPerLane, int kKLanes>
__global__ void gguf_moe_mmq_kx_kernel(
    const void* __restrict__ weight,
    const void* __restrict__ quantized_input,
    scalar_t* __restrict__ output,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const int num_experts,
    const int top_k,
    const int total_routes,
    const int nrows,
    const int blocks_per_row) {
  static_assert(kKLanes == 1 || kKLanes == 2 || kKLanes == 4 || kKLanes == 8);
  constexpr int kNLanes = 32 / kKLanes;
  constexpr int kSub = 8 / kKLanes;
  constexpr int kBlockN = kNLanes * kNumWarps * kRowsPerLane;
  using Format = MoeMmqFormat<kQuantType>;
  using block_t = typename Format::block_t;

  const int m_block_idx = blockIdx.y;
  const int n_block_idx = blockIdx.x;
  const int num_post_pad = num_tokens_post_padded[0];
  if (m_block_idx * kBlockM >= num_post_pad) {
    return;
  }

  const int expert_id = expert_ids[m_block_idx];
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int n_lane = lane_id & (kNLanes - 1);
  const int k_lane = lane_id / kNLanes;

  __shared__ MMQSmem<kBlockM> smem;
  __shared__ int s_n_valid0;
  __shared__ int s_n_valid1;

  bool is_valid = false;
  if (tid < kBlockM) {
    const int r = sorted_token_ids[m_block_idx * kBlockM + tid];
    smem.out_row[tid] = r;
    is_valid = (r >= 0 && r < total_routes);
    smem.tok_idx[tid] = is_valid ? (r / top_k) : -1;
  }

  if constexpr (kBlockM <= 32) {
    if (warp_id == 0) {
      const uint32_t mask = __ballot_sync(0xffffffffu, is_valid);
      if (lane_id == 0) {
        s_n_valid0 = mask ? (32 - __clz(mask)) : 0;
      }
    }
  } else {
    if (warp_id == 0) {
      const uint32_t mask = __ballot_sync(0xffffffffu, is_valid);
      if (lane_id == 0) {
        s_n_valid0 = mask ? (32 - __clz(mask)) : 0;
      }
    } else if (warp_id == 1) {
      const uint32_t mask = __ballot_sync(0xffffffffu, is_valid);
      if (lane_id == 0) {
        s_n_valid1 = mask ? (64 - __clz(mask)) : 0;
      }
    }
  }
  __syncthreads();

  const int n_valid = (kBlockM <= 32) ? s_n_valid0 : max(s_n_valid0, s_n_valid1);
  if (n_valid == 0) {
    return;
  }

  const int n_base = n_block_idx * kBlockN + warp_id * (kNLanes * kRowsPerLane) + n_lane;

  if (expert_id < 0 || expert_id >= num_experts) {
    for (int m = k_lane; m < n_valid; m += kKLanes) {
      const int out_row = smem.out_row[m];
      if (out_row >= 0 && out_row < total_routes) {
#pragma unroll
        for (int rn = 0; rn < kRowsPerLane; ++rn) {
          const int n = n_base + rn * kNLanes;
          if (n < nrows) {
            output[static_cast<int64_t>(out_row) * nrows + n] = scalar_t(0.0f);
          }
        }
      }
    }
    return;
  }

  float acc[kRowsPerLane][kBlockM];
#pragma unroll
  for (int rn = 0; rn < kRowsPerLane; ++rn) {
#pragma unroll
    for (int m = 0; m < kBlockM; ++m) {
      acc[rn][m] = 0.0f;
    }
  }

  const block_t* w_expert =
      reinterpret_cast<const block_t*>(weight) + static_cast<int64_t>(expert_id) * nrows * blocks_per_row;
  const block_q8_1* q8_base = reinterpret_cast<const block_q8_1*>(quantized_input);
  const int q8_blocks_per_row = blocks_per_row * 8;

  const int total_q8_blocks = n_valid * 8;
  const int q8_block_group = tid >> 3;
  const int q_lane = tid & 7;
  constexpr int kQ8GroupsPerStep = kNumWarps * 4;

  for (int kb = 0; kb < blocks_per_row; ++kb) {
    for (int g = q8_block_group; g < total_q8_blocks; g += kQ8GroupsPerStep) {
      const int m = g >> 3;
      const int ib32 = g & 7;
      const int tok = smem.tok_idx[m];
      if (tok >= 0) {
        const block_q8_1* bq8 = q8_base + static_cast<int64_t>(tok) * q8_blocks_per_row + kb * 8 + ib32;
        const int val = reinterpret_cast<const int*>(bq8->qs)[q_lane];
        reinterpret_cast<int*>(&smem.qs[m][q_lane >> 2][ib32])[q_lane & 3] = val;
        if (q_lane == 0) {
          smem.ds[m][ib32] = bq8->ds;
        }
      } else {
        reinterpret_cast<int*>(&smem.qs[m][q_lane >> 2][ib32])[q_lane & 3] = 0;
        if (q_lane == 0) {
          smem.ds[m][ib32] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int sub = 0; sub < kSub; ++sub) {
      const int ib32 = k_lane * kSub + sub;
      int w[kRowsPerLane][8];
      float sc1[kRowsPerLane];
      float sc2[kRowsPerLane];
#pragma unroll
      for (int rn = 0; rn < kRowsPerLane; ++rn) {
        const int n = n_base + rn * kNLanes;
        if (n < nrows) {
          const block_t* bw = w_expert + static_cast<int64_t>(n) * blocks_per_row + kb;
          Format::decode(bw, ib32, w[rn], sc1[rn], sc2[rn]);
        } else {
          sc1[rn] = 0.0f;
          sc2[rn] = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            w[rn][k] = 0;
          }
        }
      }

      if (n_valid == kBlockM) {
#pragma unroll
        for (int m = 0; m < kBlockM; ++m) {
          const int4 q8_0 = smem.qs[m][0][ib32];
          const int4 q8_1 = smem.qs[m][1][ib32];
          const half2 ds8 = smem.ds[m][ib32];
#pragma unroll
          for (int rn = 0; rn < kRowsPerLane; ++rn) {
            acc[rn][m] += Format::dot(w[rn], sc1[rn], sc2[rn], q8_0, q8_1, ds8);
          }
        }
      } else {
#pragma unroll
        for (int m = 0; m < kBlockM; ++m) {
          if (m >= n_valid) break;
          const int4 q8_0 = smem.qs[m][0][ib32];
          const int4 q8_1 = smem.qs[m][1][ib32];
          const half2 ds8 = smem.ds[m][ib32];
#pragma unroll
          for (int rn = 0; rn < kRowsPerLane; ++rn) {
            acc[rn][m] += Format::dot(w[rn], sc1[rn], sc2[rn], q8_0, q8_1, ds8);
          }
        }
      }
    }

    if (kb + 1 < blocks_per_row) {
      __syncthreads();
    }
  }

#pragma unroll
  for (int m = 0; m < kBlockM; ++m) {
    if (m >= n_valid) break;
    const int out_row = smem.out_row[m];
    if (out_row >= 0 && out_row < total_routes) {
#pragma unroll
      for (int rn = 0; rn < kRowsPerLane; ++rn) {
        float val = acc[rn][m];
        if constexpr (kKLanes >= 2) val += SGLANG_SHFL_XOR_SYNC(0xffffffffu, val, 16);
        if constexpr (kKLanes >= 4) val += SGLANG_SHFL_XOR_SYNC(0xffffffffu, val, 8);
        if constexpr (kKLanes >= 8) val += SGLANG_SHFL_XOR_SYNC(0xffffffffu, val, 4);
        if (k_lane == 0) {
          const int n = n_base + rn * kNLanes;
          if (n < nrows) {
            output[static_cast<int64_t>(out_row) * nrows + n] = static_cast<scalar_t>(val);
          }
        }
      }
    }
  }
}

template <typename scalar_t, int kQuantType, int kBlockM, int kNumWarps, int kRowsPerLane, int kKLanes>
static void launch_gguf_moe_mmq_kx(
    const void* weight,
    const void* quantized_input,
    scalar_t* output,
    const int32_t* sorted_token_ids,
    const int32_t* expert_ids,
    const int32_t* num_tokens_post_padded,
    int num_experts,
    int top_k,
    int total_routes,
    int nrows,
    int blocks_per_row,
    int max_num_m_blocks,
    cudaStream_t stream) {
  constexpr int kBlockN = (32 / kKLanes) * kNumWarps * kRowsPerLane;
  const int grid_x = (nrows + kBlockN - 1) / kBlockN;
  const dim3 grid(grid_x, max_num_m_blocks, 1);
  const dim3 block(kNumWarps * 32, 1, 1);
  gguf_moe_mmq_kx_kernel<scalar_t, kQuantType, kBlockM, kNumWarps, kRowsPerLane, kKLanes>
      <<<grid, block, 0, stream>>>(
          weight,
          quantized_input,
          output,
          sorted_token_ids,
          expert_ids,
          num_tokens_post_padded,
          num_experts,
          top_k,
          total_routes,
          nrows,
          blocks_per_row);
}

template <typename scalar_t, int kQuantType, int kBlockM>
static void dispatch_mmq_config(
    int config_id,
    const void* weight,
    const void* quantized_input,
    scalar_t* output,
    const int32_t* sorted_token_ids,
    const int32_t* expert_ids,
    const int32_t* num_tokens_post_padded,
    int num_experts,
    int top_k,
    int total_routes,
    int nrows,
    int blocks_per_row,
    int max_num_m_blocks,
    cudaStream_t stream) {
  switch (config_id) {
    case 0:
      launch_gguf_moe_mmq_kx<scalar_t, kQuantType, kBlockM, 4, 2, 8>(
          weight, quantized_input, output, sorted_token_ids, expert_ids, num_tokens_post_padded,
          num_experts, top_k, total_routes, nrows, blocks_per_row, max_num_m_blocks, stream);
      break;
    case 1:
      launch_gguf_moe_mmq_kx<scalar_t, kQuantType, kBlockM, 8, 1, 8>(
          weight, quantized_input, output, sorted_token_ids, expert_ids, num_tokens_post_padded,
          num_experts, top_k, total_routes, nrows, blocks_per_row, max_num_m_blocks, stream);
      break;
    case 3:
      launch_gguf_moe_mmq_kx<scalar_t, kQuantType, kBlockM, 4, 1, 4>(
          weight, quantized_input, output, sorted_token_ids, expert_ids, num_tokens_post_padded,
          num_experts, top_k, total_routes, nrows, blocks_per_row, max_num_m_blocks, stream);
      break;
    case 4:
      launch_gguf_moe_mmq_kx<scalar_t, kQuantType, kBlockM, 8, 1, 4>(
          weight, quantized_input, output, sorted_token_ids, expert_ids, num_tokens_post_padded,
          num_experts, top_k, total_routes, nrows, blocks_per_row, max_num_m_blocks, stream);
      break;
    case 5:
      launch_gguf_moe_mmq_kx<scalar_t, kQuantType, kBlockM, 4, 2, 4>(
          weight, quantized_input, output, sorted_token_ids, expert_ids, num_tokens_post_padded,
          num_experts, top_k, total_routes, nrows, blocks_per_row, max_num_m_blocks, stream);
      break;
    case 6:
      launch_gguf_moe_mmq_kx<scalar_t, kQuantType, kBlockM, 4, 1, 2>(
          weight, quantized_input, output, sorted_token_ids, expert_ids, num_tokens_post_padded,
          num_experts, top_k, total_routes, nrows, blocks_per_row, max_num_m_blocks, stream);
      break;
    case 7:
      launch_gguf_moe_mmq_kx<scalar_t, kQuantType, kBlockM, 4, 1, 1>(
          weight, quantized_input, output, sorted_token_ids, expert_ids, num_tokens_post_padded,
          num_experts, top_k, total_routes, nrows, blocks_per_row, max_num_m_blocks, stream);
      break;
    case 8:
      launch_gguf_moe_mmq_kx<scalar_t, kQuantType, kBlockM, 8, 1, 2>(
          weight, quantized_input, output, sorted_token_ids, expert_ids, num_tokens_post_padded,
          num_experts, top_k, total_routes, nrows, blocks_per_row, max_num_m_blocks, stream);
      break;
    default:
      launch_gguf_moe_mmq_kx<scalar_t, kQuantType, kBlockM, 4, 1, 8>(
          weight, quantized_input, output, sorted_token_ids, expert_ids, num_tokens_post_padded,
          num_experts, top_k, total_routes, nrows, blocks_per_row, max_num_m_blocks, stream);
      break;
  }
}

}  // namespace gguf

template <typename scalar_t, int kQuantType>
void gguf_moe_mmq(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView quantized_input,
    int64_t top_k,
    int64_t row,
    int64_t tokens,
    int64_t block_m,
    int64_t config_id) {
  using namespace host;
  using Format = gguf::MoeMmqFormat<kQuantType>;
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  CHECK_HOST(tokens >= 0 && tokens <= kMaxIndex && top_k > 0 && top_k <= kMaxIndex);
  CHECK_HOST(row > 0 && row <= kMaxIndex);
  CHECK_HOST(block_m == 16 || block_m == 32 || block_m == 64);

  auto device = SymbolicDevice{};
  auto columns = SymbolicSize{"columns"};
  auto experts = SymbolicSize{"experts"};
  TensorMatcher({tokens, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k <= kMaxIndex && k % Format::kBlockSize == 0);
  const int64_t blocks_per_row = k / Format::kBlockSize;
  const int64_t packed_columns = blocks_per_row * Format::kBlockBytes;
  TensorMatcher({experts, row, packed_columns})
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(std::max(2, Format::kAlignment))
      .verify(weight);
  const int64_t num_experts = experts.unwrap();
  CHECK_HOST(num_experts > 0 && num_experts <= kMaxIndex / row / blocks_per_row);

  const int64_t total_routes = tokens * top_k;
  CHECK_HOST(total_routes <= kMaxIndex / row);
  TensorMatcher({total_routes, row}).with_dtype<scalar_t>().with_device(device).verify(output);
  TensorMatcher({tokens, k / 32 * 9}).with_dtype<int32_t>().with_device(device).verify(quantized_input);

  auto max_blocks = SymbolicSize{"max_blocks"};
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted_token_ids);
  TensorMatcher({max_blocks}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(num_tokens_post_padded);
  CHECK_HOST(num_tokens_post_padded.numel() >= 1);
  CHECK_HOST(sorted_token_ids.numel() >= total_routes);

  if (tokens == 0) return;

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  gguf::quantize_row_q8_1_256_cuda<scalar_t>(
      static_cast<const scalar_t*>(input.data_ptr()),
      quantized_input.data_ptr(),
      static_cast<int>(k),
      static_cast<int>(tokens),
      stream);

  const int max_m_blocks = static_cast<int>(max_blocks.unwrap());
  const void* w_ptr = weight.data_ptr();
  const void* q_ptr = quantized_input.data_ptr();
  auto* y_ptr = static_cast<scalar_t*>(output.data_ptr());
  const auto* s_ids = static_cast<const int32_t*>(sorted_token_ids.data_ptr());
  const auto* e_ids = static_cast<const int32_t*>(expert_ids.data_ptr());
  const auto* npad = static_cast<const int32_t*>(num_tokens_post_padded.data_ptr());

  const int cfg = static_cast<int>(config_id);
  if (block_m == 16) {
    gguf::dispatch_mmq_config<scalar_t, kQuantType, 16>(
        cfg, w_ptr, q_ptr, y_ptr, s_ids, e_ids, npad,
        static_cast<int>(num_experts), static_cast<int>(top_k),
        static_cast<int>(total_routes), static_cast<int>(row),
        static_cast<int>(blocks_per_row), max_m_blocks, stream);
  } else if (block_m == 32) {
    gguf::dispatch_mmq_config<scalar_t, kQuantType, 32>(
        cfg, w_ptr, q_ptr, y_ptr, s_ids, e_ids, npad,
        static_cast<int>(num_experts), static_cast<int>(top_k),
        static_cast<int>(total_routes), static_cast<int>(row),
        static_cast<int>(blocks_per_row), max_m_blocks, stream);
  } else {
    gguf::dispatch_mmq_config<scalar_t, kQuantType, 64>(
        cfg, w_ptr, q_ptr, y_ptr, s_ids, e_ids, npad,
        static_cast<int>(num_experts), static_cast<int>(top_k),
        static_cast<int>(total_routes), static_cast<int>(row),
        static_cast<int>(blocks_per_row), max_m_blocks, stream);
  }
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang

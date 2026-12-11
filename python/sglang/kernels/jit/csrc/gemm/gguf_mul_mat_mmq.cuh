#pragma once

// Dense (non-grouped) split-K MMQ for GGUF k-quant weights, M <= 32 rows.
// Reuses the Q3_K/Q4_K decoders, the dense-only Q6_K/Q8_0 decoders
// (gguf_dense_formats.cuh) and the 256-aligned q8_1 activation quantizer from
// the MoE MMQ kernel; the MoE kernel itself is untouched.
//
// Layout:
//   weight: [N, blocks_per_row, block_bytes] packed uint8 (GGUF row-major);
//           the row stride is taken from the tensor, so a column slice of a
//           padded/merged QKV tensor (".contiguous()"-free) is usable directly
//   input:  [M, K] fp16/bf16/fp32
//   output: [M, out_row_stride] scalar_t, written at columns [out_n_offset, +N)
//   partial: fp32 [split_k, m_padded, N] scratch, reduced by a second kernel
//            (only needed for split_k > 1; split_k == 1 writes `output` direct)
//
// Grid: (ceil(N / kBlockN), split_k, ceil(M / kBlockM)).
// A CTA covers a contiguous slice of the K blocks so K-parallelism scales the
// CTA count of narrow-N projections (attn_k/v) instead of leaving the SMs idle.

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/quantization/gguf/vecdotq.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "../moe/gguf_moe_mmq.cuh"
#include "gguf_dense_formats.cuh"

namespace sglang {
namespace gguf_dense_mmq {

// Per-type dot dispatch for the dense kernel. Types without an override use
// the shared MoE format decoder/dot unchanged. Overrides exist only to match
// the native `ggml_mul_mat_a8` min-term arithmetic for the prefill route: the
// MMQ decoder (`vec_dot_q*_K_q8_1_impl_mmq`) uses ds8.y (the fp16-rounded sum
// of the *float* activations), while the MoE-side decoder uses d8*sum(q8).
// Reproducing a8 here keeps the served prefill numerics (and quality sha1)
// equal to the old path; the difference is O(1e-6), not O(1e-3), on outputs.
template <int kQuantType, bool kA8MinTerm>
struct DenseDot {
  static __device__ __forceinline__ float call(
      const int (&w)[8],
      float sc1,
      float sc2,
      const int4& q8_0,
      const int4& q8_1,
      const half2& ds8) {
    return gguf::MoeMmqFormat<kQuantType>::dot(w, sc1, sc2, q8_0, q8_1, ds8);
  }
};

// Q4_K (12): shared experts + the 6 Q4_K attention layers in APEX.
// kA8MinTerm=false keeps the MoE-side d8*sum(q8) arithmetic used by the frozen
// stage-5 decode graphs; kA8MinTerm=true reproduces the native a8 prefill
// formula (ds8.y = fp16 sum of the float activations) so the prefill route does
// not perturb served scrubs. These are two different rounding paths, hence
// the template switch instead of one global change.
template <bool kA8MinTerm>
struct DenseDot<12, kA8MinTerm> {
  static __device__ __forceinline__ float call(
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
    const float d8 = __low2float(ds8);
    if constexpr (kA8MinTerm) {
      const float s8 = __high2float(ds8);
      return d8 * (sc1 * static_cast<float>(sumi_d)) - sc2 * s8;
    }
    int sumi_m = __dp4a(0x01010101, q8_0.x, 0);
    sumi_m = __dp4a(0x01010101, q8_0.y, sumi_m);
    sumi_m = __dp4a(0x01010101, q8_0.z, sumi_m);
    sumi_m = __dp4a(0x01010101, q8_0.w, sumi_m);
    sumi_m = __dp4a(0x01010101, q8_1.x, sumi_m);
    sumi_m = __dp4a(0x01010101, q8_1.y, sumi_m);
    sumi_m = __dp4a(0x01010101, q8_1.z, sumi_m);
    sumi_m = __dp4a(0x01010101, q8_1.w, sumi_m);
    return d8 * (sc1 * static_cast<float>(sumi_d) - sc2 * static_cast<float>(sumi_m));
  }
};

template <typename scalar_t, int kQuantType, int kBlockM, int kNumWarps, int kRowsPerLane, int kKLanes, bool kA8MinTerm>
__global__ void gguf_mul_mat_mmq_kernel(
    const void* __restrict__ weight,
    const void* __restrict__ quantized_input,
    float* __restrict__ partial,
    scalar_t* __restrict__ output,
    const int m_rows,
    const int nrows,
    const int blocks_per_row,
    const int split_k,
    const int out_n_offset,
    const int out_row_stride,
    const int64_t weight_row_stride) {
  static_assert(kKLanes == 1 || kKLanes == 2 || kKLanes == 4 || kKLanes == 8);
  constexpr int kNLanes = 32 / kKLanes;
  constexpr int kSub = 8 / kKLanes;
  constexpr int kBlockN = kNLanes * kNumWarps * kRowsPerLane;
  using Format = gguf::MoeMmqFormat<kQuantType>;
  using block_t = typename Format::block_t;

  const int n_block_idx = blockIdx.x;
  const int split_idx = blockIdx.y;
  const int m_base = blockIdx.z * kBlockM;
  if (m_base >= m_rows) {
    return;
  }
  const int n_valid = min(kBlockM, m_rows - m_base);

  const int kb_per_split = (blocks_per_row + split_k - 1) / split_k;
  const int kb_begin = split_idx * kb_per_split;
  const int kb_end = min(kb_begin + kb_per_split, blocks_per_row);
  if (kb_begin >= blocks_per_row) {
    return;
  }

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int n_lane = lane_id & (kNLanes - 1);
  const int k_lane = lane_id / kNLanes;

  __shared__ gguf::MMQSmem<kBlockM> smem;

  const int n_base = n_block_idx * kBlockN + warp_id * (kNLanes * kRowsPerLane) + n_lane;

  float acc[kRowsPerLane][kBlockM];
#pragma unroll
  for (int rn = 0; rn < kRowsPerLane; ++rn) {
#pragma unroll
    for (int m = 0; m < kBlockM; ++m) {
      acc[rn][m] = 0.0f;
    }
  }

  const uint8_t* w_row_base = reinterpret_cast<const uint8_t*>(weight);
  const block_q8_1* q8_base = reinterpret_cast<const block_q8_1*>(quantized_input);
  const int q8_blocks_per_row = blocks_per_row * 8;

  // Fixed per thread; hoisted so the inner K loop never redoes the multiply.
  const uint8_t* w_rows[kRowsPerLane];
#pragma unroll
  for (int rn = 0; rn < kRowsPerLane; ++rn) {
    const int n = n_base + rn * kNLanes;
    w_rows[rn] = w_row_base + static_cast<int64_t>(n < nrows ? n : 0) * weight_row_stride;
  }

  const int total_q8_blocks = kBlockM * 8;
  const int q8_block_group = tid >> 3;
  const int q_lane = tid & 7;
  constexpr int kQ8GroupsPerStep = kNumWarps * 4;

  for (int kb = kb_begin; kb < kb_end; ++kb) {
    for (int g = q8_block_group; g < total_q8_blocks; g += kQ8GroupsPerStep) {
      const int m = g >> 3;
      const int ib32 = g & 7;
      if (m < n_valid) {
        const block_q8_1* bq8 =
            q8_base + static_cast<int64_t>(m_base + m) * q8_blocks_per_row + kb * 8 + ib32;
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
          const block_t* bw = reinterpret_cast<const block_t*>(w_rows[rn]) + kb;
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

#pragma unroll
      for (int m = 0; m < kBlockM; ++m) {
        if (m >= n_valid) break;
        const int4 q8_0 = smem.qs[m][0][ib32];
        const int4 q8_1 = smem.qs[m][1][ib32];
        const half2 ds8 = smem.ds[m][ib32];
#pragma unroll
        for (int rn = 0; rn < kRowsPerLane; ++rn) {
          acc[rn][m] += DenseDot<kQuantType, kA8MinTerm>::call(w[rn], sc1[rn], sc2[rn], q8_0, q8_1, ds8);
        }
      }
    }

    if (kb + 1 < kb_end) {
      __syncthreads();
    }
  }

  const int m_padded = gridDim.z * kBlockM;
#pragma unroll
  for (int m = 0; m < kBlockM; ++m) {
    if (m >= n_valid) break;
    const int m_global = m_base + m;
#pragma unroll
    for (int rn = 0; rn < kRowsPerLane; ++rn) {
      float val = acc[rn][m];
      if constexpr (kKLanes >= 2) val += SGLANG_SHFL_XOR_SYNC(0xffffffffu, val, 16);
      if constexpr (kKLanes >= 4) val += SGLANG_SHFL_XOR_SYNC(0xffffffffu, val, 8);
      if constexpr (kKLanes >= 8) val += SGLANG_SHFL_XOR_SYNC(0xffffffffu, val, 4);
      if (k_lane == 0) {
        const int n = n_base + rn * kNLanes;
        if (n < nrows) {
          if (split_k == 1) {
            // No K split: skip the partial scratch and the reduction kernel.
            output[static_cast<int64_t>(m_global) * out_row_stride + out_n_offset + n] =
                static_cast<scalar_t>(val);
          } else {
            partial[(static_cast<int64_t>(split_idx) * m_padded + m_global) * nrows + n] = val;
          }
        }
      }
    }
  }
}

// Sum the split-K partials and cast to the output dtype. One thread handles 4
// consecutive N columns so the fp32 reads are vectorized.
template <typename scalar_t, bool kVec4>
__global__ void gguf_mul_mat_mmq_reduce_kernel(
    const float* __restrict__ partial,
    scalar_t* __restrict__ output,
    const int m_padded,
    const int nrows,
    const int split_k,
    const int out_n_offset,
    const int out_row_stride) {
  const int m = blockIdx.y;
  if (m >= gridDim.y) {
    return;
  }
  scalar_t* out_row = output + static_cast<int64_t>(m) * out_row_stride + out_n_offset;
  if constexpr (kVec4) {
    const int n4 = nrows >> 2;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
      float4 v = reinterpret_cast<const float4*>(partial + static_cast<int64_t>(m) * nrows)[i];
      for (int s = 1; s < split_k; ++s) {
        const float4 p = reinterpret_cast<const float4*>(
            partial + (static_cast<int64_t>(s) * m_padded + m) * nrows)[i];
        v.x += p.x;
        v.y += p.y;
        v.z += p.z;
        v.w += p.w;
      }
      if constexpr (std::is_same_v<scalar_t, bf16_t>) {
        const bf16x2_t lo = __floats2bfloat162_rn(v.x, v.y);
        const bf16x2_t hi = __floats2bfloat162_rn(v.z, v.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&lo);
        packed.y = *reinterpret_cast<const uint32_t*>(&hi);
        reinterpret_cast<uint2*>(out_row)[i] = packed;
      } else if constexpr (std::is_same_v<scalar_t, fp16_t>) {
        const fp16x2_t lo = __floats2half2_rn(v.x, v.y);
        const fp16x2_t hi = __floats2half2_rn(v.z, v.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&lo);
        packed.y = *reinterpret_cast<const uint32_t*>(&hi);
        reinterpret_cast<uint2*>(out_row)[i] = packed;
      } else {
        out_row[4 * i + 0] = static_cast<scalar_t>(v.x);
        out_row[4 * i + 1] = static_cast<scalar_t>(v.y);
        out_row[4 * i + 2] = static_cast<scalar_t>(v.z);
        out_row[4 * i + 3] = static_cast<scalar_t>(v.w);
      }
    }
  } else {
    for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < nrows; n += gridDim.x * blockDim.x) {
      float v = partial[static_cast<int64_t>(m) * nrows + n];
      for (int s = 1; s < split_k; ++s) {
        v += partial[(static_cast<int64_t>(s) * m_padded + m) * nrows + n];
      }
      out_row[n] = static_cast<scalar_t>(v);
    }
  }
}

template <typename scalar_t, int kQuantType, int kBlockM, int kNumWarps, int kRowsPerLane, int kKLanes, bool kA8MinTerm>
static void launch_mul_mat_mmq(
    const void* weight,
    const void* quantized_input,
    float* partial,
    scalar_t* output,
    int m_rows,
    int nrows,
    int blocks_per_row,
    int split_k,
    int m_padded,
    int out_n_offset,
    int out_row_stride,
    int64_t weight_row_stride,
    cudaStream_t stream) {
  // Clamp split_k to the number of non-empty splits so no uninitialized
  // `partial` slice is ever read by the reduction kernel (e.g. K=1536, split_k=4).
  const int kb_per_split = (blocks_per_row + split_k - 1) / split_k;
  const int active_splits = (blocks_per_row + kb_per_split - 1) / kb_per_split;

  constexpr int kBlockN = (32 / kKLanes) * kNumWarps * kRowsPerLane;
  const dim3 grid((nrows + kBlockN - 1) / kBlockN, active_splits, (m_rows + kBlockM - 1) / kBlockM);
  const dim3 block(kNumWarps * 32, 1, 1);
  gguf_mul_mat_mmq_kernel<scalar_t, kQuantType, kBlockM, kNumWarps, kRowsPerLane, kKLanes, kA8MinTerm>
      <<<grid, block, 0, stream>>>(
          weight, quantized_input, partial, output, m_rows, nrows, blocks_per_row, active_splits,
          out_n_offset, out_row_stride, weight_row_stride);

  if (active_splits == 1) {
    return;  // already written to `output` by the matmul kernel
  }

  constexpr int kThreads = 256;
  const bool vec4 = (nrows & 3) == 0 && (out_n_offset & 3) == 0 && (out_row_stride & 3) == 0 &&
                    (reinterpret_cast<uintptr_t>(output) & 7) == 0;
  const int n_work = vec4 ? (nrows >> 2) : nrows;
  const int blocks = (n_work + kThreads - 1) / kThreads;
  const dim3 rgrid(blocks, m_rows, 1);
  if (vec4) {
    gguf_mul_mat_mmq_reduce_kernel<scalar_t, true><<<rgrid, kThreads, 0, stream>>>(
        partial, output, m_padded, nrows, active_splits, out_n_offset, out_row_stride);
  } else {
    gguf_mul_mat_mmq_reduce_kernel<scalar_t, false><<<rgrid, kThreads, 0, stream>>>(
        partial, output, m_padded, nrows, active_splits, out_n_offset, out_row_stride);
  }
}

template <typename scalar_t, int kQuantType, int kBlockM, bool kA8MinTerm>
static void dispatch_mul_mat_mmq_config(
    int config_id,
    const void* weight,
    const void* quantized_input,
    float* partial,
    scalar_t* output,
    int m_rows,
    int nrows,
    int blocks_per_row,
    int split_k,
    int m_padded,
    int out_n_offset,
    int out_row_stride,
    int64_t weight_row_stride,
    cudaStream_t stream) {
  switch (config_id) {
    case 0:
      launch_mul_mat_mmq<scalar_t, kQuantType, kBlockM, 8, 1, 8, kA8MinTerm>(
          weight, quantized_input, partial, output, m_rows, nrows, blocks_per_row, split_k, m_padded,
          out_n_offset, out_row_stride, weight_row_stride, stream);
      break;
    case 1:
      launch_mul_mat_mmq<scalar_t, kQuantType, kBlockM, 8, 2, 8, kA8MinTerm>(
          weight, quantized_input, partial, output, m_rows, nrows, blocks_per_row, split_k, m_padded,
          out_n_offset, out_row_stride, weight_row_stride, stream);
      break;
    case 2:
      launch_mul_mat_mmq<scalar_t, kQuantType, kBlockM, 8, 4, 8, kA8MinTerm>(
          weight, quantized_input, partial, output, m_rows, nrows, blocks_per_row, split_k, m_padded,
          out_n_offset, out_row_stride, weight_row_stride, stream);
      break;
    case 3:
      launch_mul_mat_mmq<scalar_t, kQuantType, kBlockM, 8, 1, 4, kA8MinTerm>(
          weight, quantized_input, partial, output, m_rows, nrows, blocks_per_row, split_k, m_padded,
          out_n_offset, out_row_stride, weight_row_stride, stream);
      break;
    case 4:
      launch_mul_mat_mmq<scalar_t, kQuantType, kBlockM, 8, 2, 4, kA8MinTerm>(
          weight, quantized_input, partial, output, m_rows, nrows, blocks_per_row, split_k, m_padded,
          out_n_offset, out_row_stride, weight_row_stride, stream);
      break;
    default:
      launch_mul_mat_mmq<scalar_t, kQuantType, kBlockM, 8, 1, 8, kA8MinTerm>(
          weight, quantized_input, partial, output, m_rows, nrows, blocks_per_row, split_k, m_padded,
          out_n_offset, out_row_stride, weight_row_stride, stream);
      break;
  }
}

}  // namespace gguf_dense_mmq

template <typename scalar_t, int kQuantType>
void gguf_mul_mat_mmq(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView quantized_input,
    tvm::ffi::TensorView partial,
    int64_t split_k,
    int64_t block_m,
    int64_t config_id,
    int64_t out_n_offset,
    int64_t a8_min_term) {
  using namespace host;
  using Format = gguf::MoeMmqFormat<kQuantType>;
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  CHECK_HOST(split_k >= 1);
  CHECK_HOST(block_m == 16 || block_m == 32);
  CHECK_HOST(out_n_offset >= 0);

  auto device = SymbolicDevice{};
  auto columns = SymbolicSize{"columns"};
  auto rows_out = SymbolicSize{"rows_out"};
  TensorMatcher({-1, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t m_rows = input.size(0);
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k <= kMaxIndex && k % Format::kBlockSize == 0);
  const int64_t blocks_per_row = k / Format::kBlockSize;
  const int64_t packed_columns = blocks_per_row * Format::kBlockBytes;

  TensorMatcher({rows_out, packed_columns})
      .with_strides({-1, 1})
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(std::max(2, Format::kAlignment))
      .verify(weight);
  const int64_t nrows = rows_out.unwrap();
  // Byte stride between weight rows: a column slice of a padded/merged QKV
  // tensor keeps its parent's row stride, so no `.contiguous()` copy is needed.
  const int64_t weight_row_stride = weight.stride(0);
  CHECK_HOST(nrows > 0 && nrows <= kMaxIndex && m_rows <= kMaxIndex);
  CHECK_HOST(weight_row_stride >= packed_columns && weight_row_stride <= kMaxIndex);
  CHECK_HOST(weight_row_stride % std::max(2, Format::kAlignment) == 0);

  // `output` may be a slice of a wider [M, out_row_stride] buffer (used to write
  // the k/v pair straight into the preallocated QKV tensor).
  TensorMatcher({m_rows, -1}).with_dtype<scalar_t>().with_device(device).verify(output);
  const int64_t out_columns = output.size(1);
  const int64_t out_row_stride = output.stride(0);
  CHECK_HOST(out_row_stride == out_columns && output.stride(1) == 1);
  CHECK_HOST(out_n_offset + nrows <= out_columns);
  TensorMatcher({m_rows, k / 32 * 9}).with_dtype<int32_t>().with_device(device).verify(quantized_input);

  const int64_t m_padded = (m_rows + block_m - 1) / block_m * block_m;
  if (split_k > 1) {
    TensorMatcher({split_k, m_padded, nrows}).with_dtype<float>().with_device(device).verify(partial);
  } else {
    // split_k == 1 writes `output` directly; the scratch tensor is unused.
    TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(partial);
  }

  if (m_rows == 0) return;

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  gguf::quantize_row_q8_1_256_cuda<scalar_t>(
      static_cast<const scalar_t*>(input.data_ptr()),
      quantized_input.data_ptr(),
      static_cast<int>(k),
      static_cast<int>(m_rows),
      stream);

  const void* w_ptr = weight.data_ptr();
  const void* q_ptr = quantized_input.data_ptr();
  auto* part_ptr = static_cast<float*>(partial.data_ptr());
  auto* y_ptr = static_cast<scalar_t*>(output.data_ptr());
  const int cfg = static_cast<int>(config_id);
  const int sk = static_cast<int>(split_k);
  const int mp = static_cast<int>(m_padded);
  const int off = static_cast<int>(out_n_offset);
  const int ostride = static_cast<int>(out_row_stride);
  if (a8_min_term) {
    if (block_m == 16) {
      gguf_dense_mmq::dispatch_mul_mat_mmq_config<scalar_t, kQuantType, 16, true>(
          cfg, w_ptr, q_ptr, part_ptr, y_ptr, static_cast<int>(m_rows), static_cast<int>(nrows),
          static_cast<int>(blocks_per_row), sk, mp, off, ostride, weight_row_stride, stream);
    } else {
      gguf_dense_mmq::dispatch_mul_mat_mmq_config<scalar_t, kQuantType, 32, true>(
          cfg, w_ptr, q_ptr, part_ptr, y_ptr, static_cast<int>(m_rows), static_cast<int>(nrows),
          static_cast<int>(blocks_per_row), sk, mp, off, ostride, weight_row_stride, stream);
    }
  } else if (block_m == 16) {
    gguf_dense_mmq::dispatch_mul_mat_mmq_config<scalar_t, kQuantType, 16, false>(
        cfg, w_ptr, q_ptr, part_ptr, y_ptr, static_cast<int>(m_rows), static_cast<int>(nrows),
        static_cast<int>(blocks_per_row), sk, mp, off, ostride, weight_row_stride, stream);
  } else {
    gguf_dense_mmq::dispatch_mul_mat_mmq_config<scalar_t, kQuantType, 32, false>(
        cfg, w_ptr, q_ptr, part_ptr, y_ptr, static_cast<int>(m_rows), static_cast<int>(nrows),
        static_cast<int>(blocks_per_row), sk, mp, off, ostride, weight_row_stride, stream);
  }
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
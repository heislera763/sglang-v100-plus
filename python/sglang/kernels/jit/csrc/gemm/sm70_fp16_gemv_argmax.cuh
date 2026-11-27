#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_fp16.h>
#include <math.h>

namespace sglang {

static_assert(SGL_CUDA_ARCH == 700, "SM70 FP16 GEMV argmax requires SM70");

namespace fp16_gemv_argmax {

constexpr int STAGE1_THREADS = 256;
constexpr int STAGE1_WARPS = STAGE1_THREADS / 32;
constexpr int MAX_BLOCKS = 320;
constexpr uint32_t MAX_SMEM_K = 16384u;

__device__ __forceinline__ bool is_better(float val, uint32_t idx, float best_val, uint32_t best_idx) {
  return (val > best_val) || (val == best_val && idx < best_idx);
}

/// Stage 1: Fused FP16 GEMV (FP32 accumulation) + grid-stride warp/CTA argmax.
/// Caches x[0..K-1] in shared memory so all warps stream weights at peak HBM2 bandwidth.
__global__ void __launch_bounds__(STAGE1_THREADS) gemv_argmax_stage1(
    const half* __restrict__ x,
    const half* __restrict__ w,
    float* __restrict__ block_vals,
    uint32_t* __restrict__ block_idxs,
    uint32_t N,
    uint32_t K) {
  extern __shared__ half s_x[];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;

  // Cooperatively cache x[0..K-1] in shared memory using 128-bit loads.
  const uint32_t k_vec = K >> 3;
  const int4* x4 = reinterpret_cast<const int4*>(x);
  int4* sx4 = reinterpret_cast<int4*>(s_x);
  for (uint32_t i = tid; i < k_vec; i += STAGE1_THREADS) {
    sx4[i] = x4[i];
  }
  __syncthreads();

  const uint32_t total_warps = gridDim.x * STAGE1_WARPS;
  const uint32_t global_warp = blockIdx.x * STAGE1_WARPS + warp_id;

  float best_val = -INFINITY;
  uint32_t best_idx = 0x7fffffffu;

  for (uint32_t row = global_warp; row < N; row += total_warps) {
    const int4* w4 = reinterpret_cast<const int4*>(w + static_cast<uint64_t>(row) * K);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t iv = lane; iv < k_vec; iv += 32u) {
      const int4 xv = sx4[iv];
      const int4 wv = w4[iv];
      const half2* hx2 = reinterpret_cast<const half2*>(&xv);
      const half2* hw2 = reinterpret_cast<const half2*>(&wv);
      const float2 x0 = __half22float2(hx2[0]);
      const float2 w0 = __half22float2(hw2[0]);
      const float2 x1 = __half22float2(hx2[1]);
      const float2 w1 = __half22float2(hw2[1]);
      const float2 x2 = __half22float2(hx2[2]);
      const float2 w2 = __half22float2(hw2[2]);
      const float2 x3 = __half22float2(hx2[3]);
      const float2 w3 = __half22float2(hw2[3]);
      acc0 = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc0));
      acc1 = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc1));
      acc2 = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc2));
      acc3 = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc3));
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, off);
    }
    if (lane == 0u && is_better(sum, row, best_val, best_idx)) {
      best_val = sum;
      best_idx = row;
    }
  }

  __shared__ float s_val[STAGE1_WARPS];
  __shared__ uint32_t s_idx[STAGE1_WARPS];
  if (lane == 0u) {
    s_val[warp_id] = best_val;
    s_idx[warp_id] = best_idx;
  }
  __syncthreads();

  if (warp_id == 0u) {
    float v = (lane < STAGE1_WARPS) ? s_val[lane] : -INFINITY;
    uint32_t idx = (lane < STAGE1_WARPS) ? s_idx[lane] : 0x7fffffffu;
#pragma unroll
    for (int off = STAGE1_WARPS / 2; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, v, off);
      const uint32_t oidx = __shfl_down_sync(0xffffffffu, idx, off);
      if (is_better(ov, oidx, v, idx)) {
        v = ov;
        idx = oidx;
      }
    }
    if (lane == 0u) {
      block_vals[blockIdx.x] = v;
      block_idxs[blockIdx.x] = idx;
    }
  }
}

/// Stage 2: Reduce <= MAX_BLOCKS (val, idx) pairs into packed [1, 2] int32:
/// out_packed[0] = float_as_int(max_val), out_packed[1] = argmax + vocab_start.
__global__ void gemv_argmax_stage2(
    const float* __restrict__ block_vals,
    const uint32_t* __restrict__ block_idxs,
    int32_t* __restrict__ out_packed,
    uint32_t num_blocks,
    int32_t vocab_start) {
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;

  float v = -INFINITY;
  uint32_t idx = 0x7fffffffu;
  for (uint32_t i = tid; i < num_blocks; i += 256u) {
    const float cv = block_vals[i];
    const uint32_t cidx = block_idxs[i];
    if (is_better(cv, cidx, v, idx)) {
      v = cv;
      idx = cidx;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, v, off);
    const uint32_t oidx = __shfl_down_sync(0xffffffffu, idx, off);
    if (is_better(ov, oidx, v, idx)) {
      v = ov;
      idx = oidx;
    }
  }
  __shared__ float s_val[8];
  __shared__ uint32_t s_idx[8];
  if (lane == 0u) {
    s_val[warp_id] = v;
    s_idx[warp_id] = idx;
  }
  __syncthreads();

  if (warp_id == 0u) {
    float bv = (lane < 8u) ? s_val[lane] : -INFINITY;
    uint32_t bidx = (lane < 8u) ? s_idx[lane] : 0x7fffffffu;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, bv, off);
      const uint32_t oidx = __shfl_down_sync(0xffffffffu, bidx, off);
      if (is_better(ov, oidx, bv, bidx)) {
        bv = ov;
        bidx = oidx;
      }
    }
    if (lane == 0u) {
      out_packed[0] = __float_as_int(bv);
      out_packed[1] = static_cast<int32_t>(bidx) + vocab_start;
    }
  }
}

}  // namespace fp16_gemv_argmax

inline void sm70_fp16_gemv_argmax_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView block_vals,
    tvm::ffi::TensorView block_idxs,
    tvm::ffi::TensorView out_packed,
    int64_t vocab_start) {
  using namespace host;
  SymbolicSize N{"N"}, K{"K"};
  SymbolicDevice device;
  TensorMatcher({1, K}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(x);
  TensorMatcher({N, K}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(w);
  TensorMatcher({1, 2}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(out_packed);

  const uint32_t n = static_cast<uint32_t>(N.unwrap());
  const uint32_t k = static_cast<uint32_t>(K.unwrap());
  CHECK_HOST(n > 0u && k > 0u && (k & 7u) == 0u && k <= fp16_gemv_argmax::MAX_SMEM_K);
  CHECK_HOST(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16u == 0u);
  CHECK_HOST(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16u == 0u);

  const uint32_t max_blocks = static_cast<uint32_t>(fp16_gemv_argmax::MAX_BLOCKS);
  const uint32_t needed_blocks = (n + fp16_gemv_argmax::STAGE1_WARPS - 1u) / fp16_gemv_argmax::STAGE1_WARPS;
  const uint32_t grid = needed_blocks < max_blocks ? needed_blocks : max_blocks;
  const uint32_t smem_bytes = k * sizeof(half);
  const auto dev = device.unwrap();

  LaunchKernel(dim3(grid), fp16_gemv_argmax::STAGE1_THREADS, dev, smem_bytes)(
      fp16_gemv_argmax::gemv_argmax_stage1,
      static_cast<const half*>(x.data_ptr()),
      static_cast<const half*>(w.data_ptr()),
      static_cast<float*>(block_vals.data_ptr()),
      static_cast<uint32_t*>(block_idxs.data_ptr()),
      n,
      k);
  LaunchKernel(dim3(1), 256, dev)(
      fp16_gemv_argmax::gemv_argmax_stage2,
      static_cast<const float*>(block_vals.data_ptr()),
      static_cast<const uint32_t*>(block_idxs.data_ptr()),
      static_cast<int32_t*>(out_packed.data_ptr()),
      grid,
      static_cast<int32_t>(vocab_start));
}

}  // namespace sglang

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_fp16.h>
#include <limits>
#include <mma.h>

namespace sglang {

static_assert(SGL_CUDA_ARCH == 700, "Packed FP8 vector GEMV requires SM70");

namespace fp8_gemv {

template <bool Fused>
__device__ __forceinline__ float accumulate(float value, float weight, float sum) {
  // Wider verification blocks are arithmetic limited. Both multiplicands are
  // FP16 values, so their product is exact in FP32; FMA saves an instruction.
  // Keep the qualified <=4-row reduction order unchanged.
  if constexpr (Fused)
    return __fmaf_rn(value, weight, sum);
  else
    return __fadd_rn(sum, __fmul_rn(value, weight));
}

template <bool Aligned>
__device__ __forceinline__ half2 load_scale_pair(const half* p) {
  if constexpr (Aligned)
    return *reinterpret_cast<const half2*>(p);
  else
    return __halves2half2(p[0], p[1]);
}

/// Decode four E4M3 bytes together, retaining FP16 operands and FP32 partials.
template <int Rows, int Group, bool Aligned>
__global__ void vector_partial(
    const half* __restrict__ x,
    const uint32_t* __restrict__ w,
    const half* __restrict__ scales,
    float* __restrict__ p,
    uint32_t n,
    uint32_t k,
    uint32_t pn,
    uint32_t pk,
    uint32_t macro) {
  constexpr int BN = 64, KL = 8, NW = BN / 4;
  static_assert(Rows >= 1 && Rows <= 8 && (Group == 32 || Group == 128));
  const uint32_t word_lane = threadIdx.x % NW;
  const uint32_t k_lane = threadIdx.x / NW;
  const uint32_t tiles = macro / 64;
  const uint32_t ntile = blockIdx.x / (macro / BN);
  const uint32_t sub = blockIdx.x % (macro / BN);
  const uint32_t col = ntile * macro + (word_lane % tiles) * 64 + sub * (BN / tiles) + 4 * (word_lane / tiles);
  const uint32_t first_k = blockIdx.y * 128;
  float accum[Rows][4] = {};
#pragma unroll
  for (int group = 0; group < 128; group += Group) {
    const uint32_t scale_at = ((first_k + group) / Group) * pn + col;
    const half2 s01 = load_scale_pair<Aligned>(scales + scale_at);
    const half2 s23 = load_scale_pair<Aligned>(scales + scale_at + 2);
#pragma unroll
    for (int step = 0; step < Group / KL; ++step) {
      const uint32_t kk = first_k + group + step * KL + k_lane;
      const uint32_t at =
          (kk / 16) * pn * 4 + ntile * tiles * 256 + ((kk % 16) * 16 + (col % 64) / 4) * tiles + (col / 64) % tiles;
      const uint32_t packed = w[at], high = packed >> 8;
      const uint32_t b01 = ((packed & 0x007f007fu) << 7) | ((packed & 0x00800080u) << 8);
      const uint32_t b23 = ((high & 0x007f007fu) << 7) | ((high & 0x00800080u) << 8);
      const half2 h01 = __halves2half2(__ushort_as_half(b01 & 65535), __ushort_as_half(b01 >> 16));
      const half2 h23 = __halves2half2(__ushort_as_half(b23 & 65535), __ushort_as_half(b23 >> 16));
      // Half multiplication gives the same rounded operand as the original
      // FP32 scale product followed by FP16 conversion. Products with X and
      // all K accumulation below stay FP32, including values beyond FP16 range.
      const float2 f01 = __half22float2(__hmul2(h01, s01));
      const float2 f23 = __half22float2(__hmul2(h23, s23));
#pragma unroll
      for (int row = 0; row < Rows; ++row) {
        const float value = kk < k ? __half2float(x[row * k + kk]) : 0.0f;
        accum[row][0] = accumulate<(Rows >= 5 && Group == 32)>(value, f01.x, accum[row][0]);
        accum[row][1] = accumulate<(Rows >= 5 && Group == 32)>(value, f01.y, accum[row][1]);
        accum[row][2] = accumulate<(Rows >= 5 && Group == 32)>(value, f23.x, accum[row][2]);
        accum[row][3] = accumulate<(Rows >= 5 && Group == 32)>(value, f23.y, accum[row][3]);
      }
    }
  }
  __shared__ __align__(16) float sums[Rows][KL][BN];
#pragma unroll
  for (int row = 0; row < Rows; ++row)
    *reinterpret_cast<float4*>(&sums[row][k_lane][word_lane * 4]) =
        make_float4(accum[row][0], accum[row][1], accum[row][2], accum[row][3]);
  __syncthreads();
  if (k_lane == 0) {
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
      float4 value = *reinterpret_cast<float4*>(&sums[row][0][word_lane * 4]);
#pragma unroll
      for (int split = 1; split < KL; ++split) {
        const float4 v = *reinterpret_cast<float4*>(&sums[row][split][word_lane * 4]);
        value.x = __fadd_rn(value.x, v.x);
        value.y = __fadd_rn(value.y, v.y);
        value.z = __fadd_rn(value.z, v.z);
        value.w = __fadd_rn(value.w, v.w);
      }
      const float values[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
      for (int c = 0; c < 4; ++c)
        if (col + c < n) p[(row * (pk / 128) + blockIdx.y) * n + col + c] = values[c];
    }
  }
}
}  // namespace fp8_gemv

/// Validate a packed Marlin projection and launch its FP32 partial contraction.
template <int Rows, int Group>
void sm70_fp8_vector_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView partials,
    tvm::ffi::TensorView output) {
  using namespace host;
  SymbolicSize k{"k"}, n{"n"}, pn{"pn"}, pk16{"pk16"}, groups{"groups"}, packed_n{"packed_n"};
  SymbolicDevice device;
  TensorMatcher({Rows, k}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(x);
  TensorMatcher({groups, pn}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(scales);
  TensorMatcher({pk16, packed_n}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(w);
  TensorMatcher({Rows, n}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(output);
  const auto pk = pk16.unwrap() * 16;
  TensorMatcher({Rows, pk / 128, n}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(partials);
  CHECK_HOST(pk > 0 && pk % 128 == 0 && groups.unwrap() * Group == pk && pn.unwrap() % 128 == 0);
  CHECK_HOST(packed_n.unwrap() == pn.unwrap() * 4);
  CHECK_HOST(0 < k.unwrap() && k.unwrap() <= pk && 0 < n.unwrap() && n.unwrap() <= pn.unwrap());
  CHECK_HOST(static_cast<uint64_t>(pk) * pn.unwrap() <= std::numeric_limits<uint32_t>::max());
  CHECK_HOST(static_cast<uint64_t>(Rows) * pk / 128 * n.unwrap() <= std::numeric_limits<uint32_t>::max());
  const auto kernel = reinterpret_cast<uintptr_t>(scales.data_ptr()) % 4 == 0
                          ? fp8_gemv::vector_partial<Rows, Group, true>
                          : fp8_gemv::vector_partial<Rows, Group, false>;
  LaunchKernel(dim3(pn.unwrap() / 64, pk / 128), 128, device.unwrap())(
      kernel,
      static_cast<const half*>(x.data_ptr()),
      static_cast<const uint32_t*>(w.data_ptr()),
      static_cast<const half*>(scales.data_ptr()),
      static_cast<float*>(partials.data_ptr()),
      static_cast<uint32_t>(n.unwrap()),
      static_cast<uint32_t>(k.unwrap()),
      static_cast<uint32_t>(pn.unwrap()),
      static_cast<uint32_t>(pk),
      pn.unwrap() % 256 == 0 ? 256u : 128u);
}

namespace fp8_wmma {

__device__ __forceinline__ half2 unpack_e4m3_lo(uint32_t packed) {
  uint32_t b = ((packed & 0x007f007fu) << 7) | ((packed & 0x00800080u) << 8);
  return *reinterpret_cast<const half2*>(&b);
}

__device__ __forceinline__ half2 unpack_e4m3_hi(uint32_t packed) {
  uint32_t high = packed >> 8;
  uint32_t b = ((high & 0x007f007fu) << 7) | ((high & 0x00800080u) << 8);
  return *reinterpret_cast<const half2*>(&b);
}

__device__ __forceinline__ void store_half4(half* dst, half2 a, half2 b) {
  uint2 v;
  v.x = *reinterpret_cast<const uint32_t*>(&a);
  v.y = *reinterpret_cast<const uint32_t*>(&b);
  *reinterpret_cast<uint2*>(dst) = v;
}

/// Volta HMMA (m8n32k16, FP16 -> FP32) over packed SM70 Marlin E4M3 weights.
/// Each CTA processes one full macro column block (BN = Tiles * 64: 256 or 128)
/// so global weight loads are 100% coalesced 128-bit (Tiles=4) or 64-bit (Tiles=2).
template <int Rows, int Group, int Tiles, bool Aligned>
__global__ void __launch_bounds__(128, 4) wmma_partial(
    const half* __restrict__ x,
    const uint32_t* __restrict__ w,
    const half* __restrict__ scales,
    float* __restrict__ partials,
    half* __restrict__ output,
    uint32_t n,
    uint32_t k,
    uint32_t pn,
    uint32_t pk) {
  using namespace nvcuda;
  static_assert(Rows >= 1 && Rows <= 8);
  static_assert(Group == 32 || Group == 128);
  static_assert(Tiles == 2 || Tiles == 4);

  constexpr int BN = Tiles * 64;
  constexpr int A_STRIDE = 128 + 8;
  constexpr int B_STRIDE = BN + 8;
  constexpr int WARP_TILES = Tiles / 2;  // 2 for BN=256 (64 cols/warp), 1 for BN=128 (32 cols/warp)

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t ntile = blockIdx.x;
  const uint32_t col_base = ntile * BN;
  const uint32_t total_kb = pk >> 7;
  const uint32_t splits = gridDim.y;
  const uint32_t split_id = blockIdx.y;
  const uint32_t kb_start = (split_id * total_kb) / splits;
  const uint32_t kb_end = ((split_id + 1) * total_kb) / splits;
  if (kb_start >= kb_end) return;

  __shared__ __align__(16) half a_smem[8][A_STRIDE];
  __shared__ __align__(16) half b_smem[2][16][B_STRIDE];

  wmma::fragment<wmma::accumulator, 8, 32, 16, float> acc[WARP_TILES];
#pragma unroll
  for (int wt = 0; wt < WARP_TILES; ++wt) {
    wmma::fill_fragment(acc[wt], 0.0f);
  }

  const uint32_t k0 = tid >> 4;        // 0..7
  const uint32_t k1 = k0 + 8;          // 8..15
  const uint32_t n_chunk = tid & 15;   // 0..15 (each chunk = 4 consecutive cols)
  const uint32_t chunk_off = n_chunk * 4;
  const uint32_t w_k_stride = pn * 4;
  const uint32_t w_ntile_off = ntile * (Tiles * 256);

  // Zero unused M rows in a_smem once.
  for (uint32_t r = Rows; r < 8; ++r) {
    a_smem[r][tid] = __float2half(0.0f);
  }

  int stage = 0;
  for (uint32_t kb = kb_start; kb < kb_end; ++kb) {
    const uint32_t first_k = kb * 128;
    // Load A[0..Rows-1, first_k..first_k+127] into a_smem.
    const uint32_t gk = first_k + tid;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      a_smem[r][tid] = gk < k ? x[r * k + gk] : __float2half(0.0f);
    }

#pragma unroll
    for (int g = 0; g < 128; g += Group) {
      const uint32_t scale_row = ((first_k + g) / Group) * pn + col_base + chunk_off;
      half2 s01[Tiles], s23[Tiles];
#pragma unroll
      for (int sub = 0; sub < Tiles; ++sub) {
        const half* sp = scales + scale_row + sub * 64;
        s01[sub] = fp8_gemv::load_scale_pair<Aligned>(sp);
        s23[sub] = fp8_gemv::load_scale_pair<Aligned>(sp + 2);
      }

      constexpr int STEPS = Group / 16;
      // Prefetch first 16-K weight slice into b_smem[stage].
      {
        const uint32_t kg = (first_k + g) >> 4;
        const uint32_t* w_base = w + kg * w_k_stride + w_ntile_off;
        if constexpr (Tiles == 4) {
          const uint4 v0 = reinterpret_cast<const uint4*>(w_base)[tid];
          const uint4 v1 = reinterpret_cast<const uint4*>(w_base)[tid + 128];
          store_half4(&b_smem[stage][k0][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v0.x), s01[0]), __hmul2(unpack_e4m3_hi(v0.x), s23[0]));
          store_half4(&b_smem[stage][k0][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v0.y), s01[1]), __hmul2(unpack_e4m3_hi(v0.y), s23[1]));
          store_half4(&b_smem[stage][k0][2 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v0.z), s01[2]), __hmul2(unpack_e4m3_hi(v0.z), s23[2]));
          store_half4(&b_smem[stage][k0][3 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v0.w), s01[3]), __hmul2(unpack_e4m3_hi(v0.w), s23[3]));
          store_half4(&b_smem[stage][k1][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v1.x), s01[0]), __hmul2(unpack_e4m3_hi(v1.x), s23[0]));
          store_half4(&b_smem[stage][k1][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v1.y), s01[1]), __hmul2(unpack_e4m3_hi(v1.y), s23[1]));
          store_half4(&b_smem[stage][k1][2 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v1.z), s01[2]), __hmul2(unpack_e4m3_hi(v1.z), s23[2]));
          store_half4(&b_smem[stage][k1][3 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v1.w), s01[3]), __hmul2(unpack_e4m3_hi(v1.w), s23[3]));
        } else {
          const uint2 v0 = reinterpret_cast<const uint2*>(w_base)[tid];
          const uint2 v1 = reinterpret_cast<const uint2*>(w_base)[tid + 128];
          store_half4(&b_smem[stage][k0][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v0.x), s01[0]), __hmul2(unpack_e4m3_hi(v0.x), s23[0]));
          store_half4(&b_smem[stage][k0][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v0.y), s01[1]), __hmul2(unpack_e4m3_hi(v0.y), s23[1]));
          store_half4(&b_smem[stage][k1][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v1.x), s01[0]), __hmul2(unpack_e4m3_hi(v1.x), s23[0]));
          store_half4(&b_smem[stage][k1][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v1.y), s01[1]), __hmul2(unpack_e4m3_hi(v1.y), s23[1]));
        }
      }
      __syncthreads();

#pragma unroll
      for (int s = 0; s < STEPS; ++s) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        // Issue global load for next 16-K slice while computing WMMA on cur.
        uint4 nv0, nv1;
        uint2 mv0, mv1;
        if (s + 1 < STEPS) {
          const uint32_t kg_next = ((first_k + g) >> 4) + s + 1;
          const uint32_t* w_next = w + kg_next * w_k_stride + w_ntile_off;
          if constexpr (Tiles == 4) {
            nv0 = reinterpret_cast<const uint4*>(w_next)[tid];
            nv1 = reinterpret_cast<const uint4*>(w_next)[tid + 128];
          } else {
            mv0 = reinterpret_cast<const uint2*>(w_next)[tid];
            mv1 = reinterpret_cast<const uint2*>(w_next)[tid + 128];
          }
        }

        wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> frag_a;
        wmma::load_matrix_sync(frag_a, &a_smem[0][g + s * 16], A_STRIDE);
#pragma unroll
        for (int wt = 0; wt < WARP_TILES; ++wt) {
          wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::row_major> frag_b;
          const uint32_t warp_col = (warp_id * WARP_TILES + wt) * 32;
          wmma::load_matrix_sync(frag_b, &b_smem[cur][0][warp_col], B_STRIDE);
          wmma::mma_sync(acc[wt], frag_a, frag_b, acc[wt]);
        }

        if (s + 1 < STEPS) {
          if constexpr (Tiles == 4) {
            store_half4(&b_smem[nxt][k0][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv0.x), s01[0]), __hmul2(unpack_e4m3_hi(nv0.x), s23[0]));
            store_half4(&b_smem[nxt][k0][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv0.y), s01[1]), __hmul2(unpack_e4m3_hi(nv0.y), s23[1]));
            store_half4(&b_smem[nxt][k0][2 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv0.z), s01[2]), __hmul2(unpack_e4m3_hi(nv0.z), s23[2]));
            store_half4(&b_smem[nxt][k0][3 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv0.w), s01[3]), __hmul2(unpack_e4m3_hi(nv0.w), s23[3]));
            store_half4(&b_smem[nxt][k1][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv1.x), s01[0]), __hmul2(unpack_e4m3_hi(nv1.x), s23[0]));
            store_half4(&b_smem[nxt][k1][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv1.y), s01[1]), __hmul2(unpack_e4m3_hi(nv1.y), s23[1]));
            store_half4(&b_smem[nxt][k1][2 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv1.z), s01[2]), __hmul2(unpack_e4m3_hi(nv1.z), s23[2]));
            store_half4(&b_smem[nxt][k1][3 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv1.w), s01[3]), __hmul2(unpack_e4m3_hi(nv1.w), s23[3]));
          } else {
            store_half4(&b_smem[nxt][k0][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(mv0.x), s01[0]), __hmul2(unpack_e4m3_hi(mv0.x), s23[0]));
            store_half4(&b_smem[nxt][k0][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(mv0.y), s01[1]), __hmul2(unpack_e4m3_hi(mv0.y), s23[1]));
            store_half4(&b_smem[nxt][k1][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(mv1.x), s01[0]), __hmul2(unpack_e4m3_hi(mv1.x), s23[0]));
            store_half4(&b_smem[nxt][k1][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(mv1.y), s01[1]), __hmul2(unpack_e4m3_hi(mv1.y), s23[1]));
          }
          __syncthreads();
          stage = nxt;
        } else {
          __syncthreads();
          stage = nxt;
        }
      }
    }
  }

  // Reuse b_smem as FP32 output staging: 8 * BN floats <= 2 * 16 * (BN + 8) halfs.
  float* c_smem = reinterpret_cast<float*>(&b_smem[0][0][0]);
#pragma unroll
  for (int wt = 0; wt < WARP_TILES; ++wt) {
    const uint32_t warp_col = (warp_id * WARP_TILES + wt) * 32;
    wmma::store_matrix_sync(c_smem + warp_col, acc[wt], BN, wmma::mem_row_major);
  }
  __syncthreads();

  if (splits == 1) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      for (uint32_t c = tid; c < BN; c += 128) {
        const uint32_t col = col_base + c;
        if (col < n) output[r * n + col] = __float2half(c_smem[r * BN + c]);
      }
    }
  } else {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      for (uint32_t c = tid; c < BN; c += 128) {
        const uint32_t col = col_base + c;
        if (col < n) partials[(r * splits + split_id) * n + col] = c_smem[r * BN + c];
      }
    }
  }
}

__global__ void wmma_reduce(
    const float* __restrict__ partials,
    half* __restrict__ output,
    uint32_t n,
    uint32_t splits) {
  const uint32_t row = blockIdx.y;
  const uint32_t col4 = (blockIdx.x * 128 + threadIdx.x) * 4;
  if ((n & 3u) == 0u && col4 + 3u < n) {
    const float* base = partials + (static_cast<uint64_t>(row) * splits) * n + col4;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0; s < splits; ++s) {
      const float4 v = *reinterpret_cast<const float4*>(base + static_cast<uint64_t>(s) * n);
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
    const half2 h01 = __floats2half2_rn(sum.x, sum.y);
    const half2 h23 = __floats2half2_rn(sum.z, sum.w);
    store_half4(output + static_cast<uint64_t>(row) * n + col4, h01, h23);
  } else {
    for (uint32_t c = col4; c < n && c < col4 + 4; ++c) {
      const float* base = partials + (static_cast<uint64_t>(row) * splits) * n + c;
      float sum = 0.0f;
      for (uint32_t s = 0; s < splits; ++s) {
        sum += base[static_cast<uint64_t>(s) * n];
      }
      output[static_cast<uint64_t>(row) * n + c] = __float2half(sum);
    }
  }
}

}  // namespace fp8_wmma

/// Launch Volta WMMA (m8n32k16) packed FP8 GEMM + optional split-K reduction.
template <int Rows, int Group>
void sm70_fp8_wmma_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView partials,
    tvm::ffi::TensorView output) {
  using namespace host;
  SymbolicSize k{"k"}, n{"n"}, pn{"pn"}, pk16{"pk16"}, groups{"groups"}, packed_n{"packed_n"};
  SymbolicDevice device;
  TensorMatcher({Rows, k}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(x);
  TensorMatcher({groups, pn}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(scales);
  TensorMatcher({pk16, packed_n}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(w);
  TensorMatcher({Rows, n}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(output);
  const auto pk = pk16.unwrap() * 16;
  const uint32_t total_kb = static_cast<uint32_t>(pk / 128);
  TensorMatcher({Rows, pk / 128, n}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(partials);
  CHECK_HOST(pk > 0 && pk % 128 == 0 && groups.unwrap() * Group == pk && pn.unwrap() % 128 == 0);
  CHECK_HOST(packed_n.unwrap() == pn.unwrap() * 4);
  CHECK_HOST(0 < k.unwrap() && k.unwrap() <= pk && 0 < n.unwrap() && n.unwrap() <= pn.unwrap());
  CHECK_HOST(static_cast<uint64_t>(pk) * pn.unwrap() <= std::numeric_limits<uint32_t>::max());
  CHECK_HOST(static_cast<uint64_t>(Rows) * total_kb * n.unwrap() <= std::numeric_limits<uint32_t>::max());

  const bool use_tiles4 = (pn.unwrap() % 256 == 0);
  const uint32_t n_tiles = static_cast<uint32_t>(pn.unwrap() / (use_tiles4 ? 256 : 128));
  // Pick an exact divisor of total_kb targeting >= 160 CTAs (2 waves on 80 SMs)
  // so every split processes the exact same number of K blocks (zero tail imbalance).
  uint32_t splits = 1u;
  if (total_kb > 2u) {
    const uint32_t target = (160u + n_tiles - 1u) / n_tiles;
    splits = total_kb;
    for (uint32_t d = 1u; d <= total_kb; ++d) {
      if (total_kb % d == 0u && d >= target) {
        splits = d;
        break;
      }
    }
  }

  const bool aligned = reinterpret_cast<uintptr_t>(scales.data_ptr()) % 4 == 0;
  const auto dev = device.unwrap();
  if (use_tiles4) {
    const auto kernel = aligned ? fp8_wmma::wmma_partial<Rows, Group, 4, true>
                                : fp8_wmma::wmma_partial<Rows, Group, 4, false>;
    LaunchKernel(dim3(n_tiles, splits), 128, dev)(
        kernel,
        static_cast<const half*>(x.data_ptr()),
        static_cast<const uint32_t*>(w.data_ptr()),
        static_cast<const half*>(scales.data_ptr()),
        static_cast<float*>(partials.data_ptr()),
        static_cast<half*>(output.data_ptr()),
        static_cast<uint32_t>(n.unwrap()),
        static_cast<uint32_t>(k.unwrap()),
        static_cast<uint32_t>(pn.unwrap()),
        static_cast<uint32_t>(pk));
  } else {
    const auto kernel = aligned ? fp8_wmma::wmma_partial<Rows, Group, 2, true>
                                : fp8_wmma::wmma_partial<Rows, Group, 2, false>;
    LaunchKernel(dim3(n_tiles, splits), 128, dev)(
        kernel,
        static_cast<const half*>(x.data_ptr()),
        static_cast<const uint32_t*>(w.data_ptr()),
        static_cast<const half*>(scales.data_ptr()),
        static_cast<float*>(partials.data_ptr()),
        static_cast<half*>(output.data_ptr()),
        static_cast<uint32_t>(n.unwrap()),
        static_cast<uint32_t>(k.unwrap()),
        static_cast<uint32_t>(pn.unwrap()),
        static_cast<uint32_t>(pk));
  }
  if (splits > 1u) {
    const uint32_t n_u32 = static_cast<uint32_t>(n.unwrap());
    const uint32_t grid_x = (n_u32 + 511u) / 512u;
    LaunchKernel(dim3(grid_x, Rows), 128, dev)(
        fp8_wmma::wmma_reduce,
        static_cast<const float*>(partials.data_ptr()),
        static_cast<half*>(output.data_ptr()),
        n_u32,
        splits);
  }
}

namespace fp8_wmma {

/// Fused tiled Volta HMMA (m8n32k16, FP16 -> FP32) over packed SM70 Marlin E4M3 weights
/// for arbitrary M (short/medium prefill appends). Reuses each decoded 16xBN weight tile
/// across BM = 16 or 32 query rows with zero global FP16 weight unpack buffer.
template <int BM, int Group, int Tiles, bool Aligned>
__global__ void __launch_bounds__(128, BM == 16 ? 4 : 3) wmma_tiled_partial(
    const half* __restrict__ x,
    const uint32_t* __restrict__ w,
    const half* __restrict__ scales,
    float* __restrict__ partials,
    half* __restrict__ output,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t pn,
    uint32_t pk) {
  using namespace nvcuda;
  static_assert(BM == 16 || BM == 32);
  static_assert(Group == 32 || Group == 128);
  static_assert(Tiles == 2 || Tiles == 4);

  constexpr int MT = BM / 8;
  constexpr int BN = Tiles * 64;
  constexpr int A_STRIDE = 128 + 8;
  constexpr int B_STRIDE = BN + 8;
  constexpr int WARP_TILES = Tiles / 2;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t ntile = blockIdx.x;
  const uint32_t col_base = ntile * BN;
  const uint32_t total_kb = pk >> 7;
  const uint32_t splits = gridDim.y;
  const uint32_t split_id = blockIdx.y;
  const uint32_t row_base = blockIdx.z * static_cast<uint32_t>(BM);
  const uint32_t kb_start = (split_id * total_kb) / splits;
  const uint32_t kb_end = ((split_id + 1) * total_kb) / splits;
  if (kb_start >= kb_end || row_base >= m) return;

  __shared__ __align__(16) half a_smem[BM][A_STRIDE];
  __shared__ __align__(16) half b_smem[2][16][B_STRIDE];

  wmma::fragment<wmma::accumulator, 8, 32, 16, float> acc[MT][WARP_TILES];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int wt = 0; wt < WARP_TILES; ++wt) {
      wmma::fill_fragment(acc[mt][wt], 0.0f);
    }
  }

  const uint32_t k0 = tid >> 4;
  const uint32_t k1 = k0 + 8;
  const uint32_t n_chunk = tid & 15;
  const uint32_t chunk_off = n_chunk * 4;
  const uint32_t a_row = tid >> 4;
  const uint32_t a_col8 = (tid & 15u) * 8u;
  const bool vec_a = ((k & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
  const uint32_t w_k_stride = pn * 4;
  const uint32_t w_ntile_off = ntile * (Tiles * 256);

  int stage = 0;
  for (uint32_t kb = kb_start; kb < kb_end; ++kb) {
    const uint32_t first_k = kb * 128;
    if (vec_a && first_k + 128u <= k) {
#pragma unroll
      for (int r0 = 0; r0 < BM; r0 += 8) {
        const uint32_t r = static_cast<uint32_t>(r0) + a_row;
        const uint32_t gr = row_base + r;
        if (gr < m) {
          *reinterpret_cast<uint4*>(&a_smem[r][a_col8]) =
              *reinterpret_cast<const uint4*>(
                  x + static_cast<uint64_t>(gr) * k + first_k + a_col8);
        } else {
          *reinterpret_cast<uint4*>(&a_smem[r][a_col8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    } else {
      const uint32_t gk = first_k + tid;
#pragma unroll
      for (int r = 0; r < BM; ++r) {
        const uint32_t gr = row_base + static_cast<uint32_t>(r);
        a_smem[r][tid] =
            (gr < m && gk < k) ? x[static_cast<uint64_t>(gr) * k + gk] : __float2half(0.0f);
      }
    }

#pragma unroll
    for (int g = 0; g < 128; g += Group) {
      const uint32_t scale_row = ((first_k + g) / Group) * pn + col_base + chunk_off;
      half2 s01[Tiles], s23[Tiles];
#pragma unroll
      for (int sub = 0; sub < Tiles; ++sub) {
        const half* sp = scales + scale_row + sub * 64;
        s01[sub] = fp8_gemv::load_scale_pair<Aligned>(sp);
        s23[sub] = fp8_gemv::load_scale_pair<Aligned>(sp + 2);
      }

      constexpr int STEPS = Group / 16;
      {
        const uint32_t kg = (first_k + g) >> 4;
        const uint32_t* w_base = w + kg * w_k_stride + w_ntile_off;
        if constexpr (Tiles == 4) {
          const uint4 v0 = reinterpret_cast<const uint4*>(w_base)[tid];
          const uint4 v1 = reinterpret_cast<const uint4*>(w_base)[tid + 128];
          store_half4(&b_smem[stage][k0][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v0.x), s01[0]), __hmul2(unpack_e4m3_hi(v0.x), s23[0]));
          store_half4(&b_smem[stage][k0][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v0.y), s01[1]), __hmul2(unpack_e4m3_hi(v0.y), s23[1]));
          store_half4(&b_smem[stage][k0][2 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v0.z), s01[2]), __hmul2(unpack_e4m3_hi(v0.z), s23[2]));
          store_half4(&b_smem[stage][k0][3 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v0.w), s01[3]), __hmul2(unpack_e4m3_hi(v0.w), s23[3]));
          store_half4(&b_smem[stage][k1][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v1.x), s01[0]), __hmul2(unpack_e4m3_hi(v1.x), s23[0]));
          store_half4(&b_smem[stage][k1][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v1.y), s01[1]), __hmul2(unpack_e4m3_hi(v1.y), s23[1]));
          store_half4(&b_smem[stage][k1][2 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v1.z), s01[2]), __hmul2(unpack_e4m3_hi(v1.z), s23[2]));
          store_half4(&b_smem[stage][k1][3 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v1.w), s01[3]), __hmul2(unpack_e4m3_hi(v1.w), s23[3]));
        } else {
          const uint2 v0 = reinterpret_cast<const uint2*>(w_base)[tid];
          const uint2 v1 = reinterpret_cast<const uint2*>(w_base)[tid + 128];
          store_half4(&b_smem[stage][k0][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v0.x), s01[0]), __hmul2(unpack_e4m3_hi(v0.x), s23[0]));
          store_half4(&b_smem[stage][k0][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v0.y), s01[1]), __hmul2(unpack_e4m3_hi(v0.y), s23[1]));
          store_half4(&b_smem[stage][k1][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v1.x), s01[0]), __hmul2(unpack_e4m3_hi(v1.x), s23[0]));
          store_half4(&b_smem[stage][k1][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(v1.y), s01[1]), __hmul2(unpack_e4m3_hi(v1.y), s23[1]));
        }
      }
      __syncthreads();

#pragma unroll
      for (int s = 0; s < STEPS; ++s) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        uint4 nv0, nv1;
        uint2 mv0, mv1;
        if (s + 1 < STEPS) {
          const uint32_t kg_next = ((first_k + g) >> 4) + s + 1;
          const uint32_t* w_next = w + kg_next * w_k_stride + w_ntile_off;
          if constexpr (Tiles == 4) {
            nv0 = reinterpret_cast<const uint4*>(w_next)[tid];
            nv1 = reinterpret_cast<const uint4*>(w_next)[tid + 128];
          } else {
            mv0 = reinterpret_cast<const uint2*>(w_next)[tid];
            mv1 = reinterpret_cast<const uint2*>(w_next)[tid + 128];
          }
        }

        wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::row_major> frag_b[WARP_TILES];
#pragma unroll
        for (int wt = 0; wt < WARP_TILES; ++wt) {
          const uint32_t warp_col = (warp_id * WARP_TILES + wt) * 32;
          wmma::load_matrix_sync(frag_b[wt], &b_smem[cur][0][warp_col], B_STRIDE);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> frag_a;
          wmma::load_matrix_sync(frag_a, &a_smem[mt * 8][g + s * 16], A_STRIDE);
#pragma unroll
          for (int wt = 0; wt < WARP_TILES; ++wt) {
            wmma::mma_sync(acc[mt][wt], frag_a, frag_b[wt], acc[mt][wt]);
          }
        }

        if (s + 1 < STEPS) {
          if constexpr (Tiles == 4) {
            store_half4(&b_smem[nxt][k0][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv0.x), s01[0]), __hmul2(unpack_e4m3_hi(nv0.x), s23[0]));
            store_half4(&b_smem[nxt][k0][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv0.y), s01[1]), __hmul2(unpack_e4m3_hi(nv0.y), s23[1]));
            store_half4(&b_smem[nxt][k0][2 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv0.z), s01[2]), __hmul2(unpack_e4m3_hi(nv0.z), s23[2]));
            store_half4(&b_smem[nxt][k0][3 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv0.w), s01[3]), __hmul2(unpack_e4m3_hi(nv0.w), s23[3]));
            store_half4(&b_smem[nxt][k1][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv1.x), s01[0]), __hmul2(unpack_e4m3_hi(nv1.x), s23[0]));
            store_half4(&b_smem[nxt][k1][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv1.y), s01[1]), __hmul2(unpack_e4m3_hi(nv1.y), s23[1]));
            store_half4(&b_smem[nxt][k1][2 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv1.z), s01[2]), __hmul2(unpack_e4m3_hi(nv1.z), s23[2]));
            store_half4(&b_smem[nxt][k1][3 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(nv1.w), s01[3]), __hmul2(unpack_e4m3_hi(nv1.w), s23[3]));
          } else {
            store_half4(&b_smem[nxt][k0][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(mv0.x), s01[0]), __hmul2(unpack_e4m3_hi(mv0.x), s23[0]));
            store_half4(&b_smem[nxt][k0][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(mv0.y), s01[1]), __hmul2(unpack_e4m3_hi(mv0.y), s23[1]));
            store_half4(&b_smem[nxt][k1][0 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(mv1.x), s01[0]), __hmul2(unpack_e4m3_hi(mv1.x), s23[0]));
            store_half4(&b_smem[nxt][k1][1 * 64 + chunk_off], __hmul2(unpack_e4m3_lo(mv1.y), s01[1]), __hmul2(unpack_e4m3_hi(mv1.y), s23[1]));
          }
          __syncthreads();
          stage = nxt;
        } else {
          __syncthreads();
          stage = nxt;
        }
      }
    }
  }

  // Stage 8 rows at a time in b_smem: 8 * BN floats <= 2 * 16 * (BN + 8) halfs.
  float* c_smem = reinterpret_cast<float*>(&b_smem[0][0][0]);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const uint32_t r0 = row_base + static_cast<uint32_t>(mt * 8);
    if (r0 >= m) break;
#pragma unroll
    for (int wt = 0; wt < WARP_TILES; ++wt) {
      const uint32_t warp_col = (warp_id * WARP_TILES + wt) * 32;
      wmma::store_matrix_sync(c_smem + warp_col, acc[mt][wt], BN, wmma::mem_row_major);
    }
    __syncthreads();

    const uint32_t r_end = (r0 + 8u < m) ? 8u : (m - r0);
    if (splits == 1) {
      for (uint32_t r = 0; r < r_end; ++r) {
        const uint64_t out_row = static_cast<uint64_t>(r0 + r) * n;
        for (uint32_t c = tid; c < BN; c += 128) {
          const uint32_t col = col_base + c;
          if (col < n) output[out_row + col] = __float2half(c_smem[r * BN + c]);
        }
      }
    } else {
      for (uint32_t r = 0; r < r_end; ++r) {
        const uint64_t p_row = (static_cast<uint64_t>(r0 + r) * splits + split_id) * n;
        for (uint32_t c = tid; c < BN; c += 128) {
          const uint32_t col = col_base + c;
          if (col < n) partials[p_row + col] = c_smem[r * BN + c];
        }
      }
    }
    if (mt + 1 < MT) __syncthreads();
  }
}

}  // namespace fp8_wmma

/// Launch fused tiled Volta HMMA (m8n32k16) packed FP8 GEMM for arbitrary M.
template <int BM, int Group>
void sm70_fp8_wmma_tiled_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView partials,
    tvm::ffi::TensorView output,
    int64_t splits_in) {
  using namespace host;
  SymbolicSize m{"m"}, k{"k"}, n{"n"}, pn{"pn"}, pk16{"pk16"}, groups{"groups"}, packed_n{"packed_n"};
  SymbolicDevice device;
  TensorMatcher({m, k}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(x);
  TensorMatcher({groups, pn}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(scales);
  TensorMatcher({pk16, packed_n}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(w);
  TensorMatcher({m, n}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(output);
  const auto pk = pk16.unwrap() * 16;
  const uint32_t total_kb = static_cast<uint32_t>(pk / 128);
  const uint32_t m_u32 = static_cast<uint32_t>(m.unwrap());
  const uint32_t n_u32 = static_cast<uint32_t>(n.unwrap());
  const uint32_t splits = static_cast<uint32_t>(splits_in);
  CHECK_HOST(m_u32 > 0 && splits >= 1u && splits <= total_kb);
  CHECK_HOST(pk > 0 && pk % 128 == 0 && groups.unwrap() * Group == pk && pn.unwrap() % 128 == 0);
  CHECK_HOST(packed_n.unwrap() == pn.unwrap() * 4);
  CHECK_HOST(0 < k.unwrap() && k.unwrap() <= pk && 0 < n.unwrap() && n.unwrap() <= pn.unwrap());
  CHECK_HOST(static_cast<uint64_t>(pk) * pn.unwrap() <= std::numeric_limits<uint32_t>::max());
  if (splits > 1u) {
    TensorMatcher({m, splits_in, n}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(partials);
  }

  const bool use_tiles4 = (pn.unwrap() % 256 == 0);
  const uint32_t n_tiles = static_cast<uint32_t>(pn.unwrap() / (use_tiles4 ? 256 : 128));
  const uint32_t m_tiles = (m_u32 + static_cast<uint32_t>(BM) - 1u) / static_cast<uint32_t>(BM);
  const bool aligned = reinterpret_cast<uintptr_t>(scales.data_ptr()) % 4 == 0;
  const auto dev = device.unwrap();

  if (use_tiles4) {
    const auto kernel = aligned ? fp8_wmma::wmma_tiled_partial<BM, Group, 4, true>
                                : fp8_wmma::wmma_tiled_partial<BM, Group, 4, false>;
    LaunchKernel(dim3(n_tiles, splits, m_tiles), 128, dev)(
        kernel,
        static_cast<const half*>(x.data_ptr()),
        static_cast<const uint32_t*>(w.data_ptr()),
        static_cast<const half*>(scales.data_ptr()),
        static_cast<float*>(partials.data_ptr()),
        static_cast<half*>(output.data_ptr()),
        m_u32,
        n_u32,
        static_cast<uint32_t>(k.unwrap()),
        static_cast<uint32_t>(pn.unwrap()),
        static_cast<uint32_t>(pk));
  } else {
    const auto kernel = aligned ? fp8_wmma::wmma_tiled_partial<BM, Group, 2, true>
                                : fp8_wmma::wmma_tiled_partial<BM, Group, 2, false>;
    LaunchKernel(dim3(n_tiles, splits, m_tiles), 128, dev)(
        kernel,
        static_cast<const half*>(x.data_ptr()),
        static_cast<const uint32_t*>(w.data_ptr()),
        static_cast<const half*>(scales.data_ptr()),
        static_cast<float*>(partials.data_ptr()),
        static_cast<half*>(output.data_ptr()),
        m_u32,
        n_u32,
        static_cast<uint32_t>(k.unwrap()),
        static_cast<uint32_t>(pn.unwrap()),
        static_cast<uint32_t>(pk));
  }
  if (splits > 1u) {
    const uint32_t grid_x = (n_u32 + 511u) / 512u;
    LaunchKernel(dim3(grid_x, m_u32), 128, dev)(
        fp8_wmma::wmma_reduce,
        static_cast<const float*>(partials.data_ptr()),
        static_cast<half*>(output.data_ptr()),
        n_u32,
        splits);
  }
}
}  // namespace sglang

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

static_assert(SGL_CUDA_ARCH == 700, "SM70 grouped FP8 MoE WMMA requires SM70");

namespace fp8_moe_wmma {

constexpr int MAX_ROUTES = 256;
constexpr int MAX_COUNT_EXPERTS = 512;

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

__device__ __forceinline__ half2 load_scale_pair(const half* p) {
  return *reinterpret_cast<const half2*>(p);
}

/// Group <= MAX_ROUTES (rows * topk) routes by local expert ID (up to 8 routes per group)
/// using a fully parallel shared-memory bitonic sort + prefix scan, and cooperatively
/// zero out_fp32[rows, hidden] in a single fast launch (~2-3 us).
__global__ void group_routes_and_zero(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ num_groups,
    int32_t* __restrict__ group_expert,
    int32_t* __restrict__ group_count,
    int32_t* __restrict__ group_token,
    int32_t* __restrict__ group_route,
    float* __restrict__ group_weight,
    float* __restrict__ out_fp32,
    uint32_t rows,
    uint32_t topk,
    uint32_t num_experts,
    uint32_t hidden,
    uint32_t sort_n) {
  const uint32_t tid = threadIdx.x;
  // Cooperatively zero out_fp32[rows * hidden] using float4 stores.
  const uint32_t total_f4 = (rows * hidden) >> 2;
  float4* out4 = reinterpret_cast<float4*>(out_fp32);
  const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (uint32_t i = tid; i < total_f4; i += blockDim.x) {
    out4[i] = zero4;
  }

  __shared__ uint32_t s_key[MAX_ROUTES];
  __shared__ int32_t s_head[MAX_ROUTES];
  __shared__ int32_t s_ghead[MAX_ROUTES];
  __shared__ int32_t s_gid[MAX_ROUTES];

  const uint32_t num_routes = rows * topk;
  if (tid < sort_n) {
    uint32_t key = 0xffffffffu;
    if (tid < num_routes) {
      const int32_t e = topk_ids[tid];
      if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
        key = (static_cast<uint32_t>(e) << 8) | tid;
      }
    }
    s_key[tid] = key;
  }
  __syncthreads();

  // In-place Batcher bitonic sort on s_key[0..sort_n-1] (ascending).
  for (uint32_t k = 2u; k <= sort_n; k <<= 1) {
    for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
      if (tid < sort_n) {
        const uint32_t ixj = tid ^ j;
        if (ixj > tid) {
          const uint32_t a = s_key[tid];
          const uint32_t b = s_key[ixj];
          const bool ascending = ((tid & k) == 0u);
          if ((a > b) == ascending) {
            s_key[tid] = b;
            s_key[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }

  // Find each identical-expert run's starting index via inclusive max-scan.
  uint32_t my_key = 0xffffffffu;
  bool valid = false;
  int32_t my_exp = -1;
  if (tid < sort_n) {
    my_key = s_key[tid];
    valid = (my_key != 0xffffffffu);
    my_exp = valid ? static_cast<int32_t>(my_key >> 8) : -1;
    const int32_t prev_exp =
        (tid > 0u && s_key[tid - 1u] != 0xffffffffu)
            ? static_cast<int32_t>(s_key[tid - 1u] >> 8)
            : -1;
    const bool is_run_head = valid && (tid == 0u || my_exp != prev_exp);
    s_head[tid] = is_run_head ? static_cast<int32_t>(tid) : 0;
  }
  __syncthreads();

  for (uint32_t offset = 1u; offset < sort_n; offset <<= 1) {
    int32_t v = (tid < sort_n) ? s_head[tid] : 0;
    if (tid >= offset && tid < sort_n) {
      const int32_t other = s_head[tid - offset];
      if (other > v) v = other;
    }
    __syncthreads();
    if (tid < sort_n) s_head[tid] = v;
    __syncthreads();
  }

  // Split runs into groups of <= 8 tokens and assign group IDs via inclusive sum-scan.
  int32_t pos_in_run = 0;
  if (tid < sort_n) {
    pos_in_run = valid ? (static_cast<int32_t>(tid) - s_head[tid]) : 0;
    const int32_t is_ghead = (valid && ((pos_in_run & 7) == 0)) ? 1 : 0;
    s_ghead[tid] = is_ghead;
    s_gid[tid] = is_ghead;
  }
  __syncthreads();

  for (uint32_t offset = 1u; offset < sort_n; offset <<= 1) {
    int32_t v = (tid < sort_n) ? s_gid[tid] : 0;
    if (tid >= offset && tid < sort_n) {
      v += s_gid[tid - offset];
    }
    __syncthreads();
    if (tid < sort_n) s_gid[tid] = v;
    __syncthreads();
  }

  if (tid < sort_n && valid) {
    const int32_t g = s_gid[tid] - 1;
    const int32_t slot = pos_in_run & 7;
    const uint32_t route = my_key & 255u;
    group_token[g * 8 + slot] = static_cast<int32_t>(route / topk);
    group_route[g * 8 + slot] = static_cast<int32_t>(route);
    group_weight[g * 8 + slot] = topk_weights[route];
    if (slot == 0) {
      group_expert[g] = my_exp;
    }
    const bool is_group_end =
        (tid + 1u == sort_n) || (s_key[tid + 1u] == 0xffffffffu) ||
        (s_ghead[tid + 1u] != 0);
    if (is_group_end) {
      group_count[g] = slot + 1;
    }
  }
  if (tid == 0u) {
    num_groups[0] = s_gid[sort_n - 1u];
  }
}

/// Group arbitrary num_routes across <= MAX_COUNT_EXPERTS local experts into <= 8-token
/// expert groups using a single-CTA 256-thread shared-memory counting sort + warp scan,
/// and cooperatively zero out_fp32[rows, hidden].
__global__ void group_routes_counting_and_zero(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ num_groups,
    int32_t* __restrict__ group_expert,
    int32_t* __restrict__ group_count,
    int32_t* __restrict__ group_token,
    int32_t* __restrict__ group_route,
    float* __restrict__ group_weight,
    float* __restrict__ out_fp32,
    uint32_t rows,
    uint32_t topk,
    uint32_t num_experts,
    uint32_t hidden) {
  const uint32_t tid = threadIdx.x;  // 0..255
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;

  // Cooperatively zero out_fp32[rows * hidden] using float4 stores.
  const uint32_t total_f4 = (rows * hidden) >> 2;
  float4* out4 = reinterpret_cast<float4*>(out_fp32);
  const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (uint32_t i = tid; i < total_f4; i += 256u) {
    out4[i] = zero4;
  }

  __shared__ int32_t s_count[MAX_COUNT_EXPERTS];
  __shared__ int32_t s_goff[MAX_COUNT_EXPERTS];
  __shared__ int32_t s_cursor[MAX_COUNT_EXPERTS];
  __shared__ int32_t warp_totals[8];

  s_count[tid] = 0;
  s_count[tid + 256u] = 0;
  __syncthreads();

  const uint32_t num_routes = rows * topk;
  for (uint32_t r = tid; r < num_routes; r += 256u) {
    const int32_t e = topk_ids[r];
    if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
      atomicAdd(&s_count[e], 1);
    }
  }
  __syncthreads();

  // Exclusive prefix sum of ceil(s_count[e] / 8) across up to 512 experts (2 per thread).
  const uint32_t i0 = tid * 2u;
  const uint32_t i1 = i0 + 1u;
  const int32_t g0 = (i0 < num_experts) ? ((s_count[i0] + 7) >> 3) : 0;
  const int32_t g1 = (i1 < num_experts) ? ((s_count[i1] + 7) >> 3) : 0;
  const int32_t pair_sum = g0 + g1;

  int32_t v = pair_sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int32_t u = __shfl_up_sync(0xffffffffu, v, off);
    if (lane >= static_cast<uint32_t>(off)) v += u;
  }
  if (lane == 31u) {
    warp_totals[warp_id] = v;
  }
  __syncthreads();

  if (warp_id == 0u) {
    int32_t wt = (lane < 8u) ? warp_totals[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int32_t u = __shfl_up_sync(0xffffffffu, wt, off);
      if (lane >= static_cast<uint32_t>(off)) wt += u;
    }
    if (lane < 8u) {
      warp_totals[lane] = wt;
    }
  }
  __syncthreads();

  const int32_t warp_excl = (warp_id > 0u) ? warp_totals[warp_id - 1u] : 0;
  const int32_t excl_i0 = warp_excl + (v - pair_sum);
  const int32_t excl_i1 = excl_i0 + g0;
  if (i0 < num_experts) {
    s_goff[i0] = excl_i0;
    s_cursor[i0] = 0;
  }
  if (i1 < num_experts) {
    s_goff[i1] = excl_i1;
    s_cursor[i1] = 0;
  }
  if (tid == 255u) {
    num_groups[0] = warp_totals[7];
  }
  __syncthreads();

  // Populate per-group expert ID and active token count.
  for (uint32_t e = tid; e < num_experts; e += 256u) {
    const int32_t cnt = s_count[e];
    if (cnt > 0) {
      const int32_t base_g = s_goff[e];
      const int32_t ng = (cnt + 7) >> 3;
      for (int32_t k = 0; k < ng; ++k) {
        group_expert[base_g + k] = static_cast<int32_t>(e);
        const int32_t rem = cnt - k * 8;
        group_count[base_g + k] = rem > 8 ? 8 : rem;
      }
    }
  }

  // Scatter active routes into their expert's 8-token groups.
  for (uint32_t r = tid; r < num_routes; r += 256u) {
    const int32_t e = topk_ids[r];
    if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
      const int32_t pos = atomicAdd(&s_cursor[e], 1);
      const int32_t g = s_goff[e] + (pos >> 3);
      const int32_t slot = pos & 7;
      const uint32_t idx = static_cast<uint32_t>(g) * 8u + static_cast<uint32_t>(slot);
      group_token[idx] = static_cast<int32_t>(r / topk);
      group_route[idx] = static_cast<int32_t>(r);
      group_weight[idx] = topk_weights[r];
    }
  }
}

/// Grouped Volta HMMA (m8n32k16) block-128 FP8 GEMM for W13 (gate+up).
/// Each CTA owns one active expert group (<= 8 tokens), one 256-col (Tiles=4) or 128-col (Tiles=2)
/// N macro block, and one K split. Writes FP16 directly to gate_up when splits == 1,
/// or FP32 to partials when splits > 1.
template <int Tiles>
__global__ void __launch_bounds__(128, 4) moe_w13_wmma(
    const half* __restrict__ x,
    const uint32_t* __restrict__ w13,
    const half* __restrict__ s13,
    const int32_t* __restrict__ num_groups,
    const int32_t* __restrict__ group_expert,
    const int32_t* __restrict__ group_count,
    const int32_t* __restrict__ group_token,
    const int32_t* __restrict__ group_route,
    half* __restrict__ gate_up_out,
    float* __restrict__ gate_up_partials,
    uint32_t n13,
    uint32_t hidden,
    uint32_t num_routes) {
  using namespace nvcuda;
  static_assert(Tiles == 2 || Tiles == 4);

  const uint32_t g = blockIdx.y;
  if (g >= static_cast<uint32_t>(num_groups[0])) return;

  constexpr int BN = Tiles * 64;
  constexpr int A_STRIDE = 128 + 8;
  constexpr int B_STRIDE = BN + 8;
  constexpr int WARP_TILES = Tiles / 2;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t ntile = blockIdx.x;
  const uint32_t col_base = ntile * BN;
  const uint32_t total_kb = hidden >> 7;
  const uint32_t splits = gridDim.z;
  const uint32_t split_id = blockIdx.z;
  const uint32_t kb_start = (split_id * total_kb) / splits;
  const uint32_t kb_end = ((split_id + 1) * total_kb) / splits;
  if (kb_start >= kb_end) return;

  const uint64_t expert = static_cast<uint64_t>(group_expert[g]);
  const int32_t cnt = group_count[g];

  __shared__ __align__(16) half a_smem[8][A_STRIDE];
  __shared__ __align__(16) half b_smem[2][16][B_STRIDE];
  __shared__ int32_t s_tok[8];
  __shared__ int32_t s_route[8];

  if (tid < static_cast<uint32_t>(cnt)) {
    s_tok[tid] = group_token[g * 8 + tid];
    s_route[tid] = group_route[g * 8 + tid];
  }
  __syncthreads();

  // Zero unused M rows in a_smem once.
  for (int32_t r = cnt; r < 8; ++r) {
    a_smem[r][tid] = __float2half(0.0f);
  }

  wmma::fragment<wmma::accumulator, 8, 32, 16, float> acc[WARP_TILES];
#pragma unroll
  for (int wt = 0; wt < WARP_TILES; ++wt) {
    wmma::fill_fragment(acc[wt], 0.0f);
  }

  const uint32_t k0 = tid >> 4;
  const uint32_t k1 = k0 + 8;
  const uint32_t n_chunk = tid & 15;
  const uint32_t chunk_off = n_chunk * 4;
  const uint64_t w_k_stride = static_cast<uint64_t>(n13) * 4ull;
  const uint64_t w_exp_base =
      expert * static_cast<uint64_t>(hidden >> 4) * w_k_stride +
      static_cast<uint64_t>(ntile) * (Tiles * 256ull);
  const uint64_t s_exp_base =
      expert * static_cast<uint64_t>(total_kb) * static_cast<uint64_t>(n13) +
      col_base + chunk_off;

  int stage = 0;
  for (uint32_t kb = kb_start; kb < kb_end; ++kb) {
    const uint32_t first_k = kb * 128;
    const uint32_t gk = first_k + tid;
    for (int32_t r = 0; r < cnt; ++r) {
      a_smem[r][tid] = x[static_cast<uint64_t>(s_tok[r]) * hidden + gk];
    }

    const half* sp_base = s13 + s_exp_base + static_cast<uint64_t>(kb) * n13;
    half2 s01[Tiles], s23[Tiles];
#pragma unroll
    for (int sub = 0; sub < Tiles; ++sub) {
      const half* sp = sp_base + sub * 64;
      s01[sub] = load_scale_pair(sp);
      s23[sub] = load_scale_pair(sp + 2);
    }

    // Prefetch first 16-K slice of this 128-K block.
    {
      const uint32_t kg = first_k >> 4;
      const uint32_t* w_base = w13 + w_exp_base + static_cast<uint64_t>(kg) * w_k_stride;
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
    for (int s = 0; s < 8; ++s) {
      const int cur = stage;
      const int nxt = stage ^ 1;
      uint4 nv0, nv1;
      uint2 mv0, mv1;
      if (s < 7) {
        const uint32_t kg_next = (first_k >> 4) + s + 1;
        const uint32_t* w_next = w13 + w_exp_base + static_cast<uint64_t>(kg_next) * w_k_stride;
        if constexpr (Tiles == 4) {
          nv0 = reinterpret_cast<const uint4*>(w_next)[tid];
          nv1 = reinterpret_cast<const uint4*>(w_next)[tid + 128];
        } else {
          mv0 = reinterpret_cast<const uint2*>(w_next)[tid];
          mv1 = reinterpret_cast<const uint2*>(w_next)[tid + 128];
        }
      }

      wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> frag_a;
      wmma::load_matrix_sync(frag_a, &a_smem[0][s * 16], A_STRIDE);
#pragma unroll
      for (int wt = 0; wt < WARP_TILES; ++wt) {
        wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::row_major> frag_b;
        const uint32_t warp_col = (warp_id * WARP_TILES + wt) * 32;
        wmma::load_matrix_sync(frag_b, &b_smem[cur][0][warp_col], B_STRIDE);
        wmma::mma_sync(acc[wt], frag_a, frag_b, acc[wt]);
      }

      if (s < 7) {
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
      }
      __syncthreads();
      stage = nxt;
    }
  }

  float* c_smem = reinterpret_cast<float*>(&b_smem[0][0][0]);
#pragma unroll
  for (int wt = 0; wt < WARP_TILES; ++wt) {
    const uint32_t warp_col = (warp_id * WARP_TILES + wt) * 32;
    wmma::store_matrix_sync(c_smem + warp_col, acc[wt], BN, wmma::mem_row_major);
  }
  __syncthreads();

  if (splits == 1) {
    for (int32_t r = 0; r < cnt; ++r) {
      const uint64_t route = static_cast<uint64_t>(s_route[r]);
      for (uint32_t c = tid; c < BN; c += 128) {
        gate_up_out[route * n13 + col_base + c] = __float2half(c_smem[r * BN + c]);
      }
    }
  } else {
    for (int32_t r = 0; r < cnt; ++r) {
      const uint64_t route = static_cast<uint64_t>(s_route[r]);
      for (uint32_t c = tid; c < BN; c += 128) {
        gate_up_partials[(split_id * static_cast<uint64_t>(num_routes) + route) * n13 + col_base + c] =
            c_smem[r * BN + c];
      }
    }
  }
}

/// Fused split-K reduce (optional) + SiLU * up (+ optional SwiGLU clamp).
__global__ void moe_silu_mul(
    const half* __restrict__ gate_up_in,
    const float* __restrict__ gate_up_partials,
    const int32_t* __restrict__ topk_ids,
    half* __restrict__ act_out,
    uint32_t inner,
    uint32_t num_routes,
    uint32_t num_experts,
    uint32_t splits,
    float clamp_limit) {
  const uint32_t route = blockIdx.y;
  const int32_t e = topk_ids[route];
  if (e < 0 || static_cast<uint32_t>(e) >= num_experts) return;
  const uint32_t col = blockIdx.x * 128 + threadIdx.x;
  if (col >= inner) return;
  const uint32_t n13 = 2 * inner;
  float gate, up;
  if (splits == 1) {
    gate = __half2float(gate_up_in[static_cast<uint64_t>(route) * n13 + col]);
    up = __half2float(gate_up_in[static_cast<uint64_t>(route) * n13 + inner + col]);
  } else {
    float g_sum = 0.0f, u_sum = 0.0f;
    for (uint32_t s = 0; s < splits; ++s) {
      const uint64_t base = (static_cast<uint64_t>(s) * num_routes + route) * n13;
      g_sum += gate_up_partials[base + col];
      u_sum += gate_up_partials[base + inner + col];
    }
    gate = __half2float(__float2half(g_sum));
    up = __half2float(__float2half(u_sum));
  }
  if (clamp_limit > 0.0f) {
    gate = fminf(gate, clamp_limit);
    up = fminf(fmaxf(up, -clamp_limit), clamp_limit);
  }
  float silu = gate / (1.0f + expf(-gate));
  if (clamp_limit > 0.0f) {
    silu = __half2float(__float2half(silu));
  }
  act_out[static_cast<uint64_t>(route) * inner + col] = __float2half(silu * up);
}

/// Grouped Volta HMMA (m8n32k16) block-128 FP8 GEMM for W2 + fused router-weighted
/// atomicAdd combine into FP32 output buffer (when splits == 1).
template <int Tiles>
__global__ void __launch_bounds__(128, 4) moe_w2_wmma_combine(
    const half* __restrict__ act,
    const uint32_t* __restrict__ w2,
    const half* __restrict__ s2,
    const int32_t* __restrict__ num_groups,
    const int32_t* __restrict__ group_expert,
    const int32_t* __restrict__ group_count,
    const int32_t* __restrict__ group_token,
    const int32_t* __restrict__ group_route,
    const float* __restrict__ group_weight,
    float* __restrict__ out_fp32,
    uint32_t hidden,
    uint32_t inner) {
  using namespace nvcuda;
  static_assert(Tiles == 2 || Tiles == 4);

  const uint32_t g = blockIdx.y;
  if (g >= static_cast<uint32_t>(num_groups[0])) return;

  constexpr int BN = Tiles * 64;
  constexpr int A_STRIDE = 128 + 8;
  constexpr int B_STRIDE = BN + 8;
  constexpr int WARP_TILES = Tiles / 2;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t ntile = blockIdx.x;
  const uint32_t col_base = ntile * BN;
  const uint32_t total_kb = inner >> 7;

  const uint64_t expert = static_cast<uint64_t>(group_expert[g]);
  const int32_t cnt = group_count[g];

  __shared__ __align__(16) half a_smem[8][A_STRIDE];
  __shared__ __align__(16) half b_smem[2][16][B_STRIDE];
  __shared__ int32_t s_tok[8];
  __shared__ int32_t s_route[8];
  __shared__ float s_weight[8];

  if (tid < static_cast<uint32_t>(cnt)) {
    s_tok[tid] = group_token[g * 8 + tid];
    s_route[tid] = group_route[g * 8 + tid];
    s_weight[tid] = group_weight[g * 8 + tid];
  }
  __syncthreads();

  for (int32_t r = cnt; r < 8; ++r) {
    a_smem[r][tid] = __float2half(0.0f);
  }

  wmma::fragment<wmma::accumulator, 8, 32, 16, float> acc[WARP_TILES];
#pragma unroll
  for (int wt = 0; wt < WARP_TILES; ++wt) {
    wmma::fill_fragment(acc[wt], 0.0f);
  }

  const uint32_t k0 = tid >> 4;
  const uint32_t k1 = k0 + 8;
  const uint32_t n_chunk = tid & 15;
  const uint32_t chunk_off = n_chunk * 4;
  const uint64_t w_k_stride = static_cast<uint64_t>(hidden) * 4ull;
  const uint64_t w_exp_base =
      expert * static_cast<uint64_t>(inner >> 4) * w_k_stride +
      static_cast<uint64_t>(ntile) * (Tiles * 256ull);
  const uint64_t s_exp_base =
      expert * static_cast<uint64_t>(total_kb) * static_cast<uint64_t>(hidden) +
      col_base + chunk_off;

  int stage = 0;
  for (uint32_t kb = 0; kb < total_kb; ++kb) {
    const uint32_t first_k = kb * 128;
    const uint32_t gk = first_k + tid;
    for (int32_t r = 0; r < cnt; ++r) {
      a_smem[r][tid] = act[static_cast<uint64_t>(s_route[r]) * inner + gk];
    }

    const half* sp_base = s2 + s_exp_base + static_cast<uint64_t>(kb) * hidden;
    half2 s01[Tiles], s23[Tiles];
#pragma unroll
    for (int sub = 0; sub < Tiles; ++sub) {
      const half* sp = sp_base + sub * 64;
      s01[sub] = load_scale_pair(sp);
      s23[sub] = load_scale_pair(sp + 2);
    }

    {
      const uint32_t kg = first_k >> 4;
      const uint32_t* w_base = w2 + w_exp_base + static_cast<uint64_t>(kg) * w_k_stride;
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
    for (int s = 0; s < 8; ++s) {
      const int cur = stage;
      const int nxt = stage ^ 1;
      uint4 nv0, nv1;
      uint2 mv0, mv1;
      if (s < 7) {
        const uint32_t kg_next = (first_k >> 4) + s + 1;
        const uint32_t* w_next = w2 + w_exp_base + static_cast<uint64_t>(kg_next) * w_k_stride;
        if constexpr (Tiles == 4) {
          nv0 = reinterpret_cast<const uint4*>(w_next)[tid];
          nv1 = reinterpret_cast<const uint4*>(w_next)[tid + 128];
        } else {
          mv0 = reinterpret_cast<const uint2*>(w_next)[tid];
          mv1 = reinterpret_cast<const uint2*>(w_next)[tid + 128];
        }
      }

      wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> frag_a;
      wmma::load_matrix_sync(frag_a, &a_smem[0][s * 16], A_STRIDE);
#pragma unroll
      for (int wt = 0; wt < WARP_TILES; ++wt) {
        wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::row_major> frag_b;
        const uint32_t warp_col = (warp_id * WARP_TILES + wt) * 32;
        wmma::load_matrix_sync(frag_b, &b_smem[cur][0][warp_col], B_STRIDE);
        wmma::mma_sync(acc[wt], frag_a, frag_b, acc[wt]);
      }

      if (s < 7) {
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
      }
      __syncthreads();
      stage = nxt;
    }
  }

  float* c_smem = reinterpret_cast<float*>(&b_smem[0][0][0]);
#pragma unroll
  for (int wt = 0; wt < WARP_TILES; ++wt) {
    const uint32_t warp_col = (warp_id * WARP_TILES + wt) * 32;
    wmma::store_matrix_sync(c_smem + warp_col, acc[wt], BN, wmma::mem_row_major);
  }
  __syncthreads();

  for (int32_t r = 0; r < cnt; ++r) {
    const uint64_t tok = static_cast<uint64_t>(s_tok[r]);
    const float rw = s_weight[r];
    for (uint32_t c = tid; c < BN; c += 128) {
      const float contrib = __half2float(__float2half(c_smem[r * BN + c] * rw));
      atomicAdd(&out_fp32[tok * hidden + col_base + c], contrib);
    }
  }
}

__global__ void moe_finalize_cast(
    const float* __restrict__ out_fp32,
    half* __restrict__ out_fp16,
    uint32_t total_elems,
    float routed_scale) {
  const uint32_t idx4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (idx4 + 3 < total_elems) {
    const float4 v = *reinterpret_cast<const float4*>(out_fp32 + idx4);
    const half2 h01 = __floats2half2_rn(v.x * routed_scale, v.y * routed_scale);
    const half2 h23 = __floats2half2_rn(v.z * routed_scale, v.w * routed_scale);
    store_half4(out_fp16 + idx4, h01, h23);
  }
}

}  // namespace fp8_moe_wmma

/// Run full grouped small-M (1..8 rows) block-128 FP8 routed MoE on Volta Tensor Cores.
inline void sm70_fp8_moe_wmma_run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s13,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView meta_i32,
    tvm::ffi::TensorView meta_f32,
    tvm::ffi::TensorView gate_up_buf,
    tvm::ffi::TensorView gate_up_partials,
    tvm::ffi::TensorView act_buf,
    tvm::ffi::TensorView out_fp32,
    double clamp_limit,
    double routed_scale,
    int64_t splits_13) {
  using namespace host;
  SymbolicSize rows{"rows"}, hidden{"hidden"}, topk{"topk"}, experts{"experts"};
  SymbolicSize h16{"h16"}, n13_4{"n13_4"}, i16{"i16"}, h4{"h4"};
  SymbolicSize h128{"h128"}, n13{"n13"}, i128{"i128"};
  SymbolicDevice device;

  TensorMatcher({rows, hidden}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(x);
  TensorMatcher({rows, hidden}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(output);
  TensorMatcher({rows, topk}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(topk_ids);
  TensorMatcher({rows, topk}).with_dtype<fp32_t>().with_device<kDLCUDA>(device).verify(topk_weights);
  TensorMatcher({experts, h16, n13_4}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(w13);
  TensorMatcher({experts, i16, h4}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(w2);
  TensorMatcher({experts, h128, n13}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(s13);
  TensorMatcher({experts, i128, hidden}).with_dtype<fp16_t>().with_device<kDLCUDA>(device).verify(s2);

  const uint32_t R = static_cast<uint32_t>(rows.unwrap());
  const uint32_t H = static_cast<uint32_t>(hidden.unwrap());
  const uint32_t TK = static_cast<uint32_t>(topk.unwrap());
  const uint32_t E = static_cast<uint32_t>(experts.unwrap());
  const uint32_t N13 = static_cast<uint32_t>(n13.unwrap());
  const uint32_t I = N13 / 2u;
  const uint32_t num_routes = R * TK;
  const bool use_bitonic = (R <= 8u && num_routes <= fp8_moe_wmma::MAX_ROUTES);
  CHECK_HOST(R >= 1 && TK >= 1);
  CHECK_HOST(use_bitonic || E <= fp8_moe_wmma::MAX_COUNT_EXPERTS);
  CHECK_HOST(E <= 0x007fffffu);
  CHECK_HOST(H % 128 == 0 && I % 128 == 0 && N13 == 2u * I);
  CHECK_HOST(h16.unwrap() * 16 == H && n13_4.unwrap() == N13 * 4u);
  CHECK_HOST(i16.unwrap() * 16 == I && h4.unwrap() == H * 4u);
  CHECK_HOST(h128.unwrap() * 128 == H && i128.unwrap() * 128 == I);
  CHECK_HOST(splits_13 >= 1 && splits_13 <= static_cast<int64_t>(H / 128));

  const uint32_t max_groups =
      use_bitonic ? num_routes : (num_routes <= E ? num_routes : (E + (num_routes - E) / 8u));
  CHECK_HOST(meta_i32.size(0) >= static_cast<int64_t>(1u + 18u * max_groups));
  CHECK_HOST(meta_f32.size(0) >= static_cast<int64_t>(8u * max_groups));

  const auto dev = device.unwrap();
  int32_t* meta = static_cast<int32_t*>(meta_i32.data_ptr());
  int32_t* num_groups = meta;
  int32_t* group_expert = meta + 1;
  int32_t* group_count = group_expert + max_groups;
  int32_t* group_token = group_count + max_groups;
  int32_t* group_route = group_token + max_groups * 8u;
  float* group_weight = static_cast<float*>(meta_f32.data_ptr());

  // 1. Group active local routes by expert ID (<= 8 tokens per group) and zero out_fp32.
  if (use_bitonic) {
    uint32_t sort_n = 1u;
    while (sort_n < num_routes) sort_n <<= 1;
    const uint32_t group_threads = sort_n < 128u ? 128u : sort_n;
    LaunchKernel(dim3(1), group_threads, dev)(
        fp8_moe_wmma::group_routes_and_zero,
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        static_cast<const float*>(topk_weights.data_ptr()),
        num_groups,
        group_expert,
        group_count,
        group_token,
        group_route,
        group_weight,
        static_cast<float*>(out_fp32.data_ptr()),
        R,
        TK,
        E,
        H,
        sort_n);
  } else {
    LaunchKernel(dim3(1), 256, dev)(
        fp8_moe_wmma::group_routes_counting_and_zero,
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        static_cast<const float*>(topk_weights.data_ptr()),
        num_groups,
        group_expert,
        group_count,
        group_token,
        group_route,
        group_weight,
        static_cast<float*>(out_fp32.data_ptr()),
        R,
        TK,
        E,
        H);
  }

  // 2. Grouped W13 (gate+up) WMMA GEMM.
  const uint32_t s13_splits = static_cast<uint32_t>(splits_13);
  if (N13 % 256u == 0u) {
    LaunchKernel(dim3(N13 / 256u, max_groups, s13_splits), 128, dev)(
        fp8_moe_wmma::moe_w13_wmma<4>,
        static_cast<const half*>(x.data_ptr()),
        static_cast<const uint32_t*>(w13.data_ptr()),
        static_cast<const half*>(s13.data_ptr()),
        num_groups,
        group_expert,
        group_count,
        group_token,
        group_route,
        static_cast<half*>(gate_up_buf.data_ptr()),
        static_cast<float*>(gate_up_partials.data_ptr()),
        N13,
        H,
        num_routes);
  } else {
    LaunchKernel(dim3(N13 / 128u, max_groups, s13_splits), 128, dev)(
        fp8_moe_wmma::moe_w13_wmma<2>,
        static_cast<const half*>(x.data_ptr()),
        static_cast<const uint32_t*>(w13.data_ptr()),
        static_cast<const half*>(s13.data_ptr()),
        num_groups,
        group_expert,
        group_count,
        group_token,
        group_route,
        static_cast<half*>(gate_up_buf.data_ptr()),
        static_cast<float*>(gate_up_partials.data_ptr()),
        N13,
        H,
        num_routes);
  }

  // 3. SiLU * up (+ optional split-K reduce and SwiGLU clamp).
  LaunchKernel(dim3((I + 127u) / 128u, num_routes), 128, dev)(
      fp8_moe_wmma::moe_silu_mul,
      static_cast<const half*>(gate_up_buf.data_ptr()),
      static_cast<const float*>(gate_up_partials.data_ptr()),
      static_cast<const int32_t*>(topk_ids.data_ptr()),
      static_cast<half*>(act_buf.data_ptr()),
      I,
      num_routes,
      E,
      s13_splits,
      static_cast<float>(clamp_limit));

  // 4. Grouped W2 WMMA GEMM + fused router-weighted atomicAdd combine.
  if (H % 256u == 0u) {
    LaunchKernel(dim3(H / 256u, max_groups), 128, dev)(
        fp8_moe_wmma::moe_w2_wmma_combine<4>,
        static_cast<const half*>(act_buf.data_ptr()),
        static_cast<const uint32_t*>(w2.data_ptr()),
        static_cast<const half*>(s2.data_ptr()),
        num_groups,
        group_expert,
        group_count,
        group_token,
        group_route,
        group_weight,
        static_cast<float*>(out_fp32.data_ptr()),
        H,
        I);
  } else {
    LaunchKernel(dim3(H / 128u, max_groups), 128, dev)(
        fp8_moe_wmma::moe_w2_wmma_combine<2>,
        static_cast<const half*>(act_buf.data_ptr()),
        static_cast<const uint32_t*>(w2.data_ptr()),
        static_cast<const half*>(s2.data_ptr()),
        num_groups,
        group_expert,
        group_count,
        group_token,
        group_route,
        group_weight,
        static_cast<float*>(out_fp32.data_ptr()),
        H,
        I);
  }

  // 5. Finalize routed_scale and cast FP32 -> FP16.
  const uint32_t total_elems = R * H;
  LaunchKernel(dim3((total_elems + 511u) / 512u), 128, dev)(
      fp8_moe_wmma::moe_finalize_cast,
      static_cast<const float*>(out_fp32.data_ptr()),
      static_cast<half*>(output.data_ptr()),
      total_elems,
      static_cast<float>(routed_scale));
}

}  // namespace sglang

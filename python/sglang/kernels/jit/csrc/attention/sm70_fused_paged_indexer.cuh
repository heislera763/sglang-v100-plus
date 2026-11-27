#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_fp16.h>
#include <mma.h>

namespace sglang {

static_assert(SGL_CUDA_ARCH == 700, "SM70 fused paged indexer requires SM70");

namespace fused_paged_indexer {

using namespace nvcuda;

constexpr int BLOCK_THREADS = 128;
constexpr int NUM_WARPS = 4;
constexpr int BN = 64;
constexpr int DIM = 128;
constexpr int SMEM_STRIDE = 136;  // 128 + 8 half padding for conflict-free WMMA loads
constexpr int ACC_STRIDE = 20;    // 16 + 4 float padding (16B aligned, avoids 2-way bank conflicts)

/// Exact branchless E4M3FN byte -> IEEE FP16 raw bits using Volta single-cycle PRMT.
/// Every finite E4M3FN value (including subnormals 1..7 * 2^-9 and -0.0) is exact in FP16.
__device__ __forceinline__ uint16_t e4m3_to_fp16_bits(uint32_t b) {
  const uint32_t sign = (b & 0x80u) << 8;
  const uint32_t abs_b = b & 0x7Fu;
  const uint32_t sub = (__byte_perm(0x1E1C1800u, 0x23222120u, abs_b) & 0xFFu) << 8;
  const uint32_t norm = (abs_b == 127u) ? 0x7E00u : ((abs_b + 0x40u) << 7);
  const uint32_t mag = (abs_b >= 8u) ? norm : sub;
  return static_cast<uint16_t>(sign | mag);
}

__device__ __forceinline__ uint64_t decode_4x_e4m3_to_fp16x4(uint32_t packed) {
  const uint64_t h0 = e4m3_to_fp16_bits(packed & 0xFFu);
  const uint64_t h1 = e4m3_to_fp16_bits((packed >> 8) & 0xFFu);
  const uint64_t h2 = e4m3_to_fp16_bits((packed >> 16) & 0xFFu);
  const uint64_t h3 = e4m3_to_fp16_bits((packed >> 24) & 0xFFu);
  return h0 | (h1 << 16) | (h2 << 32) | (h3 << 48);
}

/// Fused single-pass paged E4M3 unpack + Volta WMMA (m16n16k16) shared-key index scoring.
/// Grid: (ceil_div(width, 64), ceil_div(rows, rows_per_block)), Block: 128 threads (4 warps).
/// Each warp caches its 16-key WMMA matrix_b fragments (8 x m16n16k16) in registers so keys
/// are unpacked and loaded from shared memory ONCE across all query rows and head groups;
/// the freed key tile overlays a 64-head-slice query staging buffer (4 rows @ H=16, 2 @ H=32,
/// 1 @ H=64), keeping total shared memory ~23.5 KB for 4 CTAs/SM occupancy on Volta.
template <int HEADS, bool Q_IS_FP8>
__global__ void __launch_bounds__(BLOCK_THREADS, 4) fused_paged_indexer_kernel(
    const uint8_t* __restrict__ q_ptr,      // [rows, HEADS, 128] (fp8 uint8 or fp16)
    const uint8_t* __restrict__ cache_ptr,  // [num_pages, page_stride] uint8
    const float* __restrict__ weights_ptr,  // [rows, HEADS] fp32
    const int32_t* __restrict__ lengths_ptr,// [rows] int32
    const int32_t* __restrict__ table_ptr,  // [num_table_pages] int32
    float* __restrict__ out_ptr,            // [rows, width] fp32
    int64_t page_stride,
    int32_t rows,
    int32_t width,
    int32_t rows_per_block,
    int32_t cache_page,
    int32_t table_page,
    int32_t table_len,
    int32_t key_stride,
    int32_t cache_page_shift,
    int32_t table_page_shift) {
  static_assert(HEADS == 16 || HEADS == 32 || HEADS == 64, "HEADS must be 16, 32, or 64");
  constexpr int HG_PER_ROW = HEADS / 16;
  constexpr int ROWS_PER_QBUF = 4 / HG_PER_ROW;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;

  const int32_t tile_start = static_cast<int32_t>(blockIdx.x) * BN;
  const int32_t first_row = static_cast<int32_t>(blockIdx.y) * rows_per_block;
  const int32_t end_row = min(first_row + rows_per_block, rows);

  // Compute maximum valid causal length across rows owned by this CTA.
  int32_t longest = 0;
  for (int32_t r = first_row; r < end_row; ++r) {
    int32_t lr = lengths_ptr[r];
    if (lr > width) lr = width;
    if (lr > longest) longest = lr;
  }

  // Fast causal early exit: skip loading any keys for completely future tiles.
  if (tile_start >= longest) {
    for (int32_t r = first_row; r < end_row; ++r) {
      float* out_row = out_ptr + static_cast<int64_t>(r) * width + tile_start;
      if (tid < BN && tile_start + static_cast<int32_t>(tid) < width) {
        out_row[tid] = -INFINITY;
      }
    }
    return;
  }

  union SharedTile {
    alignas(16) half k[BN][SMEM_STRIDE];
    alignas(16) half q[4][16][SMEM_STRIDE];
  };
  __shared__ SharedTile smem;
  __shared__ const uint8_t* s_kptr[BN];
  __shared__ float s_scale[BN];
  __shared__ float s_w[4][16];
  __shared__ alignas(16) float s_acc[NUM_WARPS][16][ACC_STRIDE];

  // Step 1a: Resolve all 64 key pointers and scales in parallel (1 thread per key).
  const int64_t scale_byte_off = static_cast<int64_t>(cache_page) * DIM;
  if (tid < BN) {
    const int32_t pos = tile_start + static_cast<int32_t>(tid);
    const uint8_t* kp = nullptr;
    float sc = 0.0f;
    if (pos < longest) {
      const uint32_t token = static_cast<uint32_t>(pos) * static_cast<uint32_t>(key_stride);
      uint32_t t_page, t_off;
      if (table_page_shift >= 0) {
        t_page = token >> table_page_shift;
        t_off = token & (static_cast<uint32_t>(table_page) - 1u);
      } else {
        t_page = token / static_cast<uint32_t>(table_page);
        t_off = token - t_page * static_cast<uint32_t>(table_page);
      }
      const int32_t phys_page =
          (t_page < static_cast<uint32_t>(table_len)) ? table_ptr[t_page] : -1;
      if (phys_page >= 0) {
        const uint32_t slot = static_cast<uint32_t>(phys_page) * static_cast<uint32_t>(table_page) + t_off;
        uint32_t c_page, c_off;
        if (cache_page_shift >= 0) {
          c_page = slot >> cache_page_shift;
          c_off = slot & (static_cast<uint32_t>(cache_page) - 1u);
        } else {
          c_page = slot / static_cast<uint32_t>(cache_page);
          c_off = slot - c_page * static_cast<uint32_t>(cache_page);
        }
        const uint8_t* page_base = cache_ptr + static_cast<int64_t>(c_page) * page_stride;
        kp = page_base + static_cast<int64_t>(c_off) * DIM;
        sc = reinterpret_cast<const float*>(page_base + scale_byte_off)[c_off];
      }
    }
    s_kptr[tid] = kp;
    s_scale[tid] = sc;
  }
  __syncthreads();

  // Step 1b: Cooperatively load & decode 64 paged E4M3 keys ONCE into smem.k[64][136].
  // Issue 4 independent 128B warp-coalesced loads in flight to hide HBM latency before decoding.
  const int32_t warp_k_base = static_cast<int32_t>(warp_id) * 16;
#pragma unroll
  for (int j0 = 0; j0 < 16; j0 += 4) {
    const uint8_t* kp0 = s_kptr[warp_k_base + j0 + 0];
    const uint8_t* kp1 = s_kptr[warp_k_base + j0 + 1];
    const uint8_t* kp2 = s_kptr[warp_k_base + j0 + 2];
    const uint8_t* kp3 = s_kptr[warp_k_base + j0 + 3];
    const uint32_t w0 = kp0 ? reinterpret_cast<const uint32_t*>(kp0)[lane] : 0u;
    const uint32_t w1 = kp1 ? reinterpret_cast<const uint32_t*>(kp1)[lane] : 0u;
    const uint32_t w2 = kp2 ? reinterpret_cast<const uint32_t*>(kp2)[lane] : 0u;
    const uint32_t w3 = kp3 ? reinterpret_cast<const uint32_t*>(kp3)[lane] : 0u;
    reinterpret_cast<uint64_t*>(&smem.k[warp_k_base + j0 + 0][0])[lane] = decode_4x_e4m3_to_fp16x4(w0);
    reinterpret_cast<uint64_t*>(&smem.k[warp_k_base + j0 + 1][0])[lane] = decode_4x_e4m3_to_fp16x4(w1);
    reinterpret_cast<uint64_t*>(&smem.k[warp_k_base + j0 + 2][0])[lane] = decode_4x_e4m3_to_fp16x4(w2);
    reinterpret_cast<uint64_t*>(&smem.k[warp_k_base + j0 + 3][0])[lane] = decode_4x_e4m3_to_fp16x4(w3);
  }
  __syncwarp();

  // Step 1c: Each warp caches its own 16-key WMMA B-fragments in registers!
  // After __syncthreads(), smem.k is no longer needed and overlays smem.q.
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> frag_b[8];
#pragma unroll
  for (int k_idx = 0; k_idx < 8; ++k_idx) {
    wmma::load_matrix_sync(frag_b[k_idx], &smem.k[warp_k_base][k_idx * 16], SMEM_STRIDE);
  }
  const uint32_t col_in_warp = lane & 15u;
  const uint32_t half_h = lane >> 4;  // 0 -> heads 0..7, 1 -> heads 8..15
  const float my_scale = s_scale[warp_k_base + static_cast<int32_t>(col_in_warp)];
  __syncthreads();

  // Step 2: Score query rows in batches of ROWS_PER_QBUF (4 @ H=16, 2 @ H=32, 1 @ H=64).
  for (int32_t rb = first_row; rb < end_row; rb += ROWS_PER_QBUF) {
    const int32_t chunk = min(ROWS_PER_QBUF, end_row - rb);

    // Load all active rows in this chunk into smem.q[0..chunk*HG_PER_ROW-1].
    // Each warp loads 4 heads per 16-head slice (all 4 warps fill 16 heads cooperatively).
    for (int32_t ci = 0; ci < chunk; ++ci) {
      const int32_t r = rb + ci;
      int32_t len_r = lengths_ptr[r];
      if (len_r > width) len_r = width;
      if (tile_start >= len_r) {
        continue;
      }
#pragma unroll
      for (int hg_i = 0; hg_i < HG_PER_ROW; ++hg_i) {
        const int slice_id = ci * HG_PER_ROW + hg_i;
        const int h_base = hg_i * 16 + static_cast<int>(warp_id) * 4;
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
          const int h_local = static_cast<int>(warp_id) * 4 + hi;
          const int64_t q_row_idx = static_cast<int64_t>(r) * HEADS + (h_base + hi);
          if constexpr (Q_IS_FP8) {
            const uint32_t qword = reinterpret_cast<const uint32_t*>(q_ptr + q_row_idx * DIM)[lane];
            reinterpret_cast<uint64_t*>(&smem.q[slice_id][h_local][0])[lane] = decode_4x_e4m3_to_fp16x4(qword);
          } else {
            const uint64_t qh4 = reinterpret_cast<const uint64_t*>(
                reinterpret_cast<const half*>(q_ptr) + q_row_idx * DIM)[lane];
            reinterpret_cast<uint64_t*>(&smem.q[slice_id][h_local][0])[lane] = qh4;
          }
        }
        if (tid < 16u) {
          s_w[slice_id][tid] = weights_ptr[static_cast<int64_t>(r) * HEADS + hg_i * 16 + static_cast<int>(tid)];
        }
      }
    }
    __syncthreads();

    // Compute and write out all rows in this chunk back-to-back with zero extra barriers!
    for (int32_t ci = 0; ci < chunk; ++ci) {
      const int32_t r = rb + ci;
      int32_t len_r = lengths_ptr[r];
      if (len_r > width) len_r = width;
      if (len_r < 0) len_r = 0;

      float* out_row = out_ptr + static_cast<int64_t>(r) * width;
      if (tile_start >= len_r) {
        if (lane < 16u) {
          const int32_t out_col = tile_start + warp_k_base + static_cast<int32_t>(lane);
          if (out_col < width) {
            out_row[out_col] = -INFINITY;
          }
        }
        continue;
      }

      float total_score = 0.0f;
#pragma unroll
      for (int hg_i = 0; hg_i < HG_PER_ROW; ++hg_i) {
        const int slice_id = ci * HG_PER_ROW + hg_i;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
        wmma::fill_fragment(frag_c, 0.0f);

#pragma unroll
        for (int k_idx = 0; k_idx < 8; ++k_idx) {
          wmma::load_matrix_sync(frag_a, &smem.q[slice_id][0][k_idx * 16], SMEM_STRIDE);
          wmma::mma_sync(frag_c, frag_a, frag_b[k_idx], frag_c);
        }
        wmma::store_matrix_sync(&s_acc[warp_id][0][0], frag_c, ACC_STRIDE, wmma::mem_row_major);
        __syncwarp();

        // Per-warp ReLU * weight reduction across the 16 heads (2 lanes per key column).
        // Use IEEE non-fused mul/add to match TileLang's --fmad=false precision contract.
        float part = 0.0f;
        const int h_start = static_cast<int>(half_h) * 8;
#pragma unroll
        for (int hi = 0; hi < 8; ++hi) {
          const float d = s_acc[warp_id][h_start + hi][col_in_warp];
          if (d > 0.0f) {
            part = __fadd_rn(part, __fmul_rn(d, s_w[slice_id][h_start + hi]));
          }
        }
        part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, 16));
        total_score = __fadd_rn(total_score, part);
      }

      if (lane < 16u) {
        const int32_t out_col = tile_start + warp_k_base + static_cast<int32_t>(lane);
        if (out_col < width) {
          out_row[out_col] = (out_col < len_r) ? (total_score * my_scale) : -INFINITY;
        }
      }
    }

    if (rb + ROWS_PER_QBUF < end_row) {
      __syncthreads();
    }
  }
}

}  // namespace fused_paged_indexer

inline void sm70_fused_paged_indexer_run(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView cache_u8,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView lengths,
    tvm::ffi::TensorView table,
    tvm::ffi::TensorView out,
    int64_t page_stride,
    int64_t rows_per_block,
    int64_t cache_page,
    int64_t table_page,
    int64_t key_stride,
    int64_t q_is_fp8) {
  using namespace host;
  using namespace fused_paged_indexer;

  const int32_t rows = static_cast<int32_t>(q.size(0));
  const int32_t heads = static_cast<int32_t>(q.size(1));
  const int32_t width = static_cast<int32_t>(out.size(1));
  const int32_t rpb = static_cast<int32_t>(rows_per_block);
  const int32_t table_len = static_cast<int32_t>(table.size(0));
  if (rows <= 0 || width <= 0) {
    return;
  }

  const DLDevice dev = q.device();
  const dim3 grid(
      static_cast<uint32_t>((width + BN - 1) / BN),
      static_cast<uint32_t>((rows + rpb - 1) / rpb));
  const int32_t cp = static_cast<int32_t>(cache_page);
  const int32_t tp = static_cast<int32_t>(table_page);
  const int32_t cp_shift = (cp > 0 && (cp & (cp - 1)) == 0) ? __builtin_ctz(cp) : -1;
  const int32_t tp_shift = (tp > 0 && (tp & (tp - 1)) == 0) ? __builtin_ctz(tp) : -1;

#define LAUNCH_FUSED_INDEXER(H_VAL, FP8_BOOL)                                        \
  LaunchKernel(grid, BLOCK_THREADS, dev)(                                            \
      fused_paged_indexer_kernel<H_VAL, FP8_BOOL>,                                   \
      static_cast<const uint8_t*>(q.data_ptr()),                                     \
      static_cast<const uint8_t*>(cache_u8.data_ptr()),                              \
      static_cast<const float*>(weights.data_ptr()),                                 \
      static_cast<const int32_t*>(lengths.data_ptr()),                               \
      static_cast<const int32_t*>(table.data_ptr()),                                 \
      static_cast<float*>(out.data_ptr()),                                           \
      page_stride,                                                                   \
      rows,                                                                          \
      width,                                                                         \
      rpb,                                                                           \
      cp,                                                                            \
      tp,                                                                            \
      table_len,                                                                     \
      static_cast<int32_t>(key_stride),                                              \
      cp_shift,                                                                      \
      tp_shift)

  if (q_is_fp8) {
    if (heads == 16) {
      LAUNCH_FUSED_INDEXER(16, true);
    } else if (heads == 32) {
      LAUNCH_FUSED_INDEXER(32, true);
    } else if (heads == 64) {
      LAUNCH_FUSED_INDEXER(64, true);
    } else {
      CHECK_HOST(false);
    }
  } else {
    if (heads == 16) {
      LAUNCH_FUSED_INDEXER(16, false);
    } else if (heads == 32) {
      LAUNCH_FUSED_INDEXER(32, false);
    } else if (heads == 64) {
      LAUNCH_FUSED_INDEXER(64, false);
    } else {
      CHECK_HOST(false);
    }
  }
#undef LAUNCH_FUSED_INDEXER
}

}  // namespace sglang

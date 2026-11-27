#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <math.h>

namespace sglang {

static_assert(SGL_CUDA_ARCH == 700, "SM70 DFlash chain sampler requires SM70");

namespace dflash_chain_sample {

constexpr int CHUNKS = 32;
constexpr int BLOCK_THREADS = 256;
constexpr int NUM_WARPS = BLOCK_THREADS / 32;
constexpr int MAX_WIDTH = 16;

__device__ __forceinline__ void merge_online(float& m1, float& s1, float m2, float s2) {
  if (s2 <= 0.0f) {
    return;
  }
  if (s1 <= 0.0f) {
    m1 = m2;
    s1 = s2;
    return;
  }
  const float mn = fmaxf(m1, m2);
  s1 = s1 * expf(m1 - mn) + s2 * expf(m2 - mn);
  m1 = mn;
}

/// Stage 1: Multi-SM single-pass online softmax reduction over CHUNKS=32 vocab slices per row.
/// Grid: (CHUNKS, bs * width), Block: 256 threads.
/// Reads logits[bs * width, vocab] exactly once at full HBM2 bandwidth with zero [width, vocab] scratch.
__global__ void __launch_bounds__(BLOCK_THREADS) chain_sample_stage1(
    const float* __restrict__ logits,
    const float* __restrict__ temperatures,
    float* __restrict__ chunk_max,
    float* __restrict__ chunk_sum,
    uint32_t width,
    uint32_t vocab,
    uint32_t chunk_len) {
  const uint32_t c = blockIdx.x;
  const uint32_t row = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;

  const uint32_t b = row / width;
  const float temp = temperatures[b];

  const uint32_t c_start = c * chunk_len;
  const uint32_t c_end = min(c_start + chunk_len, vocab);

  float m = -INFINITY;
  float s = 0.0f;

  if (c_start < c_end) {
    const float* row_ptr = logits + static_cast<uint64_t>(row) * vocab;
    const float* chunk_ptr = row_ptr + c_start;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(chunk_ptr) & 15u) == 0u;
    uint32_t scalar_start = c_start;
    if (aligned16) {
      const uint32_t vec_end = c_start + ((c_end - c_start) & ~3u);
      const float4* ptr4 = reinterpret_cast<const float4*>(chunk_ptr);
      const uint32_t n_vec = (vec_end - c_start) >> 2;
      for (uint32_t i = tid; i < n_vec; i += BLOCK_THREADS) {
        const float4 v = ptr4[i];
        const float xs[4] = {v.x / temp, v.y / temp, v.z / temp, v.w / temp};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float x = xs[k];
          if (x > m) {
            s = (m == -INFINITY) ? 1.0f : (s * expf(m - x) + 1.0f);
            m = x;
          } else if (x > -INFINITY) {
            s += expf(x - m);
          }
        }
      }
      scalar_start = vec_end;
    }
    for (uint32_t idx = scalar_start + tid; idx < c_end; idx += BLOCK_THREADS) {
      const float x = row_ptr[idx] / temp;
      if (x > m) {
        s = (m == -INFINITY) ? 1.0f : (s * expf(m - x) + 1.0f);
        m = x;
      } else if (x > -INFINITY) {
        s += expf(x - m);
      }
    }
  }

  // Warp reduction
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float om = __shfl_down_sync(0xffffffffu, m, off);
    const float os = __shfl_down_sync(0xffffffffu, s, off);
    merge_online(m, s, om, os);
  }

  __shared__ float s_m[NUM_WARPS];
  __shared__ float s_s[NUM_WARPS];
  if (lane == 0u) {
    s_m[warp_id] = m;
    s_s[warp_id] = s;
  }
  __syncthreads();

  if (warp_id == 0u) {
    float wm = (lane < NUM_WARPS) ? s_m[lane] : -INFINITY;
    float ws = (lane < NUM_WARPS) ? s_s[lane] : 0.0f;
#pragma unroll
    for (int off = NUM_WARPS / 2; off > 0; off >>= 1) {
      const float om = __shfl_down_sync(0xffffffffu, wm, off);
      const float os = __shfl_down_sync(0xffffffffu, ws, off);
      merge_online(wm, ws, om, os);
    }
    if (lane == 0u) {
      chunk_max[row * CHUNKS + c] = wm;
      chunk_sum[row * CHUNKS + c] = ws;
    }
  }
}

/// Stage 2: Combine CHUNKS per row, run exact linear-chain target-only acceptance,
/// recompute rejected chunk mass without subtraction cancellation, and inverse-CDF sample
/// from ONLY the single winning vocab chunk (~3776 elements for vocab=120832).
/// Grid: (bs,), Block: 256 threads.
__global__ void __launch_bounds__(BLOCK_THREADS) chain_sample_stage2(
    const float* __restrict__ logits,
    const int64_t* __restrict__ candidates,
    const float* __restrict__ temperatures,
    const float* __restrict__ coins,
    const float* __restrict__ coin_final,
    const float* __restrict__ chunk_max,
    const float* __restrict__ chunk_sum,
    int64_t* __restrict__ out_packed,  // [bs, 2] = (num_correct_drafts, bonus_token)
    uint32_t width,
    uint32_t vocab,
    uint32_t chunk_len,
    float threshold_single,
    float threshold_acc) {
  const uint32_t b = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const float temp = temperatures[b];

  __shared__ float s_row_max[MAX_WIDTH];
  __shared__ float s_row_sum[MAX_WIDTH];
  __shared__ float s_chunk_w[MAX_WIDTH][CHUNKS];
  __shared__ int s_num_accepted;
  __shared__ int s_rejected_tok;
  __shared__ int s_win_chunk;
  __shared__ float s_u_local;
  __shared__ float s_warp_sums[NUM_WARPS];
  __shared__ int s_found_tid;
  __shared__ int s_last_valid_warp[NUM_WARPS];

  // Combine 32 chunks for every row r in [0, width) in parallel across warps.
  for (uint32_t r = warp_id; r < width; r += NUM_WARPS) {
    const uint32_t row = b * width + r;
    const float cm = chunk_max[row * CHUNKS + lane];
    const float cs = chunk_sum[row * CHUNKS + lane];

    // Warp all-reduce max
    float rm = (cs > 0.0f) ? cm : -INFINITY;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, off));
    }

    const float w = (cs > 0.0f && rm > -INFINITY) ? (cs * expf(cm - rm)) : 0.0f;
    s_chunk_w[r][lane] = w;

    // Warp all-reduce sum
    float rs = w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      rs += __shfl_xor_sync(0xffffffffu, rs, off);
    }
    if (lane == 0u) {
      s_row_max[r] = rm;
      s_row_sum[r] = rs;
    }
  }
  __syncthreads();

  // Exact linear-chain target-only acceptance (matching TreeSpeculativeSamplingTargetOnly).
  if (tid == 0u) {
    int num_accepted = 0;
    int rejected_tok = -1;
    for (uint32_t step = 0; step + 1u < width; ++step) {
      const int64_t cand = candidates[b * width + step + 1u];
      const uint32_t row = b * width + step;
      const float rmax = s_row_max[step];
      const float rsum = s_row_sum[step];
      float p_cand = 0.0f;
      if (cand >= 0 && cand < static_cast<int64_t>(vocab) && rsum > 0.0f && rmax > -INFINITY) {
        const float x = logits[static_cast<uint64_t>(row) * vocab + cand] / temp;
        if (x > -INFINITY) {
          p_cand = expf(x - rmax) / rsum;
        }
      }
      const float coin = coins[b * width + step];
      if (p_cand > 0.0f && (coin < p_cand / threshold_acc || p_cand >= threshold_single)) {
        ++num_accepted;
      } else {
        rejected_tok = static_cast<int>(cand);
        break;
      }
    }
    s_num_accepted = num_accepted;
    s_rejected_tok = rejected_tok;
  }
  __syncthreads();

  const uint32_t k = static_cast<uint32_t>(s_num_accepted);
  const int rejected_tok = s_rejected_tok;
  const uint32_t target_row = b * width + k;
  const float rmax = s_row_max[k];
  const float* row_ptr = logits + static_cast<uint64_t>(target_row) * vocab;

  // Recompute the rejected token's chunk weight directly (skipping rejected_tok)
  // to avoid any floating-point cancellation when p(rejected_tok) ~= 1.
  if (rejected_tok >= 0 && rejected_tok < static_cast<int>(vocab) && rmax > -INFINITY) {
    const uint32_t c_rej = static_cast<uint32_t>(rejected_tok) / chunk_len;
    const uint32_t c_start = c_rej * chunk_len;
    const uint32_t c_end = min(c_start + chunk_len, vocab);
    float acc = 0.0f;
    for (uint32_t idx = c_start + tid; idx < c_end; idx += BLOCK_THREADS) {
      if (static_cast<int>(idx) != rejected_tok) {
        const float x = row_ptr[idx] / temp;
        if (x > -INFINITY) {
          acc += expf(x - rmax);
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0u) {
      s_warp_sums[warp_id] = acc;
    }
    __syncthreads();
    if (warp_id == 0u) {
      float ws = (lane < NUM_WARPS) ? s_warp_sums[lane] : 0.0f;
#pragma unroll
      for (int off = NUM_WARPS / 2; off > 0; off >>= 1) {
        ws += __shfl_down_sync(0xffffffffu, ws, off);
      }
      if (lane == 0u) {
        s_chunk_w[k][c_rej] = ws;
      }
    }
    __syncthreads();
  }

  // Select winning chunk c* from the 32 chunk weights.
  if (warp_id == 0u) {
    const float w = s_chunk_w[k][lane];
    float inc = w;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float prev = __shfl_up_sync(0xffffffffu, inc, off);
      if (lane >= static_cast<uint32_t>(off)) {
        inc += prev;
      }
    }
    const float total_w = __shfl_sync(0xffffffffu, inc, 31);
    const float u = coin_final[b] * total_w;
    const float excl = inc - w;
    const uint32_t nz_mask = __ballot_sync(0xffffffffu, w > 0.0f);
    const uint32_t gt_mask = __ballot_sync(0xffffffffu, (w > 0.0f) && (inc > u));
    if (lane == 0u) {
      int win = -1;
      if (gt_mask != 0u) {
        win = __ffs(static_cast<int>(gt_mask)) - 1;
      } else if (nz_mask != 0u) {
        win = 31 - __clz(static_cast<int>(nz_mask));
      }
      s_win_chunk = win;
    }
    __syncwarp();
    if (s_win_chunk >= 0 && static_cast<int>(lane) == s_win_chunk) {
      s_u_local = fmaxf(u - excl, 0.0f);
    }
  }
  __syncthreads();

  const int win_chunk = s_win_chunk;
  if (win_chunk < 0) {
    if (tid == 0u) {
      out_packed[b * 2u + 0u] = static_cast<int64_t>(k);
      out_packed[b * 2u + 1u] = static_cast<int64_t>(vocab - 1u);
    }
    return;
  }

  // Cooperatively scan ONLY the winning chunk [c_start, c_end) in 256-wide tiles.
  const uint32_t c_start = static_cast<uint32_t>(win_chunk) * chunk_len;
  const uint32_t c_end = min(c_start + chunk_len, vocab);
  const float u_local = s_u_local;

  float running = 0.0f;
  int last_valid_global = -1;
  int sampled_id = -1;

  for (uint32_t base = c_start; base < c_end; base += BLOCK_THREADS) {
    const uint32_t idx = base + tid;
    float w = 0.0f;
    if (idx < c_end && static_cast<int>(idx) != rejected_tok && rmax > -INFINITY) {
      const float x = row_ptr[idx] / temp;
      if (x > -INFINITY) {
        w = expf(x - rmax);
      }
    }
    const bool valid = (w > 0.0f);

    // Track highest valid index in this tile
    const uint32_t vmask = __ballot_sync(0xffffffffu, valid);
    if (lane == 0u) {
      s_last_valid_warp[warp_id] = (vmask != 0u) ? static_cast<int>(base + warp_id * 32u + (31 - __clz(static_cast<int>(vmask)))) : -1;
    }

    // Inclusive warp scan
    float w_inc = w;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float prev = __shfl_up_sync(0xffffffffu, w_inc, off);
      if (lane >= static_cast<uint32_t>(off)) {
        w_inc += prev;
      }
    }
    if (lane == 31u) {
      s_warp_sums[warp_id] = w_inc;
    }
    if (tid == 0u) {
      s_found_tid = BLOCK_THREADS;
    }
    __syncthreads();

    // Scan the NUM_WARPS=8 warp sums in warp 0
    if (warp_id == 0u) {
      float ws = (lane < NUM_WARPS) ? s_warp_sums[lane] : 0.0f;
#pragma unroll
      for (int off = 1; off < NUM_WARPS; off <<= 1) {
        const float prev = __shfl_up_sync(0xffffffffu, ws, off);
        if (lane >= static_cast<uint32_t>(off)) {
          ws += prev;
        }
      }
      if (lane < NUM_WARPS) {
        s_warp_sums[lane] = ws;
      }
    }
    __syncthreads();

    const float warp_base = (warp_id > 0u) ? s_warp_sums[warp_id - 1u] : 0.0f;
    const float tile_total = s_warp_sums[NUM_WARPS - 1u];
    const float elem_inc = running + warp_base + w_inc;

    if (valid && elem_inc > u_local) {
      atomicMin(&s_found_tid, static_cast<int>(tid));
    }
    __syncthreads();

    if (tid == 0u) {
      for (int wi = NUM_WARPS - 1; wi >= 0; --wi) {
        if (s_last_valid_warp[wi] >= 0) {
          last_valid_global = s_last_valid_warp[wi];
          break;
        }
      }
    }

    if (s_found_tid < BLOCK_THREADS) {
      sampled_id = static_cast<int>(base) + s_found_tid;
      break;
    }
    running += tile_total;
  }

  if (tid == 0u) {
    if (sampled_id < 0) {
      sampled_id = (last_valid_global >= 0) ? last_valid_global : static_cast<int>(vocab - 1u);
    }
    out_packed[b * 2u + 0u] = static_cast<int64_t>(k);
    out_packed[b * 2u + 1u] = static_cast<int64_t>(sampled_id);
  }
}

/// Fused single-CTA commit + wire-pack kernel for DFLY bs=1..4 verify accept.
/// Replaces commit_accept (5 kernels) + new_seq_lens + source_rows + SHM wire pack (1 kernel).
__global__ void __launch_bounds__(32) dflash_commit_pack_kernel(
    const int64_t* __restrict__ candidates,   // [bs, width]
    const int64_t* __restrict__ packed_accept, // [bs, 2] = (num_correct, bonus)
    const int64_t* __restrict__ prefix_lens_i64,
    const int32_t* __restrict__ prefix_lens_i32,
    int64_t* __restrict__ out_tokens,         // [bs, width]
    int32_t* __restrict__ commit_lens,        // [bs]
    int64_t* __restrict__ new_seq_lens_i64,
    int32_t* __restrict__ new_seq_lens_i32,
    int64_t* __restrict__ source_rows,        // [bs]
    int64_t* __restrict__ wire_pack,          // optional [width + 3] for bs==1
    uint32_t bs,
    uint32_t width,
    int prefix_is_i64) {
  const uint32_t tid = threadIdx.x;
  for (uint32_t b = blockIdx.x; b < bs; b += gridDim.x) {
    const int64_t num_correct = packed_accept[b * 2u + 0u];
    const int64_t bonus = packed_accept[b * 2u + 1u];
    const int64_t commit = num_correct + 1;
    const int64_t prefix = prefix_is_i64 ? prefix_lens_i64[b] : static_cast<int64_t>(prefix_lens_i32[b]);
    const int64_t new_len = prefix + commit;

    if (tid < width) {
      int64_t tok;
      if (static_cast<int64_t>(tid) == num_correct) {
        tok = bonus;
      } else if (tid + 1u < width) {
        tok = candidates[b * width + tid + 1u];
      } else {
        tok = 0;
      }
      out_tokens[b * width + tid] = tok;
      if (wire_pack != nullptr && b == 0u) {
        wire_pack[tid] = tok;
      }
    }
    if (tid == 0u) {
      commit_lens[b] = static_cast<int32_t>(commit);
      if (prefix_is_i64) {
        new_seq_lens_i64[b] = new_len;
      } else {
        new_seq_lens_i32[b] = static_cast<int32_t>(new_len);
      }
      source_rows[b] = static_cast<int64_t>(b * width) + num_correct;
      if (wire_pack != nullptr && b == 0u) {
        wire_pack[width + 0u] = commit;
        wire_pack[width + 1u] = new_len;
        wire_pack[width + 2u] = bonus;
      }
    }
  }
}

}  // namespace dflash_chain_sample

inline void sm70_dflash_chain_sample_run(
    tvm::ffi::TensorView logits,
    tvm::ffi::TensorView candidates,
    tvm::ffi::TensorView temperatures,
    tvm::ffi::TensorView coins,
    tvm::ffi::TensorView coin_final,
    tvm::ffi::TensorView chunk_max,
    tvm::ffi::TensorView chunk_sum,
    tvm::ffi::TensorView out_packed,
    double threshold_single,
    double threshold_acc) {
  using namespace host;
  using namespace dflash_chain_sample;
  const uint32_t bs = static_cast<uint32_t>(candidates.size(0));
  const uint32_t width = static_cast<uint32_t>(candidates.size(1));
  const uint32_t vocab = static_cast<uint32_t>(logits.size(1));
  const uint32_t chunk_len = (((vocab + CHUNKS - 1u) / CHUNKS) + 3u) & ~3u;
  const DLDevice dev = logits.device();

  dim3 grid1(CHUNKS, bs * width);
  LaunchKernel(grid1, BLOCK_THREADS, dev)(
      chain_sample_stage1,
      static_cast<const float*>(logits.data_ptr()),
      static_cast<const float*>(temperatures.data_ptr()),
      static_cast<float*>(chunk_max.data_ptr()),
      static_cast<float*>(chunk_sum.data_ptr()),
      width,
      vocab,
      chunk_len);

  LaunchKernel(dim3(bs), BLOCK_THREADS, dev)(
      chain_sample_stage2,
      static_cast<const float*>(logits.data_ptr()),
      static_cast<const int64_t*>(candidates.data_ptr()),
      static_cast<const float*>(temperatures.data_ptr()),
      static_cast<const float*>(coins.data_ptr()),
      static_cast<const float*>(coin_final.data_ptr()),
      static_cast<const float*>(chunk_max.data_ptr()),
      static_cast<const float*>(chunk_sum.data_ptr()),
      static_cast<int64_t*>(out_packed.data_ptr()),
      width,
      vocab,
      chunk_len,
      static_cast<float>(threshold_single),
      static_cast<float>(threshold_acc));
}

inline void sm70_dflash_commit_pack_run(
    tvm::ffi::TensorView candidates,
    tvm::ffi::TensorView packed_accept,
    tvm::ffi::TensorView prefix_lens,
    tvm::ffi::TensorView out_tokens,
    tvm::ffi::TensorView commit_lens,
    tvm::ffi::TensorView new_seq_lens,
    tvm::ffi::TensorView source_rows,
    tvm::ffi::TensorView wire_pack,
    int64_t write_wire_pack) {
  using namespace host;
  using namespace dflash_chain_sample;
  const uint32_t bs = static_cast<uint32_t>(candidates.size(0));
  const uint32_t width = static_cast<uint32_t>(candidates.size(1));
  const int prefix_is_i64 = (prefix_lens.dtype().bits == 64) ? 1 : 0;
  const DLDevice dev = candidates.device();

  LaunchKernel(dim3(bs), 32, dev)(
      dflash_commit_pack_kernel,
      static_cast<const int64_t*>(candidates.data_ptr()),
      static_cast<const int64_t*>(packed_accept.data_ptr()),
      prefix_is_i64 ? static_cast<const int64_t*>(prefix_lens.data_ptr()) : nullptr,
      prefix_is_i64 ? nullptr : static_cast<const int32_t*>(prefix_lens.data_ptr()),
      static_cast<int64_t*>(out_tokens.data_ptr()),
      static_cast<int32_t*>(commit_lens.data_ptr()),
      prefix_is_i64 ? static_cast<int64_t*>(new_seq_lens.data_ptr()) : nullptr,
      prefix_is_i64 ? nullptr : static_cast<int32_t*>(new_seq_lens.data_ptr()),
      static_cast<int64_t*>(source_rows.data_ptr()),
      write_wire_pack ? static_cast<int64_t*>(wire_pack.data_ptr()) : nullptr,
      bs,
      width,
      prefix_is_i64);
}

}  // namespace sglang

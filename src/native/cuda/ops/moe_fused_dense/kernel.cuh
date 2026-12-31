#ifndef INFINI_OPS_CUDA_MOE_FUSED_DENSE_KERNEL_CUH_
#define INFINI_OPS_CUDA_MOE_FUSED_DENSE_KERNEL_CUH_

#include <cmath>

#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {
namespace moe_fused_dense_detail {

// Computes the inclusive prefix sum of `counts[0..num_experts-1]`,
// storing the exclusive prefix in `offsets[0..num_experts-1]` and the
// total in `offsets[num_experts]`. Only one thread (thread 0) is used.
template <Device::Type kDev>
__global__ void ExclusivePrefixCountsKernel(const int* counts, int* offsets,
                                            int num_experts) {
  if (threadIdx.x == 0) {
    offsets[0] = 0;
    int sum = 0;
    for (int i = 0; i < num_experts; ++i) {
      sum += counts[i];
      offsets[i + 1] = sum;
    }
  }
}

// Computes exact (unpadded) route counts from the flattened top-k expert ids.
// cuinfer's W16A16 group GEMM expects these compact counts, while the native
// alignment path below deliberately rounds each expert bucket to a block.
template <Device::Type kDev>
__global__ void CountRoutesKernel(const int* topk_ids, int pairs, int* counts,
                                  int num_experts) {
  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  if (pair >= pairs) return;
  const int expert = topk_ids[pair];
  if (expert >= 0 && expert < num_experts) atomicAdd(counts + expert, 1);
}

// For each aligned block of `block_size` tokens, atomically adds `block_size`
// to the count of the expert that owns the block. Rows whose expert id is
// out of range (padding rows) are skipped. `num_tokens_post_padded` is read
// on the host before launch.
template <Device::Type kDev>
__global__ void CountAlignedExpertsKernel(const int* expert_ids,
                                          int num_tokens_post_padded,
                                          int* counts, int num_experts,
                                          int block_size) {
  int block = blockIdx.x * blockDim.x + threadIdx.x;
  int num_blocks = num_tokens_post_padded / block_size;
  if (block >= num_blocks) {
    return;
  }
  int expert = expert_ids[block];
  if (expert >= 0 && expert < num_experts) {
    atomicAdd(counts + expert, block_size);
  }
}

// Device-side variant used by decode. The alignment operator writes the actual
// padded row count asynchronously into a one-element tensor, while the route
// workspaces are allocated at capacity for graph replay. Reading the scalar in
// this kernel avoids a host synchronization on every MoE layer.
template <Device::Type kDev>
__global__ void CountAlignedExpertsFromDeviceScalarKernel(
    const int* expert_ids, const int* num_tokens_post_padded, int* counts,
    int num_experts, int block_size, int max_blocks) {
  int block = blockIdx.x * blockDim.x + threadIdx.x;
  if (block >= max_blocks || block >= (*num_tokens_post_padded) / block_size)
    return;
  int expert = expert_ids[block];
  if (expert >= 0 && expert < num_experts) {
    atomicAdd(counts + expert, block_size);
  }
}

// Counts valid (unpadded) route rows in each aligned expert bucket. The
// original top-k ids remain global under expert parallelism, so counting them
// directly would misclassify every expert outside the local rank. The sorted
// route rows and aligned offsets already carry the local expert mapping.
template <Device::Type kDev>
__global__ void CountValidRoutesByExpertKernel(
    const int* sorted_token_ids, const int* padded_offsets, int* compact_counts,
    int num_experts, int pairs) {
  const int expert = blockIdx.x;
  if (expert >= num_experts || threadIdx.x != 0) return;
  int count = 0;
  for (int row = padded_offsets[expert]; row < padded_offsets[expert + 1]; ++row) {
    const int pair = sorted_token_ids[row];
    if (pair >= 0 && pair < pairs) ++count;
  }
  compact_counts[expert] = count;
}

// Counts valid rows and builds the compact expert prefix in one launch.  The
// previous implementation launched one block per expert and then a separate
// prefix kernel.  Decode invokes this path once per MoE layer, so keeping the
// count and prefix in one block removes a launch and a device memset per layer
// while preserving the same expert-bucket ordering.
template <Device::Type kDev>
__global__ void CountValidRoutesAndPrefixKernel(
    const int* sorted_token_ids, const int* padded_offsets, int* compact_counts,
    int* compact_offsets, int num_experts, int pairs) {
  for (int expert = threadIdx.x; expert < num_experts; expert += blockDim.x) {
    int count = 0;
    for (int row = padded_offsets[expert]; row < padded_offsets[expert + 1];
         ++row) {
      const int pair = sorted_token_ids[row];
      if (pair >= 0 && pair < pairs) ++count;
    }
    compact_counts[expert] = count;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    compact_offsets[0] = 0;
    int sum = 0;
    for (int expert = 0; expert < num_experts; ++expert) {
      sum += compact_counts[expert];
      compact_offsets[expert + 1] = sum;
    }
  }
}

// Gathers hidden states into a packed, expert-bucketed buffer. Each output
// row `row` maps to `pair = sorted_token_ids[row]`, and its hidden state is
// copied from the source token `pair / topk`. Rows pointing past the valid
// pair range (padding) are zero-filled.
template <Device::Type kDev, typename T>
__global__ void PackHiddenAlignedKernel(const T* hidden,
                                        const int* sorted_token_ids,
                                        int* output_permutation,
                                        T* packed_hidden, int pairs, int topk,
                                        int hidden_size,
                                        int max_num_tokens_padded) {
  int row = blockIdx.x;
  int tid = threadIdx.x;
  if (row >= max_num_tokens_padded) {
    return;
  }
  int pair = sorted_token_ids[row];
  if (pair >= 0 && pair < pairs) {
    if (tid == 0) {
      output_permutation[pair] = row;
    }
    int token = pair / topk;
    for (int h = tid; h < hidden_size; h += blockDim.x) {
      packed_hidden[static_cast<size_t>(row) * hidden_size + h] =
          hidden[static_cast<size_t>(token) * hidden_size + h];
    }
  } else {
    for (int h = tid; h < hidden_size; h += blockDim.x) {
      packed_hidden[static_cast<size_t>(row) * hidden_size + h] =
          Caster<kDev>::template Cast<T>(0.0f);
    }
  }
}

// Removes alignment padding from expert buckets for cuinfer grouped GEMM.
// `padded_offsets` indexes the block-aligned buffer and `compact_offsets`
// indexes the exact route buffer. The valid rows for an expert are emitted
// first by moe_align_block_size, so no scan or synchronization is needed.
template <Device::Type kDev, typename T>
__global__ void CompactAlignedRowsKernel(
    const T* padded_hidden, const int* sorted_token_ids,
    int* output_permutation, T* compact_hidden, const int* padded_offsets,
    const int* compact_offsets, const int* exact_counts, int hidden_size,
    int pairs) {
  const int expert = blockIdx.x;
  const int count = exact_counts[expert];
  const int src = padded_offsets[expert];
  const int dst = compact_offsets[expert];
  for (int index = threadIdx.x; index < count * hidden_size;
       index += blockDim.x) {
    const int row = index / hidden_size;
    const int col = index - row * hidden_size;
    const int pair = sorted_token_ids[src + row];
    if (pair < 0 || pair >= pairs) continue;
    if (col == 0) output_permutation[pair] = dst + row;
    compact_hidden[static_cast<size_t>(dst + row) * hidden_size + col] =
        padded_hidden[static_cast<size_t>(src + row) * hidden_size + col];
  }
}

// Decode path variant that writes the exact expert buckets directly from the
// original hidden states. It avoids first materializing the block-aligned
// buffer and then copying valid rows back into a compact buffer.
template <Device::Type kDev, typename T>
__global__ void PackHiddenCompactFromSortedKernel(
    const T* hidden, const int* sorted_token_ids, const int* padded_offsets,
    const int* compact_offsets, const int* exact_counts,
    int* output_permutation, T* compact_hidden, int pairs, int topk,
    int hidden_size) {
  const int expert = blockIdx.x;
  const int count = exact_counts[expert];
  const int src = padded_offsets[expert];
  const int dst = compact_offsets[expert];
  for (int row = 0; row < count; ++row) {
    const int pair = sorted_token_ids[src + row];
    if (pair < 0 || pair >= pairs) continue;
    if (threadIdx.x == 0) output_permutation[pair] = dst + row;
    const int token = pair / topk;
    for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
      compact_hidden[static_cast<size_t>(dst + row) * hidden_size + h] =
          hidden[static_cast<size_t>(token) * hidden_size + h];
    }
  }
}

// Fills the packed gate_up / expert_out rows routed to `expert` with the
// per-expert bias rows, so GEMM with beta=1 incorporates the bias.
template <Device::Type kDev, typename T>
__global__ void FillPrefillBiasKernel(T* gate_up, T* expert_out, const T* bias1,
                                      const T* bias2, const int* counts,
                                      const int* offsets, int intermediate_size,
                                      int hidden_size) {
  const int expert = blockIdx.x;
  const int rows = counts[expert];
  const int offset = offsets[expert];
  const int gate_columns = intermediate_size * 2;
  if (bias1) {
    for (size_t i = threadIdx.x; i < static_cast<size_t>(rows) * gate_columns;
         i += blockDim.x) {
      gate_up[static_cast<size_t>(offset) * gate_columns + i] =
          bias1[static_cast<size_t>(expert) * gate_columns + i % gate_columns];
    }
  }
  if (bias2) {
    for (size_t i = threadIdx.x; i < static_cast<size_t>(rows) * hidden_size;
         i += blockDim.x) {
      expert_out[static_cast<size_t>(offset) * hidden_size + i] =
          bias2[static_cast<size_t>(expert) * hidden_size + i % hidden_size];
    }
  }
}

// SwiGLU activation: out = up * silu(gate), where silu(x) = x / (1 + exp(-x)).
template <Device::Type kDev, typename T>
__global__ void SwigluKernel(const T* gate_up, T* activated, int rows,
                             int intermediate_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * intermediate_size;
  if (idx >= total) {
    return;
  }
  int row = idx / intermediate_size;
  int col = idx - row * intermediate_size;
  const T* base = gate_up + static_cast<size_t>(row) * intermediate_size * 2;
  float gate = Caster<kDev>::template Cast<float>(base[col]);
  float up = Caster<kDev>::template Cast<float>(base[intermediate_size + col]);
  float silu = gate / (1.0f + expf(-gate));
  activated[idx] = Caster<kDev>::template Cast<T>(up * silu);
}

// Scatters the weighted expert outputs back to the original token rows. For
// each token `token`, sums over its `topk` pairs, gathering rows through
// `output_permutation` and weighting by `topk_weights`.
template <Device::Type kDev, typename T>
__global__ void ApplyShuffleMulSumKernel(
    const T* __restrict__ expert_out, T* __restrict__ out,
    const int* __restrict__ output_permutation,
    const float* __restrict__ topk_weights, int num_tokens, int topk,
    int hidden_size) {
  int token = blockIdx.x;
  if (token >= num_tokens) {
    return;
  }

  for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) {
      int pair = token * topk + k;
      int src_row = output_permutation[pair];
      if (src_row >= 0) {
        sum += Caster<kDev>::template Cast<float>(
                   expert_out[static_cast<size_t>(src_row) * hidden_size + h]) *
               topk_weights[pair];
      }
    }
    out[static_cast<size_t>(token) * hidden_size + h] =
        Caster<kDev>::template Cast<T>(sum);
  }
}

// Vector-width-two variant of the final weighted reduction.  MoE hidden
// dimensions on the supported models are even, so two adjacent elements can
// be accumulated by one lane while preserving the same expert and top-k
// traversal order as ApplyShuffleMulSumKernel.  This cuts the launch lane
// count and halves the integer address arithmetic for the common BF16/FP16
// path.  The scalar kernel remains available for odd hidden dimensions.
template <Device::Type kDev, typename T>
__global__ void ApplyShuffleMulSumPackedKernel(
    const T* __restrict__ expert_out, T* __restrict__ out,
    const int* __restrict__ output_permutation,
    const float* __restrict__ topk_weights, int num_tokens, int topk,
    int hidden_size) {
  const int token = blockIdx.x;
  if (token >= num_tokens) return;

  const int packed_hidden = (hidden_size + 1) / 2;
  for (int packed = threadIdx.x; packed < packed_hidden;
       packed += blockDim.x) {
    const int h0 = packed * 2;
    const int h1 = h0 + 1;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int k = 0; k < topk; ++k) {
      const int pair = token * topk + k;
      const int src_row = output_permutation[pair];
      if (src_row < 0) continue;
      const T* src = expert_out + static_cast<size_t>(src_row) * hidden_size;
      const float weight = topk_weights[pair];
      sum0 += Caster<kDev>::template Cast<float>(src[h0]) * weight;
      if (h1 < hidden_size) {
        sum1 += Caster<kDev>::template Cast<float>(src[h1]) * weight;
      }
    }
    T* dst = out + static_cast<size_t>(token) * hidden_size;
    dst[h0] = Caster<kDev>::template Cast<T>(sum0);
    if (h1 < hidden_size) {
      dst[h1] = Caster<kDev>::template Cast<T>(sum1);
    }
  }
}

}  // namespace moe_fused_dense_detail
}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_MOE_FUSED_DENSE_KERNEL_CUH_

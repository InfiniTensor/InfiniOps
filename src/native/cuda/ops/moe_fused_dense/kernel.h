#ifndef INFINI_OPS_CUDA_MOE_FUSED_DENSE_KERNEL_H_
#define INFINI_OPS_CUDA_MOE_FUSED_DENSE_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include "base/moe_fused_dense.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/moe_fused_dense/kernel.cuh"
#include "native/cuda/ops/silu_and_mul/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

namespace moe_detail {

template <typename Backend, typename = void>
struct HasCuinferGroupedGemm : std::false_type {};

template <typename Backend>
struct HasCuinferGroupedGemm<
    Backend, std::void_t<decltype(Backend::kHasCuinferGroupedGemm)>>
    : std::bool_constant<Backend::kHasCuinferGroupedGemm> {};

template <typename Backend>
bool TryCuinferGroupedGemm(void* stream, int out_features, int rows,
                           int in_features, const void* a, const void* b,
                           void* c, float beta,
                           const std::vector<int>& expert_counts,
                           const void* device_counts = nullptr,
                           bool decode = false) {
  if constexpr (HasCuinferGroupedGemm<Backend>::value) {
    return Backend::TryCuinferGroupedGemm(
        stream, out_features, rows, in_features, a,
        const_cast<void*>(b), c, beta, expert_counts, device_counts, decode);
  } else {
    return false;
  }
}

}  // namespace moe_detail

// MoE fused-dense reference for CUDA-like backends without a
// grouped GEMM (e.g. Metax): sorted tokens are packed into
// per-expert contiguous buckets, one GEMM runs per expert, SwiGLU
// + the down-projection run, and the weighted results are
// scattered back to the original tokens.
//
// The `Backend` type must expose the CUDA-like runtime members
// (`Stream`, `Malloc`, `Free`, `MemcpyAsync`, `MemsetAsync`,
// `StreamSynchronize`, `kMemcpyDeviceToHost`) and the BLAS
// members used here (`BlasHandle`, `BlasCreate`, `BlasSetStream`,
// `BlasGemmStridedBatchedEx`, `BLAS_OP_T`, `BLAS_OP_N`, `R_16F`,
// `R_16BF`, `BLAS_COMPUTE_32F`, `BLAS_GEMM_DEFAULT`).
template <typename Backend>
class CudaMoeFusedDense : public MoeFusedDense {
 public:
  CudaMoeFusedDense(Tensor output, const Tensor hidden_states, const Tensor w13,
                    const Tensor w2, const Tensor topk_weights,
                    const Tensor topk_ids, const Tensor sorted_token_ids,
                    const Tensor expert_ids,
                    const Tensor num_tokens_post_padded, size_t block_size,
                    const std::optional<Tensor> bias1 = std::nullopt,
                    const std::optional<Tensor> bias2 = std::nullopt)
      : MoeFusedDense{output,
                      hidden_states,
                      w13,
                      w2,
                      topk_weights,
                      topk_ids,
                      sorted_token_ids,
                      expert_ids,
                      num_tokens_post_padded,
                      block_size,
                      bias1,
                      bias2} {
    moe_detail::Require(
        hidden_states.IsContiguous() && w13.IsContiguous() &&
        w2.IsContiguous() && topk_weights.IsContiguous() &&
        topk_ids.IsContiguous() && sorted_token_ids.IsContiguous() &&
        expert_ids.IsContiguous() && num_tokens_post_padded.IsContiguous() &&
        output.IsContiguous());
    moe_detail::Require(hidden_states.dtype() == DataType::kFloat16 ||
                        hidden_states.dtype() == DataType::kBFloat16);
    if (bias1) {
      moe_detail::Require(bias1->IsContiguous());
    }
    if (bias2) {
      moe_detail::Require(bias2->IsContiguous());
    }
  }

  ~CudaMoeFusedDense() override = default;

  std::size_t workspace_size_in_bytes() const override {
    const auto& metadata_ = MoeFusedDense::metadata_;
    const auto dtype = metadata_[1].dtype();
    const std::size_t dtype_size = kDataTypeToSize.at(dtype);
    const std::size_t num_tokens = metadata_[1].size(0);
    const std::size_t hidden_size = metadata_[1].size(1);
    const std::size_t intermediate_size = metadata_[3].size(2);
    const std::size_t topk = metadata_[5].size(1);
    const std::size_t max_num_tokens_padded = metadata_[6].numel();
    const std::size_t pairs = num_tokens * topk;
    std::size_t bytes = 0;
    bytes += AlignUp((num_experts() + 1) * sizeof(int));
    bytes += AlignUp((num_experts() + 1) * sizeof(int));
    bytes += AlignUp(num_tokens * topk * sizeof(int));
    bytes += AlignUp(pairs * sizeof(int));
    bytes += AlignUp(max_num_tokens_padded * hidden_size * dtype_size);
    bytes +=
        AlignUp(max_num_tokens_padded * intermediate_size * 2 * dtype_size);
    bytes += AlignUp(max_num_tokens_padded * intermediate_size * dtype_size);
    bytes += AlignUp(max_num_tokens_padded * hidden_size * dtype_size);
    // cuinfer's W16A16 grouped GEMM consumes compact expert buckets without
    // the block padding used by moe_align_block_size. Keep compact scratch
    // buffers alongside the padded fallback buffers.
    bytes += AlignUp((num_experts() + 1) * sizeof(int));
    bytes += AlignUp((num_experts() + 1) * sizeof(int));
    bytes += AlignUp(num_tokens * topk * hidden_size * dtype_size);
    bytes += AlignUp(num_tokens * topk * intermediate_size * 2 * dtype_size);
    bytes += AlignUp(num_tokens * topk * intermediate_size * dtype_size);
    bytes += AlignUp(num_tokens * topk * hidden_size * dtype_size);
    return bytes;
  }

  bool capture_safe() const override { return false; }

  void operator()(Tensor output, const Tensor hidden_states, const Tensor w13,
                  const Tensor w2, const Tensor weights, const Tensor ids,
                  const Tensor sorted_token_ids, const Tensor expert_ids,
                  const Tensor num_tokens_post_padded, size_t block_size,
                  const std::optional<Tensor> bias1,
                  const std::optional<Tensor> bias2) const override {
    Invocation(output, hidden_states, w13, w2, weights, ids, sorted_token_ids,
               expert_ids, num_tokens_post_padded, block_size, bias1, bias2);

    const int num_tokens = static_cast<int>(hidden_states.size(0));
    const int hidden_size = static_cast<int>(hidden_states.size(1));
    const int num_experts = static_cast<int>(w13.size(0));
    const int intermediate_size = static_cast<int>(w2.size(2));
    const int topk = static_cast<int>(ids.size(1));
    const int num_tokens_padded = static_cast<int>(sorted_token_ids.numel());
    const int pairs = num_tokens * topk;
    const int block_size_i = static_cast<int>(block_size);
    const std::size_t dtype_size = kDataTypeToSize.at(hidden_states.dtype());

    auto stream = static_cast<typename Backend::Stream>(stream_);

    void* workspace_ptr = workspace_;
    if (workspace_ptr == nullptr ||
        workspace_size_in_bytes_ < workspace_size_in_bytes()) {
      // The dispatch Call path passes an explicit workspace when the caller
      // provides one (C API / engine). Callers without workspace acquisition
      // (python bindings) fall back to a buffer owned by this instance;
      // CudaDeviceBuffer::Allocate is idempotent for equal or smaller
      // sizes, and `Operator::operator()` resets `workspace_` from the
      // handle on every call, so the allocation is reused across them.
      auto* self = const_cast<CudaMoeFusedDense*>(this);
      workspace_ptr = self->fallback_.Allocate(workspace_size_in_bytes());
      self->workspace_ = workspace_ptr;
      self->workspace_size_in_bytes_ = workspace_size_in_bytes();
    }

    // Workspace layout: counts, offsets, permutation, then data buffers.
    std::uint8_t* ptr = reinterpret_cast<std::uint8_t*>(workspace_ptr);
    int* counts = Advance<int>(ptr, num_experts + 1);
    int* offsets = Advance<int>(ptr, num_experts + 1);
    int* output_permutation = Advance<int>(ptr, pairs);
    void* packed_hidden =
        AdvanceBytes(ptr, static_cast<std::size_t>(num_tokens_padded) *
                              hidden_size * dtype_size);
    void* gate_up =
        AdvanceBytes(ptr, static_cast<std::size_t>(num_tokens_padded) *
                              intermediate_size * 2 * dtype_size);
    void* activated =
        AdvanceBytes(ptr, static_cast<std::size_t>(num_tokens_padded) *
                              intermediate_size * dtype_size);
    void* expert_out =
        AdvanceBytes(ptr, static_cast<std::size_t>(num_tokens_padded) *
                              hidden_size * dtype_size);
    int* compact_counts = Advance<int>(ptr, num_experts + 1);
    int* compact_offsets = Advance<int>(ptr, num_experts + 1);
    int* compact_permutation = Advance<int>(ptr, pairs);
    void* compact_hidden =
        AdvanceBytes(ptr, static_cast<std::size_t>(pairs) * hidden_size *
                              dtype_size);
    void* compact_gate_up =
        AdvanceBytes(ptr, static_cast<std::size_t>(pairs) * intermediate_size *
                              2 * dtype_size);
    void* compact_activated =
        AdvanceBytes(ptr, static_cast<std::size_t>(pairs) * intermediate_size *
                              dtype_size);
    void* compact_expert_out =
        AdvanceBytes(ptr, static_cast<std::size_t>(pairs) * hidden_size *
                              dtype_size);

    auto& blas_handle = GetHandle();
    CheckBlas(Backend::BlasSetStream(blas_handle, stream));

    const bool has_bias1 = bias1.has_value();
    const bool has_bias2 = bias2.has_value();

    // CoreX's decode GEMMEx path consumes device-side route counts. Keep the
    // decode setup on device and only read the scalar padded row count needed
    // to locate the aligned dispatch buckets.
    const bool decode_shape = num_tokens <= 32;
    // Decode keeps the actual padded row count on device. Prefill still reads
    // it on the host because its fallback BLAS path needs host offsets, while
    // the successful decode path can consume the scalar asynchronously.
    int active_rows = decode_shape ? num_tokens_padded : 0;
    if (!decode_shape) {
      ReadBack(&active_rows, num_tokens_post_padded.data(), 1, stream);
    }
    moe_detail::Require(active_rows >= 0 && active_rows <= num_tokens_padded &&
                        active_rows % block_size_i == 0);
    if (!active_rows) {
      Check(Backend::MemsetAsync(output.data(), 0, output.numel() * dtype_size,
                                 stream));
      return;
    }
    const int blocks = active_rows / block_size_i;
    moe_detail::Require(static_cast<size_t>(blocks) <= expert_ids.numel());
    std::vector<int> host_offsets(num_experts + 1, 0);
    std::vector<int> host_padded_counts(num_experts, 0);
    std::vector<int> host_compact_offsets(num_experts + 1, 0);
    std::vector<int> host_counts(num_experts, 0);

    Check(Backend::MemsetAsync(compact_permutation, 0xFF,
                               pairs * sizeof(int), stream));
    // Aligning with expert_map has already converted global route ids to local
    // expert ids in sorted_token_ids/expert_ids. Build the padded offsets first,
    // then count only valid rows in each bucket. Counting the original `ids`
    // here is incorrect for EP because those ids are global.
    Check(Backend::MemsetAsync(counts, 0,
                               (num_experts + 1) * sizeof(int), stream));
    if (decode_shape) {
      moe_fused_dense_detail::CountAlignedExpertsFromDeviceScalarKernel<
          Backend::kDeviceType><<<(blocks - 1) / 256 + 1, 256, 0, stream>>>(
          reinterpret_cast<const int*>(expert_ids.data()),
          reinterpret_cast<const int*>(num_tokens_post_padded.data()), counts,
          num_experts, block_size_i, blocks);
    } else {
      moe_fused_dense_detail::CountAlignedExpertsKernel<Backend::kDeviceType>
          <<<(blocks - 1) / 256 + 1, 256, 0, stream>>>(
              reinterpret_cast<const int*>(expert_ids.data()), active_rows,
              counts, num_experts, block_size_i);
    }
    moe_fused_dense_detail::ExclusivePrefixCountsKernel<Backend::kDeviceType>
        <<<1, 1, 0, stream>>>(counts, offsets, num_experts);
    moe_fused_dense_detail::CountValidRoutesAndPrefixKernel<Backend::kDeviceType>
        <<<1, 256, 0, stream>>>(
            reinterpret_cast<const int*>(sorted_token_ids.data()), offsets,
            compact_counts, compact_offsets, num_experts, pairs);

    // CoreX consumes compact expert buckets. Build them directly whenever the
    // BF16 cuinfer path is eligible. The previous prefill path first materialized
    // a block-aligned buffer and then copied valid rows out of it, doubling the
    // route-pack traffic for every MoE layer. If cuinfer is unavailable, the
    // fallback below still materializes the aligned buffer lazily.
    const bool cuinfer_candidate =
        hidden_states.dtype() == DataType::kBFloat16 && !has_bias1;
    if (decode_shape || cuinfer_candidate) {
      // Build the compact buckets directly from the sorted route rows.
      DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
          {static_cast<int64_t>(hidden_states.dtype())},
          [&](auto type_tag) {
            using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
            moe_fused_dense_detail::PackHiddenCompactFromSortedKernel<
                Backend::kDeviceType, T><<<num_experts, 256, 0, stream>>>(
                reinterpret_cast<const T*>(hidden_states.data()),
                reinterpret_cast<const int*>(sorted_token_ids.data()),
                offsets, compact_offsets, compact_counts, compact_permutation,
                reinterpret_cast<T*>(compact_hidden), pairs, topk, hidden_size);
          },
          "CudaMoeFusedDense::PackHiddenCompactFromSorted");
      if (!decode_shape) {
        ReadBack(host_compact_offsets.data(), compact_offsets,
                 host_compact_offsets.size(), stream);
        for (int e = 0; e < num_experts; ++e)
          host_counts[e] = host_compact_offsets[e + 1] - host_compact_offsets[e];
      }
    } else {
      Check(Backend::MemsetAsync(output_permutation, 0xFF,
                                 pairs * sizeof(int), stream));
      Check(Backend::MemsetAsync(counts, 0,
                                 (num_experts + 1) * sizeof(int), stream));
      moe_fused_dense_detail::CountAlignedExpertsKernel<Backend::kDeviceType>
          <<<(blocks - 1) / 256 + 1, 256, 0, stream>>>(
              reinterpret_cast<const int*>(expert_ids.data()), active_rows,
              counts, num_experts, block_size_i);
      moe_fused_dense_detail::ExclusivePrefixCountsKernel<Backend::kDeviceType>
          <<<1, 1, 0, stream>>>(counts, offsets, num_experts);
      DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
          {static_cast<int64_t>(hidden_states.dtype())},
          [&](auto type_tag) {
            using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
            moe_fused_dense_detail::PackHiddenAlignedKernel<
                Backend::kDeviceType, T><<<active_rows, 256, 0, stream>>>(
                reinterpret_cast<const T*>(hidden_states.data()),
                reinterpret_cast<const int*>(sorted_token_ids.data()),
                output_permutation, reinterpret_cast<T*>(packed_hidden), pairs,
                topk, hidden_size, active_rows);
          },
          "CudaMoeFusedDense::PackHiddenAligned");
      ReadBack(host_offsets.data(), offsets, host_offsets.size(), stream);
      moe_detail::Require(host_offsets.back() == active_rows);
      for (int e = 0; e < num_experts; ++e)
        host_padded_counts[e] = host_offsets[e + 1] - host_offsets[e];
      DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
          {static_cast<int64_t>(hidden_states.dtype())},
          [&](auto type_tag) {
            using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
            moe_fused_dense_detail::CompactAlignedRowsKernel<
                Backend::kDeviceType, T><<<num_experts, 256, 0, stream>>>(
                reinterpret_cast<const T*>(packed_hidden),
                reinterpret_cast<const int*>(sorted_token_ids.data()),
                compact_permutation, reinterpret_cast<T*>(compact_hidden),
                offsets, compact_offsets, compact_counts, hidden_size, pairs);
          },
          "CudaMoeFusedDense::CompactAlignedRows");
    }

    const auto blas_dtype = (hidden_states.dtype() == DataType::kFloat16)
                                ? Backend::R_16F
                                : Backend::R_16BF;

    // Bias rows are written into the packed buffers before each GEMM
    // so rows the GEMM never touches still receive the bias.
    if (has_bias1 || has_bias2) {
      DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
          {static_cast<int64_t>(hidden_states.dtype())},
          [&](auto type_tag) {
            using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
            moe_fused_dense_detail::FillPrefillBiasKernel<
                Backend::kDeviceType, T><<<num_experts, 256, 0, stream>>>(
                has_bias1 ? reinterpret_cast<T*>(gate_up) : nullptr,
                has_bias2 ? reinterpret_cast<T*>(expert_out) : nullptr,
                has_bias1 ? reinterpret_cast<const T*>(bias1->data()) : nullptr,
                has_bias2 ? reinterpret_cast<const T*>(bias2->data()) : nullptr,
                counts, offsets, intermediate_size, hidden_size);
          },
          "CudaMoeFusedDense::FillBias");
    }

    // GEMM1: gate_up (m x 2*I) = w13^T (2*I x H) @ packed_hidden^T.
    // w13 is col-major, dimensions (H, 2*I) -> OP_T with lda = H.
    // CoreX exposes a separate GEMMEx implementation for decode. It consumes
    // device-side route counts and avoids the host synchronization that the
    // prefill grouped GEMM requires. Small batches are decode in the engine's
    // fused-MoE path, while prefill has substantially more rows.
    const bool used_cuinfer_gemm1 =
        hidden_states.dtype() == DataType::kBFloat16 && !has_bias1 &&
        moe_detail::TryCuinferGroupedGemm<Backend>(
            stream, intermediate_size * 2, pairs, hidden_size, w13.data(),
            compact_hidden, compact_gate_up, 0.0f, host_counts,
            compact_counts, decode_shape);
    if (!used_cuinfer_gemm1) {
      if (decode_shape || cuinfer_candidate) {
        // Keep a safe fallback for CoreX versions without grouped GEMM support.
        // The compact route buffer was already built above, so materialize the
        // padded layout only on this uncommon fallback path.
        if (decode_shape) {
          ReadBack(&active_rows, num_tokens_post_padded.data(), 1, stream);
          moe_detail::Require(active_rows >= 0 &&
                              active_rows <= num_tokens_padded &&
                              active_rows % block_size_i == 0);
        }
        ReadBack(host_offsets.data(), offsets, host_offsets.size(), stream);
        moe_detail::Require(host_offsets.back() == active_rows);
        DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
            {static_cast<int64_t>(hidden_states.dtype())},
            [&](auto type_tag) {
              using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
              moe_fused_dense_detail::PackHiddenAlignedKernel<
                  Backend::kDeviceType, T><<<active_rows, 256, 0, stream>>>(
                  reinterpret_cast<const T*>(hidden_states.data()),
                  reinterpret_cast<const int*>(sorted_token_ids.data()),
                  output_permutation, reinterpret_cast<T*>(packed_hidden),
                  pairs, topk, hidden_size, active_rows);
            },
            "CudaMoeFusedDense::PackHiddenAlignedFallback");
      }
      const float alpha = 1.0f;
      const float beta = has_bias1 ? 1.0f : 0.0f;
      for (int e = 0; e < num_experts; ++e) {
        const int m = host_offsets[e + 1] - host_offsets[e];
        if (m <= 0) {
          continue;
        }
        const int off = host_offsets[e];
        CheckBlas(Backend::BlasGemmStridedBatchedEx(
            blas_handle, Backend::BLAS_OP_T, Backend::BLAS_OP_N,
            intermediate_size * 2, m, hidden_size, &alpha,
            reinterpret_cast<const std::uint8_t*>(w13.data()) +
                static_cast<std::size_t>(e) * intermediate_size * 2 *
                    hidden_size * dtype_size,
            blas_dtype, hidden_size, 0,
            reinterpret_cast<const std::uint8_t*>(packed_hidden) +
                static_cast<std::size_t>(off) * hidden_size * dtype_size,
            blas_dtype, hidden_size, 0, &beta,
            reinterpret_cast<std::uint8_t*>(gate_up) +
                static_cast<std::size_t>(off) * intermediate_size * 2 *
                    dtype_size,
            blas_dtype, intermediate_size * 2, 0, /*batch_count=*/1,
            Backend::BLAS_COMPUTE_32F, Backend::BLAS_GEMM_DEFAULT));
      }
    }

    const bool compact_path = used_cuinfer_gemm1;
    const int activation_rows = compact_path ? pairs : active_rows;
    void* activation_input = compact_path ? compact_gate_up : gate_up;
    void* activation_output = compact_path ? compact_activated : activated;
    DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
        {static_cast<int64_t>(hidden_states.dtype())},
        [&](auto type_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
          // The generic elementwise kernel leaves throughput on the table for
          // the BF16 MoE activation. Use the shared eight-value packed kernel
          // when the compact route buffer is aligned and the row shape allows
          // a 2-D launch. This matches the optimized SiluAndMul operator while
          // keeping the generic path for FP16 and tiny decode batches.
          using BFloat16 =
              TypeMapType<Backend::kDeviceType, DataType::kBFloat16>;
          using Pack = detail::SiluBf16Pack<BFloat16>;
          const bool packed_bf16 =
              std::is_same_v<T, BFloat16> && intermediate_size % 8 == 0 &&
              activation_rows >= 16 &&
              reinterpret_cast<uintptr_t>(activation_input) % alignof(Pack) == 0 &&
              reinterpret_cast<uintptr_t>(activation_output) % alignof(Pack) == 0;
          if (packed_bf16) {
            constexpr unsigned int kThreads = 128;
            const size_t row_packs = intermediate_size / 8;
            const dim3 grid((row_packs + kThreads - 1) / kThreads,
                            activation_rows);
            detail::SiluAndMulPackedBf16<Backend::kDeviceType, BFloat16,
                                         kThreads>
                <<<grid, kThreads, 0, stream>>>(
                    reinterpret_cast<const Pack*>(activation_input),
                    reinterpret_cast<Pack*>(activation_output), row_packs);
          } else {
            SiluAndMulKernel<Backend::kDeviceType, T, 256>
                <<<(activation_rows * intermediate_size - 1) / 256 + 1, 256, 0,
                   stream>>>(reinterpret_cast<T*>(activation_output),
                             reinterpret_cast<const T*>(activation_input),
                             nullptr, nullptr, nullptr, nullptr,
                             static_cast<size_t>(activation_rows) *
                                 intermediate_size,
                             0, intermediate_size, true, true);
          }
        },
        "CudaMoeFusedDense::Swiglu");

    // GEMM2: expert_out (m x H) = w2^T (H x I) @ activated^T.
    // w2 is col-major, dimensions (I, H) -> OP_T with lda = I.
    const bool used_cuinfer_gemm2 =
        compact_path && hidden_states.dtype() == DataType::kBFloat16 &&
        !has_bias2 &&
        moe_detail::TryCuinferGroupedGemm<Backend>(
            stream, hidden_size, pairs, intermediate_size, w2.data(),
            compact_activated, compact_expert_out, 0.0f, host_counts,
            compact_counts, decode_shape);
    const void* gemm2_input = compact_path ? compact_activated : activated;
    void* gemm2_output = compact_path ? compact_expert_out : expert_out;
    const std::vector<int>& gemm2_offsets =
        compact_path ? host_compact_offsets : host_offsets;
    const int* shuffle_permutation =
        compact_path ? compact_permutation : output_permutation;
    if (!used_cuinfer_gemm2) {
      if (decode_shape && compact_path) {
        // GEMMEx consumes device-side counts.  Delay this readback until the
        // second grouped call actually falls back to per-expert BLAS, avoiding
        // one stream synchronization on every successful decode layer.
        ReadBack(host_compact_offsets.data(), compact_offsets,
                 host_compact_offsets.size(), stream);
        for (int e = 0; e < num_experts; ++e)
          host_counts[e] =
              host_compact_offsets[e + 1] - host_compact_offsets[e];
      }
      const float alpha = 1.0f;
      const float beta = has_bias2 ? 1.0f : 0.0f;
      for (int e = 0; e < num_experts; ++e) {
        const int m = gemm2_offsets[e + 1] - gemm2_offsets[e];
        if (m <= 0) {
          continue;
        }
        const int off = gemm2_offsets[e];
        CheckBlas(Backend::BlasGemmStridedBatchedEx(
            blas_handle, Backend::BLAS_OP_T, Backend::BLAS_OP_N, hidden_size, m,
            intermediate_size, &alpha,
            reinterpret_cast<const std::uint8_t*>(w2.data()) +
                static_cast<std::size_t>(e) * hidden_size * intermediate_size *
                    dtype_size,
            blas_dtype, intermediate_size, 0,
            reinterpret_cast<const std::uint8_t*>(gemm2_input) +
                static_cast<std::size_t>(off) * intermediate_size * dtype_size,
            blas_dtype, intermediate_size, 0, &beta,
            reinterpret_cast<std::uint8_t*>(gemm2_output) +
                static_cast<std::size_t>(off) * hidden_size * dtype_size,
            blas_dtype, hidden_size, 0, /*batch_count=*/1,
            Backend::BLAS_COMPUTE_32F, Backend::BLAS_GEMM_DEFAULT));
      }
    }

    DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
        {static_cast<int64_t>(hidden_states.dtype())},
        [&](auto type_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
          if ((hidden_size & 1) == 0) {
            const int packed_hidden = hidden_size / 2;
            moe_fused_dense_detail::ApplyShuffleMulSumPackedKernel<
                Backend::kDeviceType, T>
                <<<num_tokens, std::min(packed_hidden, 1024), 0, stream>>>(
                    reinterpret_cast<const T*>(gemm2_output),
                    reinterpret_cast<T*>(output.data()), shuffle_permutation,
                    reinterpret_cast<const float*>(weights.data()), num_tokens,
                    topk, hidden_size);
          } else {
            moe_fused_dense_detail::ApplyShuffleMulSumKernel<
                Backend::kDeviceType, T>
                <<<num_tokens, std::min(hidden_size, 1024), 0, stream>>>(
                    reinterpret_cast<const T*>(gemm2_output),
                    reinterpret_cast<T*>(output.data()), shuffle_permutation,
                    reinterpret_cast<const float*>(weights.data()), num_tokens,
                    topk, hidden_size);
          }
        },
        "CudaMoeFusedDense::ApplyShuffleMulSum");
  }

 protected:
  static std::size_t AlignUp(std::size_t value, std::size_t alignment = 16) {
    return (value + alignment - 1) / alignment * alignment;
  }

  template <typename T>
  static T* Advance(std::uint8_t*& ptr, std::size_t count) {
    T* out = reinterpret_cast<T*>(ptr);
    ptr += AlignUp(count * sizeof(T));
    return out;
  }

  static void* AdvanceBytes(std::uint8_t*& ptr, std::size_t bytes) {
    void* out = reinterpret_cast<void*>(ptr);
    ptr += AlignUp(bytes);
    return out;
  }

  static typename Backend::BlasHandle& GetHandle() {
    thread_local typename Backend::BlasHandle handle = []() {
      typename Backend::BlasHandle h;
      CheckBlas(Backend::BlasCreate(&h));
      return h;
    }();
    return handle;
  }

 private:
  static void Check(typename Backend::Error status) {
    if (status != Backend::kSuccess)
      throw std::runtime_error("MoE stream operation failed");
  }

  template <typename Status>
  static void CheckBlas(Status status) {
    if (static_cast<int>(status) != 0)
      throw std::runtime_error("MoE BLAS operation failed");
  }

  static void ReadBack(int* dst, const void* src, size_t count,
                       typename Backend::Stream stream) {
    Check(Backend::MemcpyAsync(dst, src, count * sizeof(int),
                               Backend::kMemcpyDeviceToHost, stream));
    Check(Backend::StreamSynchronize(stream));
  }

  std::size_t num_experts() const {
    return MoeFusedDense::metadata_[2].size(0);
  }

  // Fallback scratch for dispatch paths that provide no workspace. The
  // device memory outlives every asynchronous launch of this instance.
  mutable CudaDeviceBuffer<Backend> fallback_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_MOE_FUSED_DENSE_KERNEL_H_

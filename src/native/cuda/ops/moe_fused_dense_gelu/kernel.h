#ifndef INFINI_OPS_CUDA_MOE_FUSED_DENSE_GELU_KERNEL_H_
#define INFINI_OPS_CUDA_MOE_FUSED_DENSE_GELU_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include "base/moe_fused_dense_gelu.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/moe_fused_dense_gelu/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

namespace moe_fused_dense_gelu_detail {

template <typename Backend, typename = void>
struct HasGroupedBatchedEx : std::false_type {};

template <typename Backend>
struct HasGroupedBatchedEx<Backend,
                           std::enable_if_t<Backend::kHasGroupedBatchedEx>>
    : std::true_type {};

}  // namespace moe_fused_dense_gelu_detail

// MoE fused-dense reference for CUDA-like backends without a
// grouped GEMM (e.g. Metax): sorted tokens are packed into
// per-expert contiguous buckets, one GEMM runs per expert, SwiGLU
// + the down-projection run, and the weighted results are
// scattered back to the original tokens.
//
// The `Backend` type must expose the CUDA-like runtime members
// (`Stream`, `Malloc`, `Free`, `Memcpy`, `Memset`,
// `DeviceSynchronize`, `kMemcpyDeviceToHost`) and the BLAS
// members used here (`BlasHandle`, `BlasCreate`, `BlasSetStream`,
// `BlasGemmStridedBatchedEx`, `BLAS_OP_T`, `BLAS_OP_N`, `R_16F`,
// `R_16BF`, `BLAS_COMPUTE_32F`, `BLAS_GEMM_DEFAULT`).
template <typename Backend>
class CudaMoeFusedDenseGelu : public MoeFusedDenseGelu {
 public:
  CudaMoeFusedDenseGelu(Tensor output, const Tensor hidden_states,
                        const Tensor w13, const Tensor w2,
                        const Tensor topk_weights, const Tensor topk_ids,
                        const Tensor sorted_token_ids, const Tensor expert_ids,
                        const Tensor num_tokens_post_padded, size_t block_size,
                        const std::optional<Tensor> bias1 = std::nullopt,
                        const std::optional<Tensor> bias2 = std::nullopt)
      : MoeFusedDenseGelu{output,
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

  ~CudaMoeFusedDenseGelu() override = default;

  static constexpr std::size_t kDecodeFastPathMaxTokens = 16;

  bool use_decode_fast_path() const {
    const auto& metadata_ = MoeFusedDenseGelu::metadata_;
    return metadata_[1].size(0) <= kDecodeFastPathMaxTokens &&
           !bias1_.has_value() && !bias2_.has_value() &&
           metadata_[1].dtype() == DataType::kBFloat16 &&
           metadata_[4].dtype() == DataType::kFloat32 &&
           metadata_[5].dtype() == DataType::kInt32;
  }

  std::size_t workspace_size_in_bytes() const override {
    const auto& metadata_ = MoeFusedDenseGelu::metadata_;
    const auto dtype = metadata_[1].dtype();
    const std::size_t dtype_size = kDataTypeToSize.at(dtype);
    const std::size_t num_tokens = metadata_[1].size(0);
    const std::size_t hidden_size = metadata_[1].size(1);
    const std::size_t intermediate_size = metadata_[3].size(2);
    const std::size_t topk = metadata_[5].size(1);
    const std::size_t pairs = num_tokens * topk;
    if (use_decode_fast_path()) {
      return AlignUp(pairs * intermediate_size * dtype_size);
    }
    const std::size_t max_num_tokens_padded = metadata_[6].numel();
    std::size_t bytes = 0;
    bytes += AlignUp((num_experts() + 1) * sizeof(int));
    bytes += AlignUp((num_experts() + 1) * sizeof(int));
    bytes += AlignUp(pairs * sizeof(int));
    bytes += AlignUp(3 * num_experts() * sizeof(void*));
    bytes += AlignUp(max_num_tokens_padded * hidden_size * dtype_size);
    bytes +=
        AlignUp(max_num_tokens_padded * intermediate_size * 2 * dtype_size);
    bytes += AlignUp(max_num_tokens_padded * intermediate_size * dtype_size);
    bytes += AlignUp(max_num_tokens_padded * hidden_size * dtype_size);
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
    const int max_num_tokens_padded =
        static_cast<int>(sorted_token_ids.numel());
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
      auto* self = const_cast<CudaMoeFusedDenseGelu*>(this);
      workspace_ptr = self->fallback_.Allocate(workspace_size_in_bytes());
      self->workspace_ = workspace_ptr;
      self->workspace_size_in_bytes_ = workspace_size_in_bytes();
    }

    // Small decode batches: avoid the per-expert GEMM host loop, large padded
    // workspace allocations, and host-device barriers. Each routed pair is
    // evaluated directly via vectorized GEMV kernels, making decode up to
    // kDecodeFastPathMaxTokens graph-capturable with minimal workspace.
    if (use_decode_fast_path()) {
      void* activated = workspace_ptr;
      DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
          {static_cast<int64_t>(hidden_states.dtype())},
          [&](auto type_tag) {
            using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
            moe_fused_dense_gelu_detail::DecodeGateUpGeluKernel<
                Backend::kDeviceType, T>
                <<<((pairs * intermediate_size + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const T*>(hidden_states.data()),
                    reinterpret_cast<const T*>(w13.data()),
                    reinterpret_cast<const int*>(ids.data()),
                    reinterpret_cast<T*>(activated), num_tokens, topk,
                    hidden_size, intermediate_size, num_experts);
            const bool expert_par_ok =
                (hidden_states.dtype() == DataType::kBFloat16) &&
                ((intermediate_size & 7) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(activated) & 15u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(w2.data()) & 15u) == 0u);
            if (expert_par_ok) {
              dim3 down_grid(static_cast<unsigned>((hidden_size + 1) / 2),
                             static_cast<unsigned>(num_tokens));
              moe_fused_dense_gelu_detail::DecodeDownExpertParallelR2Kernel<
                  Backend::kDeviceType, T><<<down_grid, 256, 0, stream>>>(
                  reinterpret_cast<const T*>(activated),
                  reinterpret_cast<const T*>(w2.data()),
                  reinterpret_cast<const float*>(weights.data()),
                  reinterpret_cast<const int*>(ids.data()),
                  reinterpret_cast<T*>(output.data()), num_tokens, topk,
                  hidden_size, intermediate_size, num_experts);
            } else {
              moe_fused_dense_gelu_detail::DecodeDownWeightedKernel<
                  Backend::kDeviceType, T>
                  <<<((num_tokens * hidden_size + 7) / 8), 256, 0, stream>>>(
                      reinterpret_cast<const T*>(activated),
                      reinterpret_cast<const T*>(w2.data()),
                      reinterpret_cast<const float*>(weights.data()),
                      reinterpret_cast<const int*>(ids.data()),
                      reinterpret_cast<T*>(output.data()), num_tokens, topk,
                      hidden_size, intermediate_size, num_experts);
            }
          },
          "CudaMoeFusedDenseGelu::Decode");
      return;
    }

    // Workspace layout: counts, offsets, permutation, grouped ptr arrays, then
    // data buffers.
    std::uint8_t* ptr = reinterpret_cast<std::uint8_t*>(workspace_ptr);
    int* counts = Advance<int>(ptr, num_experts + 1);
    int* offsets = Advance<int>(ptr, num_experts + 1);
    int* output_permutation = Advance<int>(ptr, pairs);
    const void** ptr_a_dev = Advance<const void*>(ptr, num_experts);
    const void** ptr_b_dev = Advance<const void*>(ptr, num_experts);
    void** ptr_c_dev = Advance<void*>(ptr, num_experts);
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

    auto& blas_handle = GetHandle();
    Backend::BlasSetStream(blas_handle, stream);

    const bool has_bias1 = bias1.has_value();
    const bool has_bias2 = bias2.has_value();

    Backend::Memset(output_permutation, 0xFF, pairs * sizeof(int));
    Backend::Memset(counts, 0, (num_experts + 1) * sizeof(int));
    // ApplyShuffleMulSumKernel only reads rows present in output_permutation,
    // which GEMM2 overwrites completely (beta=0 without bias2). Skip zeroing
    // the full expert_out buffer unless bias2 requires clean padding.
    if (has_bias2) {
      Backend::Memset(expert_out, 0,
                      static_cast<std::size_t>(num_tokens_padded) *
                          hidden_size * dtype_size);
    }

    const int max_blocks_aligned = static_cast<int>(expert_ids.numel());
    moe_fused_dense_gelu_detail::CountAlignedExpertsDeviceKernel<<<
        (max_blocks_aligned + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const int*>(expert_ids.data()),
        reinterpret_cast<const int*>(num_tokens_post_padded.data()), counts,
        num_experts, block_size_i, max_blocks_aligned);
    moe_fused_dense_gelu_detail::ExclusivePrefixCountsKernel<
        Backend::kDeviceType>
        <<<1, 1, 0, stream>>>(counts, offsets, num_experts);

    DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
        {static_cast<int64_t>(hidden_states.dtype())},
        [&](auto type_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
          moe_fused_dense_gelu_detail::PackHiddenAlignedKernel<
              Backend::kDeviceType, T><<<num_tokens_padded, 256, 0, stream>>>(
              reinterpret_cast<const T*>(hidden_states.data()),
              reinterpret_cast<const int*>(sorted_token_ids.data()),
              output_permutation, reinterpret_cast<T*>(packed_hidden), pairs,
              topk, hidden_size, num_tokens_padded);
        },
        "CudaMoeFusedDenseGelu::PackHiddenAligned");

    // Copy counts/offsets back to host once so active expert GEMMs can be
    // scheduled via GroupedBatchedEx (or per-expert StridedBatchedEx fallback).
    std::vector<int> host_counts(num_experts + 1);
    std::vector<int> host_offsets(num_experts + 1);
    Backend::Memcpy(host_counts.data(), counts, (num_experts + 1) * sizeof(int),
                    Backend::kMemcpyDeviceToHost);
    Backend::Memcpy(host_offsets.data(), offsets,
                    (num_experts + 1) * sizeof(int),
                    Backend::kMemcpyDeviceToHost);
    Backend::DeviceSynchronize();

    const int active_rows =
        std::min(num_tokens_padded, std::max(0, host_offsets[num_experts]));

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
            moe_fused_dense_gelu_detail::FillPrefillBiasKernel<
                Backend::kDeviceType, T><<<num_experts, 256, 0, stream>>>(
                has_bias1 ? reinterpret_cast<T*>(gate_up) : nullptr,
                has_bias2 ? reinterpret_cast<T*>(expert_out) : nullptr,
                has_bias1 ? reinterpret_cast<const T*>(bias1->data()) : nullptr,
                has_bias2 ? reinterpret_cast<const T*>(bias2->data()) : nullptr,
                counts, offsets, intermediate_size, hidden_size);
          },
          "CudaMoeFusedDenseGelu::FillBias");
    }

    // Collect active experts once for both GEMM1 and GEMM2.
    std::vector<int> active_experts;
    active_experts.reserve(num_experts);
    for (int e = 0; e < num_experts; ++e) {
      if (host_counts[e] > 0) {
        active_experts.push_back(e);
      }
    }
    const int num_active = static_cast<int>(active_experts.size());

    // GEMM1: gate_up (m x 2*I) = w13^T (2*I x H) @ packed_hidden^T.
    if (num_active > 0) {
      if constexpr (moe_fused_dense_gelu_detail::HasGroupedBatchedEx<
                        Backend>::value) {
        using BlasOp = std::remove_cv_t<decltype(Backend::BLAS_OP_T)>;
        std::vector<BlasOp> ta(num_active, Backend::BLAS_OP_T);
        std::vector<BlasOp> tb(num_active, Backend::BLAS_OP_N);
        std::vector<int> ms(num_active, intermediate_size * 2);
        std::vector<int> ns(num_active);
        std::vector<int> ks(num_active, hidden_size);
        std::vector<int> lda(num_active, hidden_size);
        std::vector<int> ldb(num_active, hidden_size);
        std::vector<int> ldc(num_active, intermediate_size * 2);
        std::vector<int> gs(num_active, 1);
        std::vector<float> alphas(num_active, 1.0f);
        std::vector<float> betas(num_active, has_bias1 ? 1.0f : 0.0f);
        std::vector<const void*> hA(num_active);
        std::vector<const void*> hB(num_active);
        std::vector<void*> hC(num_active);
        for (int idx_e = 0; idx_e < num_active; ++idx_e) {
          const int e = active_experts[idx_e];
          const int off = host_offsets[e];
          ns[idx_e] = host_counts[e];
          hA[idx_e] = reinterpret_cast<const std::uint8_t*>(w13.data()) +
                      static_cast<std::size_t>(e) * intermediate_size * 2 *
                          hidden_size * dtype_size;
          hB[idx_e] = reinterpret_cast<const std::uint8_t*>(packed_hidden) +
                      static_cast<std::size_t>(off) * hidden_size * dtype_size;
          hC[idx_e] = reinterpret_cast<std::uint8_t*>(gate_up) +
                      static_cast<std::size_t>(off) * intermediate_size * 2 *
                          dtype_size;
        }
        Backend::Memcpy(ptr_a_dev, hA.data(), num_active * sizeof(void*),
                        Backend::kMemcpyHostToDevice);
        Backend::Memcpy(ptr_b_dev, hB.data(), num_active * sizeof(void*),
                        Backend::kMemcpyHostToDevice);
        Backend::Memcpy(ptr_c_dev, hC.data(), num_active * sizeof(void*),
                        Backend::kMemcpyHostToDevice);
        Backend::BlasGemmGroupedBatchedEx(
            blas_handle, ta.data(), tb.data(), ms.data(), ns.data(), ks.data(),
            alphas.data(), ptr_a_dev, blas_dtype, lda.data(), ptr_b_dev,
            blas_dtype, ldb.data(), betas.data(), ptr_c_dev, blas_dtype,
            ldc.data(), num_active, gs.data(), Backend::BLAS_COMPUTE_32F);
      } else {
        const float alpha = 1.0f;
        const float beta = has_bias1 ? 1.0f : 0.0f;
        for (int idx_e = 0; idx_e < num_active; ++idx_e) {
          const int e = active_experts[idx_e];
          const int m = host_counts[e];
          const int off = host_offsets[e];
          Backend::BlasGemmStridedBatchedEx(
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
              Backend::BLAS_COMPUTE_32F, Backend::BLAS_GEMM_DEFAULT);
        }
      }
    }

    if (active_rows > 0) {
      DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
          {static_cast<int64_t>(hidden_states.dtype())},
          [&](auto type_tag) {
            using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
            moe_fused_dense_gelu_detail::GeluTanhKernel<Backend::kDeviceType, T>
                <<<(active_rows * intermediate_size + 255) / 256, 256, 0,
                   stream>>>(reinterpret_cast<const T*>(gate_up),
                             reinterpret_cast<T*>(activated), active_rows,
                             intermediate_size);
          },
          "CudaMoeFusedDenseGelu::GeluTanh");
    }

    // GEMM2: expert_out (m x H) = w2^T (H x I) @ activated^T.
    if (num_active > 0) {
      if constexpr (moe_fused_dense_gelu_detail::HasGroupedBatchedEx<
                        Backend>::value) {
        using BlasOp = std::remove_cv_t<decltype(Backend::BLAS_OP_T)>;
        std::vector<BlasOp> ta(num_active, Backend::BLAS_OP_T);
        std::vector<BlasOp> tb(num_active, Backend::BLAS_OP_N);
        std::vector<int> ms(num_active, hidden_size);
        std::vector<int> ns(num_active);
        std::vector<int> ks(num_active, intermediate_size);
        std::vector<int> lda(num_active, intermediate_size);
        std::vector<int> ldb(num_active, intermediate_size);
        std::vector<int> ldc(num_active, hidden_size);
        std::vector<int> gs(num_active, 1);
        std::vector<float> alphas(num_active, 1.0f);
        std::vector<float> betas(num_active, has_bias2 ? 1.0f : 0.0f);
        std::vector<const void*> hA(num_active);
        std::vector<const void*> hB(num_active);
        std::vector<void*> hC(num_active);
        for (int idx_e = 0; idx_e < num_active; ++idx_e) {
          const int e = active_experts[idx_e];
          const int off = host_offsets[e];
          ns[idx_e] = host_counts[e];
          hA[idx_e] = reinterpret_cast<const std::uint8_t*>(w2.data()) +
                      static_cast<std::size_t>(e) * hidden_size *
                          intermediate_size * dtype_size;
          hB[idx_e] =
              reinterpret_cast<const std::uint8_t*>(activated) +
              static_cast<std::size_t>(off) * intermediate_size * dtype_size;
          hC[idx_e] = reinterpret_cast<std::uint8_t*>(expert_out) +
                      static_cast<std::size_t>(off) * hidden_size * dtype_size;
        }
        Backend::Memcpy(ptr_a_dev, hA.data(), num_active * sizeof(void*),
                        Backend::kMemcpyHostToDevice);
        Backend::Memcpy(ptr_b_dev, hB.data(), num_active * sizeof(void*),
                        Backend::kMemcpyHostToDevice);
        Backend::Memcpy(ptr_c_dev, hC.data(), num_active * sizeof(void*),
                        Backend::kMemcpyHostToDevice);
        Backend::BlasGemmGroupedBatchedEx(
            blas_handle, ta.data(), tb.data(), ms.data(), ns.data(), ks.data(),
            alphas.data(), ptr_a_dev, blas_dtype, lda.data(), ptr_b_dev,
            blas_dtype, ldb.data(), betas.data(), ptr_c_dev, blas_dtype,
            ldc.data(), num_active, gs.data(), Backend::BLAS_COMPUTE_32F);
      } else {
        const float alpha = 1.0f;
        const float beta = has_bias2 ? 1.0f : 0.0f;
        for (int idx_e = 0; idx_e < num_active; ++idx_e) {
          const int e = active_experts[idx_e];
          const int m = host_counts[e];
          const int off = host_offsets[e];
          Backend::BlasGemmStridedBatchedEx(
              blas_handle, Backend::BLAS_OP_T, Backend::BLAS_OP_N, hidden_size,
              m, intermediate_size, &alpha,
              reinterpret_cast<const std::uint8_t*>(w2.data()) +
                  static_cast<std::size_t>(e) * hidden_size *
                      intermediate_size * dtype_size,
              blas_dtype, intermediate_size, 0,
              reinterpret_cast<const std::uint8_t*>(activated) +
                  static_cast<std::size_t>(off) * intermediate_size *
                      dtype_size,
              blas_dtype, intermediate_size, 0, &beta,
              reinterpret_cast<std::uint8_t*>(expert_out) +
                  static_cast<std::size_t>(off) * hidden_size * dtype_size,
              blas_dtype, hidden_size, 0, /*batch_count=*/1,
              Backend::BLAS_COMPUTE_32F, Backend::BLAS_GEMM_DEFAULT);
        }
      }
    }

    DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
        {static_cast<int64_t>(hidden_states.dtype())},
        [&](auto type_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(type_tag)>;
          moe_fused_dense_gelu_detail::ApplyShuffleMulSumKernel<
              Backend::kDeviceType, T>
              <<<num_tokens, std::min(hidden_size, 1024), 0, stream>>>(
                  reinterpret_cast<const T*>(expert_out),
                  reinterpret_cast<T*>(output.data()), output_permutation,
                  reinterpret_cast<const float*>(weights.data()), num_tokens,
                  topk, hidden_size);
        },
        "CudaMoeFusedDenseGelu::ApplyShuffleMulSum");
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
      Backend::BlasCreate(&h);
      return h;
    }();
    return handle;
  }

 private:
  std::size_t num_experts() const {
    return MoeFusedDenseGelu::metadata_[2].size(0);
  }

  // Fallback scratch for dispatch paths that provide no workspace. The
  // device memory outlives every asynchronous launch of this instance.
  mutable CudaDeviceBuffer<Backend> fallback_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_MOE_FUSED_DENSE_GELU_KERNEL_H_

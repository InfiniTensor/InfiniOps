#ifndef INFINI_OPS_MARS_EMBEDDING_KERNEL_H_
#define INFINI_OPS_MARS_EMBEDDING_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

#include "data_type.h"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/embedding/kernel.h"

namespace infini::ops::mars_embedding_detail {

// Vectorized 16-byte (uint4) zero-barrier Mars Embedding kernel:
// Replaces scalar 2-byte CudaEmbedding loads/stores for BF16/FP16/FP32.
template <typename IndexT>
__global__ void MarsEmbeddingVec16Kernel(std::byte* __restrict__ out,
                                         const IndexT* __restrict__ indices,
                                         const std::byte* __restrict__ weight,
                                         std::size_t num_indices,
                                         std::ptrdiff_t weight_row_stride_b,
                                         std::size_t row_bytes,
                                         std::size_t vocab_size) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  if (row >= num_indices) return;
  const IndexT idx = __ldg(&indices[row]);
  if (idx < 0 || static_cast<std::size_t>(idx) >= vocab_size) return;

  const std::byte* src =
      weight + static_cast<std::size_t>(idx) * weight_row_stride_b;
  std::byte* dst = out + row * row_bytes;
  const std::size_t vecs = row_bytes >> 4;
  const uint4* src16 = reinterpret_cast<const uint4*>(src);
  uint4* dst16 = reinterpret_cast<uint4*>(dst);
  for (std::size_t i = static_cast<std::size_t>(threadIdx.x); i < vecs;
       i += static_cast<std::size_t>(blockDim.x)) {
    dst16[i] = __ldg(&src16[i]);
  }
}

}  // namespace infini::ops::mars_embedding_detail

namespace infini::ops {

template <>
class Operator<Embedding, Device::Type::kMars>
    : public CudaEmbedding<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return !max_norm_.has_value(); }

  using CudaEmbedding<Runtime<Device::Type::kMars>>::CudaEmbedding;

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<int64_t> padding_idx,
                  const std::optional<double> max_norm, const double norm_type,
                  const bool scale_grad_by_freq, const bool sparse,
                  Tensor out) const override {
    if (num_indices_ == 0) return;
    if (!max_norm.has_value() && input.IsContiguous() && out.IsContiguous() &&
        weight.stride(1) == 1 &&
        (input_dtype_ == DataType::kInt64 ||
         input_dtype_ == DataType::kInt32) &&
        (weight_dtype_ == DataType::kBFloat16 ||
         weight_dtype_ == DataType::kFloat16 ||
         weight_dtype_ == DataType::kFloat32)) {
      const std::size_t elem_bytes =
          (weight_dtype_ == DataType::kFloat32) ? 4u : 2u;
      const std::size_t row_bytes = embedding_dim_ * elem_bytes;
      const std::ptrdiff_t w_stride_b =
          static_cast<std::ptrdiff_t>(weight.stride(0)) *
          static_cast<std::ptrdiff_t>(elem_bytes);
      const bool aligned16 =
          (row_bytes >= 16u && (row_bytes & 15u) == 0u) &&
          ((w_stride_b & 15) == 0) &&
          ((reinterpret_cast<std::uintptr_t>(weight.data()) & 15u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(out.data()) & 15u) == 0u);
      if (aligned16) {
        auto stream = static_cast<Runtime<Device::Type::kMars>::Stream>(
            stream_ ? stream_ : nullptr);
        const std::size_t vecs = row_bytes >> 4;
        const unsigned threads = (vecs <= 64u)    ? 64u
                                 : (vecs <= 128u) ? 128u
                                 : (vecs <= 256u) ? 256u
                                                  : 512u;
        const unsigned grid = static_cast<unsigned>(num_indices_);
        auto* op = reinterpret_cast<std::byte*>(out.data());
        const auto* wp = reinterpret_cast<const std::byte*>(weight.data());
        if (input_dtype_ == DataType::kInt64) {
          mars_embedding_detail::MarsEmbeddingVec16Kernel<int64_t>
              <<<grid, threads, 0, stream>>>(
                  op, reinterpret_cast<const int64_t*>(input.data()), wp,
                  num_indices_, w_stride_b, row_bytes, vocab_size_);
        } else {
          mars_embedding_detail::MarsEmbeddingVec16Kernel<int32_t>
              <<<grid, threads, 0, stream>>>(
                  op, reinterpret_cast<const int32_t*>(input.data()), wp,
                  num_indices_, w_stride_b, row_bytes, vocab_size_);
        }
        return;
      }
    }
    CudaEmbedding<Runtime<Device::Type::kMars>>::operator()(
        input, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq,
        sparse, out);
  }
};

}  // namespace infini::ops

#endif

#pragma once

#include <infini/ops/runtime.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/embedding/kernel.cuh"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

namespace infini::ops::cuda_style {

template <class Backend, unsigned NarrowThreads = 512> class EmbeddingSubmission {
  static constexpr auto device = Backend::kDeviceType;
  static constexpr unsigned renorm_block_size = 256;

  struct Layout {
    explicit Layout(const Tensor &tensor)
        : rank(tensor.ndim()), contiguous(tensor.IsContiguous()) {}

    void stage(const Tensor &tensor, std::vector<std::byte> &host,
               std::byte *device_bytes, std::size_t &offset) {
      if (!rank)
        return;
      shape = reinterpret_cast<const Tensor::Size *>(device_bytes + offset);
      const auto shape_bytes = rank * sizeof(Tensor::Size);
      std::memcpy(host.data() + offset, tensor.shape().data(), shape_bytes);
      offset += shape_bytes;
      strides = reinterpret_cast<const Tensor::Stride *>(device_bytes + offset);
      const auto stride_bytes = rank * sizeof(Tensor::Stride);
      std::memcpy(host.data() + offset, tensor.strides().data(), stride_bytes);
      offset += stride_bytes;
    }

    Tensor::Size rank;
    bool contiguous;
    const Tensor::Size *shape = nullptr;
    const Tensor::Stride *strides = nullptr;
  };

public:
  EmbeddingSubmission(const Tensor &input, const Tensor &weight,
                      const Tensor &out, bool renorm, const Context *context = nullptr)
      : indices_(input.numel()), vocabulary_(weight.size(0)), width_(weight.size(1)),
        block_size_(width_ <= 64 ? NarrowThreads : (width_ >= 1024 ? 128 : 256)),
        index_dtype_(input.dtype()), weight_dtype_(weight.dtype()),
        row_stride_(weight.stride(0)), column_stride_(weight.stride(1)),
        input_(input), out_(out) {
    if (indices_ && !(input_.contiguous && out_.contiguous)) {
      const auto rank = input_.rank + out_.rank;
      std::vector<std::byte> host(rank * (sizeof(Tensor::Size) + sizeof(Tensor::Stride)));
      auto *data = metadata_.Allocate(host.size());
      std::size_t offset = 0;
      input_.stage(input, host, data, offset);
      out_.stage(out, host, data, offset);
      if (Backend::Memcpy(data, host.data(), host.size(), Backend::kMemcpyHostToDevice) != Backend::kSuccess)
        throw std::runtime_error("CudaEmbedding metadata copy failed");
    }
    if (renorm && vocabulary_)
      (void)visited(context);
  }

  void run(typename Backend::Stream stream, const Tensor &input, const Tensor &weight,
           const std::optional<double> &max_norm, double norm_type, const Tensor &out,
           const Context *context = nullptr) const {
    if (!indices_)
      return;
    auto *flags = max_norm ? visited(context) : nullptr;
    if (max_norm) {
      assert(flags && "`CudaEmbedding` renorm state is not initialized");
      const auto blocks = utils::CeilDiv(vocabulary_, renorm_block_size);
      ClearEmbeddingVisitedKernel<renorm_block_size>
          <<<blocks, renorm_block_size, 0, stream>>>(flags, vocabulary_);
    }
    const auto blocks = utils::CeilDiv(indices_, block_size_);
    using Floating = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;
    DispatchFunc<List<DataType::kInt32, DataType::kInt64>, Floating>(
        {static_cast<std::int64_t>(index_dtype_), static_cast<std::int64_t>(weight_dtype_)},
        [&](auto tag) {
          using Index = TypeMapType<device, ListGet<0>(tag)>;
          using Value = TypeMapType<device, ListGet<1>(tag)>;
          const auto *indices = static_cast<const Index *>(input.data());
          if (max_norm)
            EmbeddingRenormKernel<renorm_block_size, device, Value, Index>
                <<<indices_, renorm_block_size, 0, stream>>>(
                    static_cast<Value *>(const_cast<void *>(weight.data())),
                    indices, flags, indices_, input_.rank, input_.shape, input_.strides,
                    row_stride_, column_stride_, width_, vocabulary_, input_.contiguous,
                    *max_norm, norm_type);
          EmbeddingKernel<device, Value, Index><<<blocks, block_size_, 0, stream>>>(
              static_cast<Value *>(const_cast<void *>(out.data())), indices,
              static_cast<const Value *>(weight.data()), indices_, input_.rank, input_.shape,
              input_.strides, out_.rank, out_.shape, out_.strides, row_stride_, column_stride_,
              width_, vocabulary_, input_.contiguous, out_.contiguous);
        },
        "CudaEmbedding::operator()");
  }

private:
  Tensor::Size indices_, vocabulary_, width_, block_size_;
  DataType index_dtype_, weight_dtype_;
  Tensor::Stride row_stride_, column_stride_;
  Layout input_, out_;
  CudaDeviceBuffer<Backend> metadata_;
  mutable PlanScratch scratch_;
  mutable CudaDeviceBuffer<Backend> visited_storage_;
  mutable int *native_flags_ = nullptr;

  // A raw SDK plan can be rebound. Check the live RT generation before
  // clearing the visited flags, and keep raw allocations separately owned.
  int *visited(const Context *context) const {
    const auto bytes = vocabulary_ * sizeof(int);
    if (context && scratch_.bind(*context, bytes, alignof(int)))
      return static_cast<int *>(scratch_.data());
    if (!native_flags_)
      native_flags_ = reinterpret_cast<int *>(visited_storage_.Allocate(bytes));
    return native_flags_;
  }
};

} // namespace infini::ops::cuda_style

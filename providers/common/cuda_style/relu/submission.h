// Ported from InfiniOps 1ca4777610d77e9063fffdb975ab35da8466104d, MIT.
#pragma once

#include <infini/ops/runtime.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "host_range_profiler.h"
#include "native/cuda/ops/relu/kernel.cuh"
#include "native/cuda/runtime_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

namespace infini::ops::cuda_style {

using ReluStorageTypes =
    ConcatType<ConcatType<AllFloatTypes, IntTypes>, List<DataType::kUInt8>>;

template <class Backend>
class ReluSubmission {
public:
  ReluSubmission(const Tensor &input, const Tensor &out)
      : ndim_(out.ndim()), output_size_(out.numel()), out_type_(out.dtype()),
        is_input_contiguous_(input.IsContiguous()), is_out_contiguous_(out.IsContiguous()) {
    size_t shape_size = ndim_ * sizeof(*d_input_shape_);
    size_t strides_size = ndim_ * sizeof(*d_input_strides_);
    const size_t metadata_size = 2 * (shape_size + strides_size);

    if (metadata_size == 0) {
      return;
    }

    std::vector<std::byte> metadata(metadata_size);

    Backend::Malloc((void**)&d_metadata_, metadata_size);

    size_t offset = 0;
    d_input_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input.shape().data(), shape_size);
    offset += shape_size;

    d_out_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out.shape().data(), shape_size);
    offset += shape_size;

    d_input_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input.strides().data(), strides_size);
    offset += strides_size;

    d_out_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out.strides().data(), strides_size);

    Backend::Memcpy(d_metadata_, metadata.data(), metadata_size,
                    Backend::kMemcpyHostToDevice);
  }

  ~ReluSubmission() {
    if (d_metadata_ != nullptr) {
      Backend::Free(d_metadata_);
    }
  }

  ReluSubmission(const ReluSubmission &) = delete;
  ReluSubmission &operator=(const ReluSubmission &) = delete;

  template <class NeedsInputCopy>
  void run(typename Backend::Stream cuda_stream, const Tensor &input,
           const Tensor &out, NeedsInputCopy needs_input_copy) const {
    if (output_size_ == 0) {
      return;
    }

    [[maybe_unused]] HostRangeScope host_range_backend_submit{
        HostRangeLayer::kBackendSubmit};

    int block_size = std::min(
        RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize(), 1024);
    dim3 block(std::min(static_cast<Tensor::Size>(block_size), output_size_));
    dim3 grid(utils::CeilDiv(output_size_, block.x));

    DispatchFunc<ReluStorageTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(out_type_), block_size},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          auto* out_ptr = static_cast<T*>(const_cast<void *>(out.data()));
          const auto* input_ptr = reinterpret_cast<const T*>(input.data());
          T* input_copy = nullptr;
          bool input_contiguous = is_input_contiguous_;

          if (needs_input_copy()) {
            Backend::Malloc(reinterpret_cast<void**>(&input_copy),
                            output_size_ * sizeof(T));
            ReluKernel<Backend::kDeviceType, T, kBlockSize>
                <<<grid, block, 0, cuda_stream>>>(
                    input_copy, input_ptr, d_out_shape_, d_input_shape_,
                    d_out_strides_, d_input_strides_, output_size_, ndim_, true,
                    is_input_contiguous_);
            input_ptr = input_copy;
            input_contiguous = true;
          }

          ReluKernel<Backend::kDeviceType, T, kBlockSize>
              <<<grid, block, 0, cuda_stream>>>(
                  out_ptr, input_ptr, d_out_shape_, d_input_shape_,
                  d_out_strides_, d_input_strides_, output_size_, ndim_,
                  is_out_contiguous_, input_contiguous);

          if (input_copy != nullptr) {
            Backend::Free(input_copy);
          }
        },
        "CudaRelu::operator()");
  }

private:
  Tensor::Size ndim_, output_size_;
  DataType out_type_;
  bool is_input_contiguous_, is_out_contiguous_;
  std::byte* d_metadata_{nullptr};

  Tensor::Size* d_input_shape_{nullptr};

  Tensor::Size* d_out_shape_{nullptr};

  Tensor::Stride* d_input_strides_{nullptr};

  Tensor::Stride* d_out_strides_{nullptr};
};

} // namespace infini::ops::cuda_style

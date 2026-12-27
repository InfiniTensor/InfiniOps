#pragma once

#include "../unary/submission.h"
#include "overlap.h"
#include "native/cuda/ops/relu/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops::cuda_style {
template <class Backend>
class PreparedReluSubmission {
  struct Launch {
    using BlockSizes = AllCudaBlockSizes;
    static constexpr auto metadata_error = "CudaRelu metadata copy failed";
    static constexpr auto dispatch_name = "CudaRelu::operator()";

    std::byte *snapshot;

    template <Device::Type device> static int block_size() {
      return std::min(RuntimeUtils<device>::GetOptimalBlockSize(), 1024);
    }

    template <Device::Type device, class Storage, int size, class Stream>
    void launch(dim3 grid, dim3 block, Stream stream, Storage *out, const Storage *input,
                const Tensor::Size *out_shape, const Tensor::Size *input_shape,
                const Tensor::Stride *out_strides, const Tensor::Stride *input_strides,
                Tensor::Size elements, Tensor::Size rank, bool out_contiguous,
                bool input_contiguous) const {
      if (snapshot) {
        auto *packed = reinterpret_cast<Storage *>(snapshot);
        ReluKernel<device, Storage, size><<<grid, block, 0, stream>>>(
            packed, input, out_shape, input_shape, out_strides, input_strides,
            elements, rank, true, input_contiguous);
        input = packed;
        input_contiguous = true;
      }
      ReluKernel<device, Storage, size><<<grid, block, 0, stream>>>(
          out, input, out_shape, input_shape, out_strides, input_strides,
          elements, rank, out_contiguous, input_contiguous);
    }
  };

  using StorageTypes = ConcatType<ConcatType<AllFloatTypes, IntTypes>, List<DataType::kUInt8>>;

public:
  PreparedReluSubmission(const Tensor &input, const Tensor &out)
      : unary_(input, out), overlap_(input, out),
        snapshot_bytes_(out.numel() * out.element_size()) {}

  void run(const Context &context, const Tensor &input, const Tensor &out) {
    CudaDeviceBuffer<Backend> scratch;
    std::byte *snapshot = nullptr;
    if (overlap_.needs_snapshot(input, out))
      snapshot = scratch_.bind(context, snapshot_bytes_, out.element_size())
                     ? static_cast<std::byte *>(scratch_.data())
                     : scratch.Allocate(snapshot_bytes_);
    unary_.run(static_cast<typename Backend::Stream>(context.stream), input, out, {snapshot});
  }

private:
  PlanScratch scratch_;
  UnarySubmission<Backend, Launch, StorageTypes> unary_;
  ReluOverlap overlap_;
  std::size_t snapshot_bytes_;
};
} // namespace infini::ops::cuda_style

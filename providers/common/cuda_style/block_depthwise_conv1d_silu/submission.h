// Adapted from InfiniTensor/InfiniOps 4d32ac426fa190d467584be3139753c43ff393dd.
#pragma once
#include <infini/ops/contracts/block_depthwise_conv1d_silu.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "kernel.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace infini::ops::cuda_style {


template <typename Backend>
struct BlockDepthwiseConv1dSiluSubmission {
  using Contract = contracts::BlockDepthwiseConv1dSilu;
  explicit BlockDepthwiseConv1dSiluSubmission(const Context &) {}

  static Support supports(const Contract::Args &a, const Contract::Attrs &t) {
    if (t.block_size > INT_MAX || a.state.size(0) > INT_MAX ||
        a.indices.size(0) > 65535 / ((t.block_size + 3) / 4) ||
        a.input.size(1) > std::uint64_t(INT_MAX) * 128)
      return Support::No("BlockDepthwiseConv1dSilu: unsupported kernel geometry");
    return Support::Yes();
  }

  void run(typename Backend::Stream cuda_stream, const Contract::Args &a,
           const Contract::Attrs &t) const {
    const auto &input = a.input;
    const auto &state = a.state;
    const auto &indices = a.indices;
    const auto &weight = a.weight;
    const auto &valid = a.valid;
    const auto &right_weight = a.right_weight;
    const auto &out = a.out;
    const auto block_size = t.block_size;
    const auto tokens = input.size(0);
    const auto channels = input.size(1);
    const auto requests = indices.numel();
    if (tokens == 0 || channels == 0 || requests == 0) return;
    constexpr unsigned int kThreads = 128;
    const unsigned int ch_blocks =
        static_cast<unsigned int>((channels + kThreads - 1) / kThreads);
    constexpr int kTileTokens = 4;
    const int num_tiles =
        static_cast<int>((block_size + kTileTokens - 1) / kTileTokens);
    const unsigned int programs =
        static_cast<unsigned int>(requests * num_tiles);

    DispatchFunc<ReducedFloatTypes, List<DataType::kInt32, DataType::kInt64>>(
        {static_cast<int64_t>(input.dtype()),
         static_cast<int64_t>(indices.dtype())},
        [&](auto list_tag) {
          using Data = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          using Index = TypeMapType<Backend::kDeviceType, ListGet<1>(list_tag)>;
          BlockDepthwiseConv1dSiluKernel<Backend::kDeviceType, Data, Index,
                                  kTileTokens>
              <<<dim3(ch_blocks, programs), kThreads, 0, cuda_stream>>>(
                  reinterpret_cast<const Data*>(input.data()),
                  reinterpret_cast<const Data*>(state.data()),
                  reinterpret_cast<const Index*>(indices.data()),
                  reinterpret_cast<const Data*>(weight.data()),
                  reinterpret_cast<const Data*>(right_weight.data()),
                  reinterpret_cast<const int8_t*>(valid.data()),
                  reinterpret_cast<Data*>(const_cast<void *>(out.data())),
                  static_cast<int64_t>(channels), static_cast<int>(block_size),
                  static_cast<int>(state.size(0)),
                  static_cast<int64_t>(input.stride(0)),
                  static_cast<int64_t>(input.stride(1)),
                  static_cast<int64_t>(state.stride(0)),
                  static_cast<int64_t>(state.stride(1)),
                  static_cast<int64_t>(state.stride(2)),
                  static_cast<int64_t>(weight.stride(0)),
                  static_cast<int64_t>(weight.stride(2)),
                  static_cast<int64_t>(right_weight.stride(0)),
                  static_cast<int64_t>(right_weight.stride(2)),
                  static_cast<int64_t>(out.stride(0)),
                  static_cast<int64_t>(out.stride(1)), num_tiles,
                  state.size(2), right_weight.size(2));
        },
        "CudaBlockDepthwiseConv1dSilu::operator()");
  }
};
} // namespace infini::ops::cuda_style

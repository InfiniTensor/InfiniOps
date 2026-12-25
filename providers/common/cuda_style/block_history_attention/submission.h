// Adapted from InfiniTensor/InfiniOps 4d32ac426fa190d467584be3139753c43ff393dd.
#pragma once
#include <infini/ops/contracts/block_history_attention.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "kernel.cuh"
#include "../../gpu/sequence/block_history_attention_kernel.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace infini::ops::cuda_style {


template <typename Backend>
struct BlockHistoryAttentionSubmission {
  using Contract = contracts::BlockHistoryAttention;
  explicit BlockHistoryAttentionSubmission(const Context &) {}

  static bool tiled(const Contract::Args &a, const Contract::Attrs &t) {
    return t.block_size <= block_history_attention_detail::kMaxRows &&
           a.q.size(3) == block_history_attention_detail::kDim &&
           a.v.size(3) == block_history_attention_detail::kDim &&
           a.state.size(0) <= INT_MAX && a.v.size(2) <= 65535 &&
           a.indices.size(0) <= 65535 / utils::CeilDiv(t.block_size, block_history_attention_detail::kRowsPerBlock);
  }

  static Support supports(const Contract::Args &a, const Contract::Attrs &t) {
    if (tiled(a, t)) return Support::Yes();
    if (t.block_size > 128 || a.q.size(3) > 256 || !a.q.IsContiguous() ||
        !a.k.IsContiguous() || !a.v.IsContiguous() || !a.state.IsContiguous() ||
        !a.out.IsContiguous())
      return Support::No("general block attention requires dense tensors, blocks <= 128 and key width <= 256");
    return Support::Yes();
  }

  void run(typename Backend::Stream cuda_stream, const Contract::Args &a,
           const Contract::Attrs &t) const {
    const auto &q = a.q;
    const auto &k = a.k;
    const auto &v = a.v;
    const auto &state = a.state;
    const auto &indices = a.indices;
    const auto &valid = a.valid;
    const auto &logit_scale = a.logit_scale;
    const auto &history_bias = a.history_bias;
    const auto &history_scale = a.history_scale;
    const auto &out = a.out;
    const auto block_size = t.block_size;
    const auto tokens = q.size(1);
    const auto requests = indices.numel();
    const auto num_v_heads = v.size(2);
    const auto value_dim = v.size(3);
    if (tokens == 0 || requests == 0 || num_v_heads == 0) return;
    if (!tiled(a, t)) {
      const unsigned tasks = static_cast<unsigned>((std::min)(tokens * num_v_heads, std::size_t{65535}));
      DispatchFunc<ReducedFloatTypes, List<DataType::kInt32, DataType::kInt64>>(
          {static_cast<int64_t>(q.dtype()), static_cast<int64_t>(indices.dtype())},
          [&](auto list_tag) {
            using Data = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
            using Index = TypeMapType<Backend::kDeviceType, ListGet<1>(list_tag)>;
            using Dense = block_math::Dense<Backend::kDeviceType, Data>;
            block_history_attention_gpu::memory_attention<<<tasks, 128, 0, cuda_stream>>>(
                Dense(q), Dense(k), Dense(v), Dense(state),
                block_math::Indices<Index>{static_cast<const Index*>(indices.data())},
                static_cast<const int8_t*>(valid.data()), Dense(logit_scale),
                Dense(history_bias), Dense(history_scale), Dense(out),
                block_size, static_cast<float>(t.reference_count));
          },
          "BlockHistoryAttention");
      return;
    }
    // One block per (value tile, request x row tile, value head); each warp
    // of the block owns one query row.
    const auto row_tiles =
        (block_size + block_history_attention_detail::kRowsPerBlock - 1) /
        block_history_attention_detail::kRowsPerBlock;
    dim3 grid(
        static_cast<unsigned>(value_dim / block_history_attention_detail::kTileV),
        static_cast<unsigned>(requests * row_tiles),
        static_cast<unsigned>(num_v_heads));
    dim3 block(block_history_attention_detail::kWarps *
               block_history_attention_detail::kWarpLanes);

    const float scale = 1.0f / sqrtf(static_cast<float>(block_history_attention_detail::kDim));
    const float reference = static_cast<float>(t.reference_count);

    DispatchFunc<ReducedFloatTypes, List<DataType::kInt32, DataType::kInt64>>(
        {static_cast<int64_t>(q.dtype()),
         static_cast<int64_t>(indices.dtype())},
        [&](auto list_tag) {
          using Data = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          using Index = TypeMapType<Backend::kDeviceType, ListGet<1>(list_tag)>;
          BlockHistoryAttentionKernel<Backend::kDeviceType, Data, Index>
              <<<grid, block, 0, cuda_stream>>>(
                  reinterpret_cast<const Data*>(q.data()),
                  reinterpret_cast<const Data*>(k.data()),
                  reinterpret_cast<const Data*>(v.data()),
                  reinterpret_cast<const float*>(state.data()),
                  reinterpret_cast<const Index*>(indices.data()),
                  reinterpret_cast<const int8_t*>(valid.data()),
                  logit_scale.data(), history_bias.data(), history_scale.data(),
                  reinterpret_cast<Data*>(const_cast<void *>(out.data())),
                  // Layout is [1, tokens, heads, dim]; the batch dim is 1.
                  static_cast<int64_t>(q.stride(1)),
                  static_cast<int64_t>(q.stride(2)),
                  static_cast<int64_t>(q.stride(3)),
                  static_cast<int64_t>(k.stride(1)),
                  static_cast<int64_t>(k.stride(2)),
                  static_cast<int64_t>(k.stride(3)),
                  static_cast<int64_t>(v.stride(1)),
                  static_cast<int64_t>(v.stride(2)),
                  static_cast<int64_t>(v.stride(3)),
                  static_cast<int64_t>(state.stride(0)),
                  static_cast<int64_t>(state.stride(1)),
                  static_cast<int64_t>(state.stride(2)),
                  static_cast<int64_t>(state.stride(3)),
                  static_cast<int64_t>(out.stride(1)),
                  static_cast<int64_t>(out.stride(2)),
                  static_cast<int64_t>(out.stride(3)), scale, reference,
                  static_cast<int>(block_size), static_cast<int>(state.size(0)),
                  static_cast<int>(q.size(2)), static_cast<int>(k.size(2)),
                  static_cast<int>(num_v_heads),
                  static_cast<int>(logit_scale.dtype()),
                  static_cast<int>(history_bias.dtype()),
                  static_cast<int>(history_scale.dtype()));
        },
        "CudaBlockHistoryAttention::operator()");
  }
};
} // namespace infini::ops::cuda_style

// Adapted from InfiniTensor/InfiniOps 4d32ac426fa190d467584be3139753c43ff393dd.
#pragma once
#include <infini/ops/contracts/fused_qk_norm.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "kernel.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace infini::ops::cuda_style {


template <typename Backend>
struct FusedQkNormSubmission {
  using Contract = contracts::FusedQkNorm;
  int block_size;
  explicit FusedQkNormSubmission(const Context &) : block_size(RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize()) {}

  static Support supports(const Contract::Args &a, const Contract::Attrs &t) {
    if (a.qkv.size(0) > 65535 || t.head_dim > INT_MAX ||
        a.qkv.size(1) / t.head_dim > INT_MAX)
      return Support::No("FusedQkNorm: unsupported kernel geometry");
    return Support::Yes();
  }

  void run(typename Backend::Stream cuda_stream, const Contract::Args &a,
           const Contract::Attrs &t) const {
    const auto &qkv = a.qkv;
    const auto &q_weight = a.q_weight;
    const auto &k_weight = a.k_weight;
    const auto num_heads_q = t.num_heads_q;
    const auto num_heads_k = t.num_heads_k;
    const auto num_heads_v = t.num_heads_v;
    const auto head_dim = t.head_dim;
    const auto eps = t.eps;
    if (!qkv.size(0)) return;

    DispatchFunc<ReducedFloatTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(qkv.dtype()), static_cast<int64_t>(block_size)},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          using TAcc = float;

          // One block per (token, head); V heads exit immediately.
          const auto total_heads =
              static_cast<unsigned>(num_heads_q + num_heads_k + num_heads_v);
          const dim3 grid(total_heads,
                          static_cast<unsigned>(qkv.size(0)));
          constexpr int kBlockSize = ListGet<1>(list_tag);
          FusedQkNormKernel<kBlockSize, Backend::kDeviceType, T, TAcc>
              <<<grid, kBlockSize, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(const_cast<void *>(qkv.data())),
                  static_cast<int64_t>(head_dim),
                  static_cast<int64_t>(qkv.stride(0)),
                  reinterpret_cast<const T*>(q_weight.data()),
                  reinterpret_cast<const T*>(k_weight.data()),
                  static_cast<unsigned>(num_heads_q),
                  static_cast<unsigned>(num_heads_k),
                  static_cast<unsigned>(head_dim), eps);
        },
        "CudaFusedQkNorm::operator()");
  }
};
} // namespace infini::ops::cuda_style

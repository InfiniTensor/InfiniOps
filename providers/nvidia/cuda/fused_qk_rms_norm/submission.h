// Adapted from InfiniTensor/InfiniOps 4d32ac426fa190d467584be3139753c43ff393dd.
#pragma once
#include <infini/ops/contracts/fused_qk_rms_norm.h>

#include "common/generic_utils.h"
#include "dispatcher.h"
#include "kernel.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace infini::ops::cuda_style {


template <typename Backend>
struct FusedQkRmsNormSubmission {
  using Contract = contracts::FusedQkRmsNorm;
  int block_size;
  explicit FusedQkRmsNormSubmission(const Context &) : block_size(RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize()) {}

  static Support supports(const Contract::Args &a, const Contract::Attrs &t) {
    if (a.q.size(0) > 65535 || a.q.size(1) > INT_MAX || a.kv.size(1) > INT_MAX ||
        a.q.size(2) > INT_MAX || a.kv.size(2) > INT_MAX)
      return Support::No("FusedQkRmsNorm: unsupported kernel geometry");
    return Support::Yes();
  }

  void run(typename Backend::Stream cuda_stream, const Contract::Args &a,
           const Contract::Attrs &t) const {
    const auto &q = a.q;
    const auto &kv = a.kv;
    const auto &q_weight = a.q_weight;
    const auto &kv_weight = a.kv_weight;
    const auto &q_output = a.q_output;
    const auto &kv_output = a.kv_output;
    const auto eps = t.eps;
    if (!q.size(0)) return;

    DispatchFunc<ReducedFloatTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(q.dtype()), static_cast<int64_t>(block_size)},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          using TAcc = float;

          // One block per (head, token, {q|kv}); the z axis picks the
          // tensor so both are normalized in a single launch.
          const dim3 grid(std::max(q.size(1), kv.size(1)),
                          static_cast<unsigned>(q.size(0)), 2);
          constexpr int kBlockSize = ListGet<1>(list_tag);
          FusedQkRmsNormKernel<kBlockSize, Backend::kDeviceType, T, TAcc>
              <<<grid, kBlockSize, 0, cuda_stream>>>(
                  reinterpret_cast<const T*>(q.data()),
                  reinterpret_cast<const T*>(kv.data()),
                  reinterpret_cast<const T*>(q_weight.data()),
                  reinterpret_cast<const T*>(kv_weight.data()),
                  reinterpret_cast<T*>(const_cast<void *>(q_output.data())),
                  reinterpret_cast<T*>(const_cast<void *>(kv_output.data())), eps,
                  static_cast<unsigned>(q.size(1)),
                  static_cast<unsigned>(kv.size(1)),
                  static_cast<unsigned>(q.size(2)),
                  static_cast<unsigned>(kv.size(2)),
                  static_cast<int64_t>(q.stride(0)),
                  static_cast<int64_t>(kv.stride(0)),
                  static_cast<int64_t>(q.stride(1)),
                  static_cast<int64_t>(kv.stride(1)),
                  static_cast<int64_t>(q_output.stride(0)),
                  static_cast<int64_t>(kv_output.stride(0)),
                  static_cast<int64_t>(q_output.stride(1)),
                  static_cast<int64_t>(kv_output.stride(1)));
        },
        "CudaFusedQkRmsNorm::operator()");
  }
};
} // namespace infini::ops::cuda_style

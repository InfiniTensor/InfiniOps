#ifndef INFINI_OPS_NVIDIA_MOE_DECODE_DENSE_KERNEL_H_
#define INFINI_OPS_NVIDIA_MOE_DECODE_DENSE_KERNEL_H_

#include <cuda_runtime.h>

#include <cstdint>

#include "base/moe_compute_common.h"
#include "base/moe_decode_dense.h"
#include "common/contract.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/ops/moe_decode_dense/kernel.cuh"
#include "native/cuda/nvidia/runtime_.h"

namespace infini::ops {

template <>
class Operator<MoeDecodeDense, Device::Type::kNvidia> : public MoeDecodeDense {
 public:
  using MoeDecodeDense::MoeDecodeDense;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor hidden, const Tensor w13, const Tensor w2,
                  const Tensor topk_weights, const Tensor topk_ids,
                  Tensor out) const override {
    Invocation(hidden, w13, w2, topk_weights, topk_ids, out);
    const int64_t tokens = static_cast<int64_t>(hidden.size(0));
    const int64_t hidden_size = static_cast<int64_t>(hidden.size(1));
    const int64_t intermediate = static_cast<int64_t>(w2.size(2));
    const int64_t topk = static_cast<int64_t>(topk_ids.size(1));
    const int64_t experts = static_cast<int64_t>(w13.size(0));
    if (hidden_size % 256 != 0 || intermediate % 256 != 0) {
      INFINI_OPS_INVALID(
          "CUDA MoeDecodeDense requires hidden and intermediate dimensions "
          "divisible by 256");
    }
    if (topk <= 0 || topk > 32) {
      INFINI_OPS_INVALID("MoeDecodeDense requires topk <= 32");
    }
    if (tokens == 0) return;
    moe_detail::Workspace(workspace_, workspace_size_in_bytes_,
                          workspace_size_in_bytes(),
                          {hidden, w13, w2, topk_weights, topk_ids, out});
    const size_t shared =
        static_cast<size_t>(hidden_size) * hidden.element_size();
    if (shared > 48 * 1024) {
      INFINI_OPS_INVALID(
          "MoeDecodeDense requires hidden_size to fit in 48 KB of shared "
          "memory");
    }
    auto stream = static_cast<cudaStream_t>(stream_ ? stream_ : 0);
    DispatchFunc<ReducedFloatTypes>(
        {static_cast<int64_t>(hidden.dtype())},
        [&](auto list_tag) {
          using T = TypeMapType<Device::Type::kNvidia, ListGet<0>(list_tag)>;
          const auto launch = [&](auto tag, auto shape) {
            constexpr bool fixed = decltype(shape)::value;
            constexpr bool aligned = decltype(tag)::value;

            {
              dim3 grid(
                  static_cast<unsigned>(tokens), static_cast<unsigned>(topk),
                  static_cast<unsigned>((intermediate + kWarps - 1) / kWarps));
              moe_decode_act_kernel<T, aligned, fixed>
                  <<<grid, kWarps * 32, shared, stream>>>(
                      reinterpret_cast<T*>(workspace_),
                      reinterpret_cast<const T*>(hidden.data()),
                      reinterpret_cast<const T*>(w13.data()),
                      reinterpret_cast<const int*>(topk_ids.data()), experts,
                      hidden_size, intermediate, topk);
            }
            dim3 grid(static_cast<unsigned>(tokens),
                      static_cast<unsigned>((hidden_size + kWarps / 2 - 1) /
                                            (kWarps / 2)));
            if (topk <= 10) {
              moe_decode_combine_kernel<T, 5, aligned, fixed>
                  <<<grid, kWarps * 32, 0, stream>>>(
                      reinterpret_cast<T*>(out.data()),
                      reinterpret_cast<const T*>(workspace_),
                      reinterpret_cast<const T*>(w2.data()),
                      reinterpret_cast<const float*>(topk_weights.data()),
                      reinterpret_cast<const int*>(topk_ids.data()), experts,
                      hidden_size, intermediate, topk);
            } else {
              moe_decode_combine_kernel<T, 8, aligned, fixed>
                  <<<grid, kWarps * 32, 0, stream>>>(
                      reinterpret_cast<T*>(out.data()),
                      reinterpret_cast<const T*>(workspace_),
                      reinterpret_cast<const T*>(w2.data()),
                      reinterpret_cast<const float*>(topk_weights.data()),
                      reinterpret_cast<const int*>(topk_ids.data()), experts,
                      hidden_size, intermediate, topk);
            }
          };
          if (Aligned16(hidden.data()) && Aligned16(w13.data()) &&
              Aligned16(w2.data()) && Aligned16(workspace_)) {
            if (tokens > 1 && hidden_size == 2048 && intermediate == 256 &&
                topk == 9)
              launch(std::true_type{}, std::true_type{});
            else
              launch(std::true_type{}, std::false_type{});
          } else
            launch(std::false_type{}, std::false_type{});
        },
        "Operator<MoeDecodeDense, kNvidia>::operator()");
    if (cudaGetLastError() != cudaSuccess) {
      INFINI_OPS_INVALID("MoeDecodeDense CUDA kernel launch failed");
    }
  }
};

}  // namespace infini::ops

#endif

#ifndef INFINI_OPS_MOORE_MOE_UNPERMUTE_FP8_KERNEL_H_
#define INFINI_OPS_MOORE_MOE_UNPERMUTE_FP8_KERNEL_H_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include "base/moe_unpermute_fp8.h"
#include "kernel.cuh"
#include "native/cuda/moore/data_type_.h"

namespace infini::ops {

template <>
class Operator<MoeUnpermuteFp8, Device::Type::kMoore> : public MoeUnpermuteFp8 {
 public:
  bool capture_safe() const override { return true; }
  using MoeUnpermuteFp8::MoeUnpermuteFp8;
  void operator()(const Tensor input, const Tensor inverse,
                  Tensor out) const override {
    (*this)(input, inverse, std::nullopt, out);
  }
  void operator()(const Tensor input, const Tensor inverse,
                  const std::optional<Tensor> residual,
                  Tensor out) const override {
    if (!out.numel()) return;
    const bool vectorized =
        out.size(0) > 16 && input.size(1) % 4 == 0 &&
        reinterpret_cast<uintptr_t>(input.data()) % 8 == 0 &&
        reinterpret_cast<uintptr_t>(out.data()) % 16 == 0;
    DispatchFunc<List<DataType::kFloat32, DataType::kBFloat16>>(
        out.dtype(),
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMoore, decltype(tag)::value>;
          using namespace moore_moe_unpermute_fp8_detail;
          const bool dense =
              input.size(0) == inverse.numel() && input.numel() <= UINT32_MAX;
          const auto kernel = vectorized ? Unpermute<4, T>
                              : dense && inverse.size(1) == 6
                                  ? Unpermute<1, T, 6>
                                  : Unpermute<1, T>;
          const unsigned threads = out.size(0) <= 16 ? 256 : 128;
          const unsigned tile = threads * (vectorized ? 4 : 1);
          const dim3 grid(out.size(0), (out.size(1) + tile - 1) / tile);
          kernel<<<grid, threads, 0, static_cast<musaStream_t>(stream_)>>>(
              static_cast<const __mt_bfloat16*>(input.data()),
              static_cast<const int32_t*>(inverse.data()),
              residual ? static_cast<const __mt_bfloat16*>(residual->data())
                       : nullptr,
              inverse.size(1), out.size(1), static_cast<T*>(out.data()));
        },
        "Moore MoeUnpermuteFp8");
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess && "Moore MoeUnpermuteFp8 launch failed.");
  }
};
}  // namespace infini::ops
#endif

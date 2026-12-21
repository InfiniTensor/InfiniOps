#ifndef INFINI_OPS_MOORE_ADD_KERNEL_H_
#define INFINI_OPS_MOORE_ADD_KERNEL_H_

#include <cstdint>

#include "kernel.cuh"
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/add/kernel.h"

namespace infini::ops {

template <>
class Operator<Add, Device::Type::kMoore>
    : public CudaAdd<Runtime<Device::Type::kMoore>> {
 public:
  bool capture_safe() const override { return true; }
  Operator(const Tensor input, const Tensor other, const double alpha,
           Tensor out)
      : CudaAdd(input, other, alpha, out) {
    if (!is_out_contiguous_) return;
    if (is_input_contiguous_ && is_other_contiguous_) {
      contiguous_ = true;
      return;
    }
    broadcast_input_ = is_other_contiguous_;
    const auto& broadcast = broadcast_input_ ? input : other;
    if (!(is_input_contiguous_ || is_other_contiguous_) ||
        !broadcast.IsContiguous())
      return;
    const auto& strides = broadcast_input_ ? input_strides_ : other_strides_;
    size_t dimension = ndim_;
    inner_ = 1;
    while (dimension && strides[dimension - 1] != 0) {
      inner_ *= out_shape_[--dimension];
    }
    repeats_ = 1;
    while (dimension && strides[dimension - 1] == 0) {
      repeats_ *= out_shape_[--dimension];
    }
    while (dimension) {
      if (strides[--dimension] == 0 && out_shape_[dimension] != 1) return;
    }
    broadcast_rows_ = inner_ >= 32;
  }

  Operator(const Tensor input, const Tensor other, Tensor out)
      : Operator(input, other, 1.0, out) {}

  void operator()(const Tensor input, const Tensor other, const double alpha,
                  Tensor out) const override {
    if (!(contiguous_ || broadcast_rows_)) {
      CudaAdd<Runtime<Device::Type::kMoore>>::operator()(input, other, alpha,
                                                         out);
      return;
    }
    if (!output_size_) return;
    DispatchFunc<AllTypes>(
        {static_cast<int64_t>(out_type_)},
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMoore, ListGet<0>(tag)>;
          const auto* x = static_cast<const T*>(input.data());
          const auto* y = static_cast<const T*>(other.data());
          auto* z = static_cast<T*>(out.data());
          auto stream = static_cast<musaStream_t>(stream_);
          if constexpr (IsBFloat16<Device::Type::kMoore, T>) {
            if (broadcast_rows_ && !broadcast_input_ && alpha == 1.0 &&
                inner_ % 8 == 0 && repeats_ == output_size_ / inner_ &&
                repeats_ <= 65535 && inner_ / 8 <= UINT32_MAX &&
                ((reinterpret_cast<uintptr_t>(x) |
                  reinterpret_cast<uintptr_t>(y) |
                  reinterpret_cast<uintptr_t>(z)) %
                     16 ==
                 0)) {
              const dim3 grid(utils::CeilDiv(inner_ / 8, size_t{128}),
                              repeats_);
              moore_add_detail::AddRowBias<<<grid, 128, 0, stream>>>(
                  x, y, z, inner_ / 8);
              return;
            }
          }
          if (contiguous_)
            moore_add_detail::Contiguous<<<
                utils::CeilDiv(output_size_, size_t{256}), 256, 0, stream>>>(
                x, y, z, output_size_, alpha);
          else
            moore_add_detail::
                BroadcastRows<<<output_size_ / inner_, 256, 0, stream>>>(
                    x, y, z, inner_, repeats_, broadcast_input_, alpha);
        },
        "Moore Add");
  }

 private:
  bool contiguous_{false};
  bool broadcast_rows_{false};
  bool broadcast_input_{false};
  size_t inner_{0};
  size_t repeats_{0};
};

}  // namespace infini::ops

#endif

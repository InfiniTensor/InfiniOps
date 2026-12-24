#ifndef INFINI_OPS_METAX_CAST_KERNEL_H_
#define INFINI_OPS_METAX_CAST_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "base/cast.h"
#include "dispatcher.h"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/ops/cast/kernel.cuh"
#include "native/cuda/metax/runtime_.h"

namespace infini::ops {

namespace metax_cast_detail {

using FloatTypes =
    List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>;

}  // namespace metax_cast_detail

template <>
class Operator<Cast, Device::Type::kMetax, 0> : public Cast {
 public:
  static bool supports(const Tensor input, const Tensor out) {
    using metax_cast_detail::FloatTypes;
    if (input.device().type() != Device::Type::kMetax ||
        input.device() != out.device() || input.shape() != out.shape() ||
        !detail::ListContains(input.dtype(), FloatTypes{}) ||
        !detail::ListContains(out.dtype(), FloatTypes{})) {
      return false;
    }
    return pointwise_indexing::Supports(input, out);
  }

  using Cast::Cast;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, Tensor out) const override {
    if (!supports(input, out)) {
      throw std::invalid_argument("Unsupported Cast operands for MetaX");
    }
    const auto count = out.numel();
    if (!count || input.data() == out.data()) return;
    constexpr unsigned threads = 256;
    const auto blocks = std::min<std::size_t>((count - 1) / threads + 1, 65535);
    const auto stream =
        static_cast<Runtime<Device::Type::kMetax>::Stream>(stream_);
    const bool contiguous = input.IsContiguous() && out.IsContiguous();
    using metax_cast_detail::FloatTypes;
    DispatchFunc<FloatTypes, FloatTypes>(
        {static_cast<int64_t>(input.dtype()),
         static_cast<int64_t>(out.dtype())},
        [&](auto tag) {
          using In = TypeMapType<Device::Type::kMetax, ListGet<0>(tag)>;
          using Out = TypeMapType<Device::Type::kMetax, ListGet<1>(tag)>;
          const auto* source = static_cast<const In*>(input.data());
          auto* destination = static_cast<Out*>(out.data());
          if (contiguous) {
            metax_cast_detail::Convert<In, Out>
                <<<blocks, threads, 0, stream>>>(source, destination, count);
          } else {
            metax_cast_detail::ConvertStrided<In, Out>
                <<<blocks, threads, 0, stream>>>(
                    source, destination, count,
                    pointwise_indexing::MakeLayout(input, out));
          }
        },
        "MetaX Cast");
  }
};

}  // namespace infini::ops

#endif

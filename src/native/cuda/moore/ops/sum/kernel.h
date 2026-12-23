#ifndef INFINI_OPS_MOORE_SUM_KERNEL_H_
#define INFINI_OPS_MOORE_SUM_KERNEL_H_

#include <musa_runtime.h>

#include "base/sum.h"
#include "native/cuda/moore/caster.cuh"

namespace infini::ops {
namespace moore_sum_detail {
// Same strided single-axis reduction as native/cuda/ops/sum/kernel.cuh.
struct Layout {
  size_t shape[4];
  ptrdiff_t stride[4];
  int rank, axis;
};
template <typename T>
__global__ void Reduce(const T* input, T* out, Layout layout, size_t count) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < count;
       pos += static_cast<size_t>(gridDim.x) * blockDim.x) {
    size_t remaining = pos;
    ptrdiff_t source = 0;
    for (int d = layout.rank - 1; d >= 0; --d) {
      if (d == layout.axis) continue;
      source += (remaining % layout.shape[d]) * layout.stride[d];
      remaining /= layout.shape[d];
    }
    float total = 0;
    for (size_t r = 0; r < layout.shape[layout.axis]; ++r)
      total += Caster<Device::Type::kMoore>::Cast<float>(
          input[source + r * layout.stride[layout.axis]]);
    out[pos] = Caster<Device::Type::kMoore>::Cast<T>(total);
  }
}
}  // namespace moore_sum_detail

template <>
class Operator<Sum, Device::Type::kMoore> : public Sum {
 public:
  static bool supports(const Tensor input,
                       const std::optional<std::vector<int64_t>> dim,
                       const bool keepdim, const std::optional<DataType> dtype,
                       Tensor out) {
    if (!dim || dim->size() != 1 || keepdim || !input.ndim() ||
        input.ndim() > 4 || input.dtype() != out.dtype() ||
        (dtype && *dtype != input.dtype()) || input.device() != out.device() ||
        (out.numel() && !out.IsContiguous()) ||
        (input.dtype() != DataType::kFloat32 &&
         input.dtype() != DataType::kFloat16 &&
         input.dtype() != DataType::kBFloat16))
      return false;
    auto axis = (*dim)[0];
    if (axis < 0) axis += input.ndim();
    if (axis < 0 || axis >= static_cast<int64_t>(input.ndim())) return false;
    if (out.ndim() + 1 != input.ndim()) return false;
    for (size_t d = 0, j = 0; d < input.ndim(); ++d)
      if (d != axis && input.size(d) != out.size(j++)) return false;
    return true;
  }
  Operator(const Tensor input, const std::optional<std::vector<int64_t>> dim,
           const bool keepdim, const std::optional<DataType> dtype, Tensor out)
      : Sum(input, dim, keepdim, dtype, out) {
    if (!supports(input, dim, keepdim, dtype, out))
      throw std::invalid_argument(
          "Moore Sum requires one axis, keepdim=false and matching floating "
          "dtypes");
    layout_.rank = input.ndim();
    layout_.axis = (*dim)[0] < 0 ? (*dim)[0] + input.ndim() : (*dim)[0];
    for (int i = 0; i < layout_.rank; ++i) {
      layout_.shape[i] = input.size(i);
      layout_.stride[i] = input.stride(i);
    }
  }
  void operator()(const Tensor input,
                  const std::optional<std::vector<int64_t>> dim,
                  const bool keepdim, const std::optional<DataType> dtype,
                  Tensor out) const override {
    if (!out.numel()) return;
    DispatchFunc<
        List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>>(
        input.dtype(),
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMoore, decltype(tag)::value>;
          moore_sum_detail::
              Reduce<<<std::min<size_t>((out.numel() + 255) / 256, 65535), 256,
                       0, static_cast<musaStream_t>(stream_)>>>(
                  static_cast<const T*>(input.data()),
                  static_cast<T*>(out.data()), layout_, out.numel());
        },
        "Moore Sum");
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore Sum launch failed");
  }

 private:
  moore_sum_detail::Layout layout_;
};
}  // namespace infini::ops
#endif

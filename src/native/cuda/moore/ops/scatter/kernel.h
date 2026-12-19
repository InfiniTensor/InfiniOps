#ifndef INFINI_OPS_MOORE_SCATTER_KERNEL_H_
#define INFINI_OPS_MOORE_SCATTER_KERNEL_H_

#include <musa_runtime.h>

#include "base/scatter.h"

namespace infini::ops {
namespace moore_scatter_detail {
// The caller guarantees valid, distinct indices in each row.
__global__ void ScatterRows(const float* input, const int32_t* index,
                            const float* src, float* out, size_t columns,
                            size_t selected) {
  const size_t row = blockIdx.x;
  if (input != out)
    for (size_t j = threadIdx.x; j < columns; j += blockDim.x)
      out[row * columns + j] = input[row * columns + j];
  __syncthreads();
  for (size_t j = threadIdx.x; j < selected; j += blockDim.x)
    out[row * columns + index[row * selected + j]] = src[row * selected + j];
}
}  // namespace moore_scatter_detail

template <>
class Operator<Scatter, Device::Type::kMoore> : public Scatter {
 public:
  static bool supports(const Tensor input, const Tensor index, const Tensor src,
                       const int64_t dim, Tensor out) {
    return dim == 1 && input.ndim() == 2 && index.ndim() == 2 &&
           input.shape() == out.shape() && index.shape() == src.shape() &&
           input.size(0) == index.size(0) &&
           input.dtype() == DataType::kFloat32 &&
           out.dtype() == input.dtype() && src.dtype() == input.dtype() &&
           index.dtype() == DataType::kInt32 && input.IsContiguous() &&
           index.IsContiguous() && src.IsContiguous() && out.IsContiguous();
  }
  Operator(const Tensor input, const Tensor index, const Tensor src,
           const int64_t dim, Tensor out)
      : Scatter(input, index, src, dim, out) {
    if (!supports(input, index, src, dim, out))
      throw std::invalid_argument(
          "Moore Scatter requires contiguous FP32 rows and I32 indices on "
          "dim=1");
  }
  void operator()(const Tensor input, const Tensor index, const Tensor src,
                  const int64_t dim, Tensor out) const override {
    if (!input.size(0)) return;
    moore_scatter_detail::ScatterRows<<<input.size(0), 256, 0,
                                        static_cast<musaStream_t>(stream_)>>>(
        static_cast<const float*>(input.data()),
        static_cast<const int32_t*>(index.data()),
        static_cast<const float*>(src.data()), static_cast<float*>(out.data()),
        input.size(1), index.size(1));
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore Scatter launch failed");
  }
  void operator()(const Tensor, const Tensor, const double, const int64_t,
                  Tensor) const override {
    throw std::invalid_argument(
        "Moore Scatter requires tensor source without reduction");
  }
  void operator()(const Tensor, const Tensor, const Tensor, const int64_t,
                  const std::string, Tensor) const override {
    throw std::invalid_argument(
        "Moore Scatter requires tensor source without reduction");
  }
  void operator()(const Tensor, const Tensor, const double, const int64_t,
                  const std::string, Tensor) const override {
    throw std::invalid_argument(
        "Moore Scatter requires tensor source without reduction");
  }
};
}  // namespace infini::ops
#endif

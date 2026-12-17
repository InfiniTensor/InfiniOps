#ifndef INFINI_OPS_MOORE_ARGMAX_KERNEL_H_
#define INFINI_OPS_MOORE_ARGMAX_KERNEL_H_

#include "base/argmax.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/ops/argmax/kernel.cuh"
#include "native/cuda/moore/runtime_.h"

namespace infini::ops {
template <>
class Operator<Argmax, Device::Type::kMoore> : public Argmax {
 public:
  static bool supports(const Tensor input, const std::optional<int64_t> dim,
                       bool keepdim, const Tensor out) {
    if ((input.ndim() != 1 && input.ndim() != 2) || keepdim ||
        (input.ndim() == 1 ? dim.has_value() : dim != 1) ||
        !input.IsContiguous() || !out.IsContiguous() ||
        input.device() != out.device() || out.dtype() != DataType::kInt64 ||
        (input.dtype() != DataType::kFloat32 &&
         input.dtype() != DataType::kFloat16 &&
         input.dtype() != DataType::kBFloat16))
      return false;
    const auto rows = input.ndim() == 2 ? input.size(0) : 1;
    return rows && rows <= INT_MAX && input.shape().back() &&
           input.shape().back() <= INT_MAX &&
           (input.ndim() == 1 ? out.ndim() == 0
                              : out.shape() == Tensor::Shape{rows});
  }

  Operator(const Tensor input, const std::optional<int64_t> dim, bool keepdim,
           Tensor out)
      : Argmax(input, dim, keepdim, out) {
    assert(supports(input, dim, keepdim, out));
    rows_ = input.ndim() == 2 ? input.size(0) : 1;
    width_ = input.shape().back();
    chunks_ = (width_ + moore_argmax_detail::kChunkWidth - 1) /
              moore_argmax_detail::kChunkWidth;
    if (chunks_ > 1)
      scratch_ = storage_.Allocate(rows_ * chunks_ *
                                   sizeof(moore_argmax_detail::Candidate));
  }

  bool capture_safe() const override { return true; }
  std::size_t workspace_size_in_bytes() const override {
    return chunks_ > 1
               ? rows_ * chunks_ * sizeof(moore_argmax_detail::Candidate)
               : 0;
  }

  void operator()(const Tensor input, const std::optional<int64_t> dim,
                  bool keepdim, Tensor out) const override {
    const auto stream = static_cast<musaStream_t>(stream_);
    auto partials = static_cast<moore_argmax_detail::Candidate*>(
        workspace_ ? workspace_ : scratch_);
    DispatchFunc<
        List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>>(
        input.dtype(),
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMoore, decltype(tag)::value>;
          auto values = static_cast<const T*>(input.data());
          auto indices = static_cast<int64_t*>(out.data());
          if (chunks_ == 1) {
            moore_argmax_detail::RowsKernel<<<rows_, 256, 0, stream>>>(
                values, indices, width_);
          } else {
            moore_argmax_detail::
                PartialsKernel<<<rows_ * chunks_, 256, 0, stream>>>(
                    values, partials, rows_, width_, chunks_);
            moore_argmax_detail::FinishKernel<<<rows_, 256, 0, stream>>>(
                partials, indices, rows_, chunks_);
          }
        },
        "Moore Argmax");
    assert(musaGetLastError() == musaSuccess);
  }

 private:
  size_t rows_, width_, chunks_;
  CudaDeviceBuffer<Runtime<Device::Type::kMoore>> storage_;
  void* scratch_{nullptr};
};
}  // namespace infini::ops
#endif

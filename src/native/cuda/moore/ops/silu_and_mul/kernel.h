#ifndef INFINI_OPS_MOORE_SILU_AND_MUL_KERNEL_H_
#define INFINI_OPS_MOORE_SILU_AND_MUL_KERNEL_H_

#include <cstdint>
#include <optional>
#include <utility>

// clang-format off
#include "native/cuda/moore/polyfills.cuh"
// clang-format on

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/mudnn_utils.h"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/silu_and_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<SiluAndMul, Device::Type::kMoore>
    : public CudaSiluAndMul<Runtime<Device::Type::kMoore>> {
  using Base = CudaSiluAndMul<Runtime<Device::Type::kMoore>>;
  using Type = musa::dnn::Tensor::Type;
  using Status = musa::dnn::Status;

 public:
  using Base::operator();

  Operator(const Tensor input, Tensor out) : Base(input, out) {
    if (!output_size_ || !is_input_contiguous_ || !is_out_contiguous_) return;

    Type type;
    switch (out_type_) {
      case DataType::kBFloat16:
        type = Type::BFLOAT16;
        break;
      case DataType::kFloat16:
        type = Type::HALF;
        break;
      case DataType::kFloat32:
        type = Type::FLOAT;
        break;
      default:
        return;
    }

    // Flatten only the leading dimensions. Each row is packed [gate, up].
    const int64_t rows = output_size_ / hidden_size_;
    const int64_t width = hidden_size_;
    auto& plan = plan_.emplace(input.device().index());
    if (!Supported(plan.input.SetType(type)) ||
        !Supported(plan.output.SetType(type)) ||
        !Supported(plan.input.SetNdInfo({rows, 2 * width})) ||
        !Supported(plan.output.SetNdInfo({rows, width})))
      plan_.reset();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, Tensor out) const override {
    // Cached instances can be called with different addresses and streams.
    const auto stream = static_cast<musaStream_t>(stream_);
    if (plan_ && Supported(plan_->handle.SetStream(stream)) &&
        Supported(plan_->input.SetAddr(input.data())) &&
        Supported(plan_->output.SetAddr(out.data())) &&
        Supported(plan_->op.Run(plan_->handle, plan_->output, plan_->input)))
      return;
    Base::operator()(input, out);
  }

 private:
  struct Plan {
    explicit Plan(int device) : handle(device) {}
    musa::dnn::Handle handle;
    musa::dnn::Tensor input, output;
    musa::dnn::SwiGlu op;
  };

  static bool Supported(Status status) {
    return moore::Supported(status, true);
  }

  mutable std::optional<Plan> plan_;
};

}  // namespace infini::ops

#endif

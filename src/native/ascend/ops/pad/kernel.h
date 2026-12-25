#ifndef INFINI_OPS_ASCEND_PAD_KERNEL_H_
#define INFINI_OPS_ASCEND_PAD_KERNEL_H_

#include <cmath>

#include "common/contract.h"
#include "common/op_utils/pad.h"
#include "native/ascend/error_.h"
#include "native/ascend/ops/copy/strided_copy.h"
#include "native/ascend/ops/fill/kernel.h"

namespace infini::ops {

template <>
class Operator<Pad, Device::Type::kAscend> : public Pad {
 public:
  static bool supports(const Tensor input, const std::vector<int64_t>& pad,
                       const std::string& mode, std::optional<double>,
                       Tensor out) {
    if (input.dtype() == DataType::kBFloat16 && ascend::IsAscend310P())
      return false;
    return constant_pad::Supports(Device::Type::kAscend, input, pad, mode, out);
  }

  Operator(const Tensor input, const std::vector<int64_t> pad,
           const std::string mode, const std::optional<double> value,
           Tensor out)
      : Pad(input, pad, mode, value, out) {
    if (!supports(input, pad, mode, value, out))
      INFINI_OPS_INVALID("Unsupported Ascend constant Pad layout");
    if (out.numel() != input.numel())
      fill_ = std::make_unique<FillOp>(out, value_, out);
    if (input.numel()) {
      source_ = ascend::AclTensorCache(input);
      interior_ =
          ascend::AclTensorCache(constant_pad::Interior(input, pad, out));
    }
  }

  void operator()(const Tensor input, const std::vector<int64_t> pad,
                  const std::string mode, const std::optional<double> value,
                  Tensor out) const override {
    const auto scalar = value.value_or(0.0);
    if (!supports(input, pad, mode, value, out) || pad != padding_ ||
        input.shape() != input_meta_.shape() ||
        input.strides() != input_meta_.strides() ||
        out.strides() != out_meta_.strides() ||
        input.dtype() != input_meta_.dtype() || input.device() != device_ ||
        (scalar != value_ && !(std::isnan(scalar) && std::isnan(value_))))
      INFINI_OPS_INVALID("Ascend Pad arguments changed after Make");
    // Both launches use the caller's stream. The prepared operators retain
    // their ACL descriptors and scalar storage across asynchronous calls.
    if (fill_) {
      fill_->set_stream(stream_);
      (*fill_)(out, value_, out);
    }
    if (input.numel()) {
      auto view = constant_pad::Interior(input, pad, out);
      ascend::CopyStrided(interior_.get(view.data()),
                          source_.get(const_cast<void*>(input.data())),
                          static_cast<aclrtStream>(stream_));
    }
  }

 private:
  using FillOp = Operator<Fill, Device::Type::kAscend>;
  std::unique_ptr<FillOp> fill_;
  ascend::AclTensorCache source_, interior_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_PAD_KERNEL_H_

#pragma once

#include <infini/ops/compat/generated.h>

#include "../../../providers/common/cuda_style/softmax/submission.h"

#include <cassert>

namespace infini::ops::compat {
template <class Backend, class Submission = cuda_style::SoftmaxSubmission<Backend>>
class LegacyCudaSoftmax final : public Softmax {
public:
  LegacyCudaSoftmax(Tensor input, std::int64_t dim, std::optional<DataType> dtype, Tensor out)
      : Softmax(input, dim, dtype, out), submission_(input, checked_axis(input, out), out) {}

  void operator()(Tensor input, std::int64_t, std::optional<DataType>, Tensor out) const override {
    submission_.run(static_cast<typename Backend::Stream>(stream_), input, out);
  }

private:
  std::size_t checked_axis([[maybe_unused]] const Tensor &input,
                           [[maybe_unused]] const Tensor &out) const {
    assert(input_shape_ == out_shape_ && "`Softmax` input and output shapes must match");
    assert(dim_ >= 0 && dim_ < static_cast<std::int64_t>(ndim_) && "`Softmax` dim out of range");
    assert(!dtype_ || *dtype_ == out_type_);
    assert(input_type_ == out_type_ && "`Softmax` native provider requires matching input and output dtypes");
    assert(input.device() == out.device() && "`Softmax` input and output devices must match");
    assert(!out.HasBroadcastDim() && "`Softmax` output must not have broadcasted dimensions");
    return static_cast<std::size_t>(dim_);
  }

  Submission submission_;
};
} // namespace infini::ops::compat

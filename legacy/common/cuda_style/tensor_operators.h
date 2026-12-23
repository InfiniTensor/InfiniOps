#pragma once

#include <infini/ops/compat/generated.h>

#include "../../../providers/common/cuda_style/add/submission.h"
#include "../../../providers/common/cuda_style/rms_norm/submission.h"

namespace infini::ops::compat {
template <class Backend, class Submission = cuda_style::AddSubmission<Backend>>
class LegacyCudaAdd final : public Add {
public:
  LegacyCudaAdd(Tensor input, Tensor other, double alpha, Tensor out)
      : Add(input, other, alpha, out),
        submission_(out, input_strides_, other_strides_,
                    is_input_contiguous_, is_other_contiguous_) {}

  LegacyCudaAdd(Tensor input, Tensor other, Tensor out)
      : LegacyCudaAdd(input, other, 1.0, out) {}

  void operator()(Tensor input, Tensor other, double alpha, Tensor out) const override {
    submission_.run(static_cast<typename Backend::Stream>(stream_), input.data(),
                    other.data(), out.data(), alpha);
  }

private:
  Submission submission_;
};

template <class Backend> class LegacyCudaRmsNorm : public RmsNorm {
public:
  LegacyCudaRmsNorm(Tensor input, Tensor weight, float eps, Tensor out)
      : RmsNorm(input, weight, eps, out), submission_(frozen_layout()) {}

  LegacyCudaRmsNorm(Tensor input, Tensor weight, Tensor out)
      : RmsNorm(input, weight, out), submission_(frozen_layout()) {}

  using RmsNorm::operator();

  void operator()(Tensor input, Tensor weight, float eps, Tensor out) const override {
    assert(input.dtype() == out.dtype());
    submission_.run(static_cast<typename Backend::Stream>(stream_), input, weight, eps, out);
  }

private:
  cuda_style::RmsNormLaunch frozen_layout() const {
    const auto batch_stride = [](const Tensor::Strides &strides) {
      return strides.size() > 1 ? strides[0] : 0;
    };
    const auto head_stride = [](const Tensor::Strides &strides) {
      return strides.size() > 1 ? strides[1] : strides[0];
    };
    return {
        nhead_, dim_, static_cast<std::uint32_t>(batch_size_ * nhead_),
        batch_stride(input_strides_), head_stride(input_strides_),
        batch_stride(out_strides_), head_stride(out_strides_),
        0};
  }

  cuda_style::RmsNormSubmission<Backend, true> submission_;
};
} // namespace infini::ops::compat

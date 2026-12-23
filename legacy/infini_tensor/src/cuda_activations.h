#pragma once

#include <infini/ops/compat/generated.h>

#include "../../../providers/common/cuda_style/gelu/submission.h"
#include "../../../providers/common/cuda_style/relu/submission.h"
#include "../../../providers/common/cuda_style/sigmoid/submission.h"
#include "../../../providers/common/cuda_style/silu/submission.h"

namespace infini::ops::compat {
template <class Backend> class LegacyCudaGelu final : public Gelu {
  static const Tensor &checked_input(const Tensor &input, [[maybe_unused]] const Tensor &out) {
    assert(input.shape() == out.shape() && "`Gelu` input and output shapes must match");
    assert(input.dtype() == out.dtype() && "`Gelu` input and output dtypes must match");
    assert(input.device() == out.device() && "`Gelu` input and output devices must match");
    assert(!out.HasBroadcastDim() && "`Gelu` output must not have broadcasted dimensions");
    return input;
  }

public:
  LegacyCudaGelu(Tensor input, std::string approximate, Tensor out)
      : Gelu(input, approximate, out), tanh_approximation_(approximate_ == "tanh"),
        submission_(checked_input(input, out), out) {}

  void operator()(Tensor input, [[maybe_unused]] std::string approximate, Tensor out) const override {
    assert(approximate == approximate_ && "`Gelu` attributes changed after descriptor creation");
    submission_.run(static_cast<typename Backend::Stream>(stream_), input, out,
                    {tanh_approximation_});
  }

private:
  const bool tanh_approximation_;
  cuda_style::GeluSubmission<Backend> submission_;
};

template <class Backend, class Submission = cuda_style::ReluSubmission<Backend>>
class LegacyCudaRelu final : public Relu {
public:
  LegacyCudaRelu(Tensor input, Tensor out) : Relu(input, out), submission_(input, out) {}

  void operator()(Tensor input, Tensor out) const override {
    submission_.run(static_cast<typename Backend::Stream>(stream_), input, out,
                    [&] { return NeedsInputCopy(input, out); });
  }

private:
  Submission submission_;
};

template <class Backend> class LegacyCudaSigmoid final : public Sigmoid {
  static const Tensor &checked_input(const Tensor &input, [[maybe_unused]] const Tensor &out) {
    assert(input.shape() == out.shape() && "`Sigmoid` input and output shapes must match");
    assert(input.dtype() == out.dtype() && "`Sigmoid` input and output dtypes must match");
    assert(input.device() == out.device() && "`Sigmoid` input and output devices must match");
    assert(!out.HasBroadcastDim() && "`Sigmoid` output must not have broadcasted dimensions");
    return input;
  }

public:
  LegacyCudaSigmoid(Tensor input, Tensor out)
      : Sigmoid(input, out), submission_(checked_input(input, out), out) {}

  void operator()(Tensor input, Tensor out) const override {
    submission_.run(static_cast<typename Backend::Stream>(stream_), input, out);
  }

private:
  cuda_style::SigmoidSubmission<Backend> submission_;
};

template <class Backend> class LegacyCudaSilu final : public Silu {
public:
  LegacyCudaSilu(Tensor input, Tensor out) : Silu(input, out), submission_(input, out) {}

  void operator()(Tensor input, Tensor out) const override {
    submission_.run(static_cast<typename Backend::Stream>(stream_), input, out);
  }

private:
  cuda_style::SiluSubmission<Backend> submission_;
};
} // namespace infini::ops::compat

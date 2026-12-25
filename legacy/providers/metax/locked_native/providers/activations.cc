#include <infini/ops/compat/generated.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../../../providers/common/cuda_style/gelu/submission.h"
#include "../../../../../providers/common/cuda_style/relu/submission.h"
#include "../../../../../providers/common/cuda_style/sigmoid/submission.h"

#include <cassert>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;

class MetaXGelu final : public Gelu {
  static const Tensor &checked_input(const Tensor &input, [[maybe_unused]] const Tensor &out) {
    assert(input.shape() == out.shape() && "`Gelu` input and output shapes must match");
    assert(input.dtype() == out.dtype() && "`Gelu` input and output dtypes must match");
    assert(input.device() == out.device() && "`Gelu` input and output devices must match");
    assert(!out.HasBroadcastDim() && "`Gelu` output must not have broadcasted dimensions");
    return input;
  }

public:
  MetaXGelu(Tensor input, std::string approximate, Tensor out)
      : Gelu(input, approximate, out), tanh_approximation_(approximate_ == "tanh"),
        submission_(checked_input(input, out), out) {}

  void operator()(Tensor input, [[maybe_unused]] std::string approximate, Tensor out) const override {
    assert(approximate == approximate_ && "`Gelu` attributes changed after descriptor creation");
    submission_.run(static_cast<Backend::Stream>(stream_), input, out, {tanh_approximation_});
  }

private:
  const bool tanh_approximation_;
  cuda_style::GeluSubmission<Backend> submission_;
};

class MetaXRelu final : public Relu {
public:
  MetaXRelu(Tensor input, Tensor out) : Relu(input, out), submission_(input, out) {}

  void operator()(Tensor input, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input, out,
                    [&] { return NeedsInputCopy(input, out); });
  }

private:
  cuda_style::ReluSubmission<Backend> submission_;
};

class MetaXSigmoid final : public Sigmoid {
  static const Tensor &checked_input(const Tensor &input, [[maybe_unused]] const Tensor &out) {
    assert(input.shape() == out.shape() && "`Sigmoid` input and output shapes must match");
    assert(input.dtype() == out.dtype() && "`Sigmoid` input and output dtypes must match");
    assert(input.device() == out.device() && "`Sigmoid` input and output devices must match");
    assert(!out.HasBroadcastDim() && "`Sigmoid` output must not have broadcasted dimensions");
    return input;
  }

public:
  MetaXSigmoid(Tensor input, Tensor out)
      : Sigmoid(input, out), submission_(checked_input(input, out), out) {}

  void operator()(Tensor input, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input, out);
  }

private:
  cuda_style::SigmoidSubmission<Backend> submission_;
};

template <class Operation, class Implementation, class Invocation>
void add_activation(sdk::Registry &registry, const char *name,
                    const char *provider_id) {
  compat::add_overload<Operation, Implementation, Invocation>(
      registry, name, provider_id, device, 0, compat::legacy_interface_only);
}

void register_activations(sdk::Registry &registry) {
  add_activation<Gelu, MetaXGelu, compat::GeluCanonicalMapping::Invocation>(
      registry, "Gelu", "pilot.metax.gelu.0");
  add_activation<Relu, MetaXRelu, compat::ReluCanonicalMapping::Invocation>(
      registry, "Relu", "pilot.metax.relu.0");
  add_activation<Sigmoid, MetaXSigmoid, compat::SigmoidCanonicalMapping::Invocation>(
      registry, "Sigmoid", "pilot.metax.sigmoid.0");
}
} // namespace

struct metax_pilot_activations final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_activations(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_activations)

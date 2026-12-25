#include <infini/ops/compat/generated.h>

#include "../../../providers/hygon/dtk/gelu/kernel.h"
#include "../../../providers/hygon/dtk/relu/kernel.h"
#include "../../../providers/hygon/dtk/sigmoid/kernel.h"
#include "../../../providers/hygon/dtk/silu/kernel.h"

#include <cassert>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;

class HygonGelu final : public Gelu {
  static const Tensor &checked_input(const Tensor &input, [[maybe_unused]] const Tensor &out) {
    assert(input.shape() == out.shape() && "`Gelu` input and output shapes must match");
    assert(input.dtype() == out.dtype() && "`Gelu` input and output dtypes must match");
    assert(input.device() == out.device() && "`Gelu` input and output devices must match");
    assert(!out.HasBroadcastDim() && "`Gelu` output must not have broadcasted dimensions");
    return input;
  }

public:
  HygonGelu(Tensor input, std::string approximate, Tensor out)
      : Gelu(input, approximate, out), tanh_approximation_(approximate_ == "tanh"),
        kernel_(hygon::prepare_gelu({checked_input(input, out), out})) {}

  std::size_t workspace_size_in_bytes() const override {
    return kernel_->workspace_size_in_bytes();
  }


  void operator()(Tensor input, [[maybe_unused]] std::string approximate, Tensor out) const override {
    assert(approximate == approximate_ && "`Gelu` attributes changed after descriptor creation");
    kernel_->execute(execution_context(out.device()), {input, out}, {tanh_approximation_});
  }

private:
  const bool tanh_approximation_;
  std::unique_ptr<sdk::Kernel<contracts::Gelu>> kernel_;
};

class HygonRelu final : public Relu {
public:
  HygonRelu(Tensor input, Tensor out)
      : Relu(input, out), kernel_(hygon::prepare_relu({input, out})) {}

  std::size_t workspace_size_in_bytes() const override {
    return kernel_->workspace_size_in_bytes();
  }


  void operator()(Tensor input, Tensor out) const override {
    kernel_->execute(execution_context(out.device()), {input, out}, {});
  }

private:
  std::unique_ptr<sdk::Kernel<contracts::Relu>> kernel_;
};

class HygonSigmoid final : public Sigmoid {
  static const Tensor &checked_input(const Tensor &input, [[maybe_unused]] const Tensor &out) {
    assert(input.shape() == out.shape() && "`Sigmoid` input and output shapes must match");
    assert(input.dtype() == out.dtype() && "`Sigmoid` input and output dtypes must match");
    assert(input.device() == out.device() && "`Sigmoid` input and output devices must match");
    assert(!out.HasBroadcastDim() && "`Sigmoid` output must not have broadcasted dimensions");
    return input;
  }

public:
  HygonSigmoid(Tensor input, Tensor out)
      : Sigmoid(input, out), kernel_(hygon::prepare_sigmoid({checked_input(input, out), out})) {}

  std::size_t workspace_size_in_bytes() const override {
    return kernel_->workspace_size_in_bytes();
  }


  void operator()(Tensor input, Tensor out) const override {
    kernel_->execute(execution_context(out.device()), {input, out}, {});
  }

private:
  std::unique_ptr<sdk::Kernel<contracts::Sigmoid>> kernel_;
};

class HygonSilu final : public Silu {
public:
  HygonSilu(Tensor input, Tensor out)
      : Silu(input, out), kernel_(hygon::prepare_silu({input, out})) {}

  std::size_t workspace_size_in_bytes() const override {
    return kernel_->workspace_size_in_bytes();
  }


  void operator()(Tensor input, Tensor out) const override {
    kernel_->execute(execution_context(out.device()), {input, out}, {});
  }

private:
  std::unique_ptr<sdk::Kernel<contracts::Silu>> kernel_;
};

template <class Operation, class Implementation, class Invocation>
void add_activation(sdk::Registry &registry, const char *name,
                    const char *provider_id) {
  compat::add_overload<Operation, Implementation, Invocation>(
      registry, name, provider_id, device, 0, compat::legacy_interface_only);
}

void register_activations(sdk::Registry &registry) {
  add_activation<Gelu, HygonGelu, compat::GeluOverload0>(
      registry, "Gelu", "pilot.hygon.gelu.0");
  add_activation<Relu, HygonRelu, compat::ReluOverload0>(
      registry, "Relu", "pilot.hygon.relu.0");
  add_activation<Sigmoid, HygonSigmoid, compat::SigmoidOverload0>(
      registry, "Sigmoid", "pilot.hygon.sigmoid.0");
  add_activation<Silu, HygonSilu, compat::SiluOverload0>(
      registry, "Silu", "pilot.hygon.silu.0");
}
} // namespace

struct hygon_pilot_activations final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_activations(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_pilot_activations)

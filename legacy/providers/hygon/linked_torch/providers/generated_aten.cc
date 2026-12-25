#include <infini/ops/compat/generated.h>

#include "../../../../../providers/hygon/dtk/linked_torch/tensor_view.h"

// Keep the fixed declaration roots visible to the provenance importer. The
// old implementation .cc files are reference-only; computation is provider-owned.
#include "torch/argmax/argmax.h"
#include "torch/cat/cat.h"
#include "torch/fill/fill.h"
#include "torch/gelu/gelu.h"
#include "torch/mul/mul.h"
#include "torch/relu/relu.h"
#include "torch/sigmoid/sigmoid.h"
#include "torch/silu/silu.h"
#include "torch/softmax/softmax.h"
#include "slot8_adapters.h"

#include <optional>
#include <utility>

namespace {
using namespace infini::ops;
constexpr std::size_t slot = 8;

using FrozenHygonMul = Operator<Mul, Device::Type::kHygon, slot>;

class HygonStreamMul final : public FrozenHygonMul {
public:
  using FrozenHygonMul::FrozenHygonMul;

  void operator()(Tensor input, Tensor other, Tensor out) const override {
    submit(input, other, out);
  }

  void operator()(Tensor input, double other, Tensor out) const override {
    submit(input, other, out);
  }

private:
  template <class Other>
  void submit(Tensor &input, Other &other, Tensor &out) const {
    // The frozen Hygon wrapper uses Torch's current stream for both ATen calls.
    std::optional<c10::hip::HIPStreamGuard> guard;
    if (stream_)
      guard.emplace(hygon::linked_torch::stream(execution_context(out.device())));
    FrozenHygonMul::operator()(std::move(input), std::move(other), std::move(out));
  }
};

template <Device::Type DeviceType, class Key, class... Overloads>
void register_slot(sdk::Registry &registry, const char *name,
                   const std::string &id) {
  using Frozen = Operator<Key, DeviceType, slot>;
  (compat::add_overload<Key, Frozen, Overloads>(
       registry, name, id, DeviceType, slot, compat::legacy_interface_only),
   ...);
}

template <class Key, class... Overloads>
void register_for_both_devices(sdk::Registry &registry, const char *name,
                              const char *op) {
  register_slot<Device::Type::kCpu, Key, Overloads...>(
      registry, name, std::string("cpu.aten.") + op);
  register_slot<Device::Type::kHygon, Key, Overloads...>(
      registry, name, std::string("hygon.aten.") + op);
}

void register_generated_aten(sdk::Registry &registry) {
  register_for_both_devices<Argmax, compat::ArgmaxOverload0>(registry, "Argmax", "argmax");
  register_for_both_devices<Cat, compat::CatOverload0>(registry, "Cat", "cat");
  register_for_both_devices<Fill, compat::FillOverload0, compat::FillOverload1>(registry, "Fill", "fill");
  register_for_both_devices<Gelu, compat::GeluOverload0>(registry, "Gelu", "gelu");
  register_slot<Device::Type::kCpu, Mul, compat::MulOverload0, compat::MulOverload1>(
      registry, "Mul", "cpu.aten.mul");
  compat::add_overload<Mul, HygonStreamMul, compat::MulOverload0>(
      registry, "Mul", "hygon.aten.mul", Device::Type::kHygon, slot,
      compat::legacy_interface_only);
  compat::add_overload<Mul, HygonStreamMul, compat::MulOverload1>(
      registry, "Mul", "hygon.aten.mul", Device::Type::kHygon, slot,
      compat::legacy_interface_only);
  register_for_both_devices<Relu, compat::ReluOverload0>(registry, "Relu", "relu");
  register_for_both_devices<Sigmoid, compat::SigmoidOverload0>(registry, "Sigmoid", "sigmoid");
  register_for_both_devices<Silu, compat::SiluOverload0>(registry, "Silu", "silu");
  register_for_both_devices<Softmax, compat::SoftmaxOverload0>(registry, "Softmax", "softmax");
}
} // namespace

struct hygon_aten_fixed_generated final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_generated_aten(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_aten_fixed_generated)

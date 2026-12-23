#include "../../../../providers/hygon/dtk/common/activation.h"

#include <infini/ops/contracts/gelu.h>
#include <infini/ops/contracts/sigmoid.h>
#include <infini/ops/contracts/silu.h>

#include <array>
#include <iostream>
#include <stdexcept>

namespace {
using namespace infini::ops;

struct ProbeRuntime {
  static constexpr auto kDeviceType = Device::Type::kHygon;
  static constexpr auto kSuccess = 0;
  static inline int current = 0;
  static inline int submissions = 0;
  static int GetDevice(int *device) {
    *device = current;
    return kSuccess;
  }
};

template <class Contract> class ProbePlan final : public sdk::Kernel<Contract> {
public:
  explicit ProbePlan(const typename Contract::Args &) {}
  void execute(const Context &, const typename Contract::Args &,
               const typename Contract::Attrs &) override {
    ++ProbeRuntime::submissions;
  }
};

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <class Contract>
void check_qualified(sdk::Registry &registry, const Context &context,
                     const typename Contract::Args &args, const char *physical_id) {
  hygon::add_activation<Contract, ProbeRuntime, ProbePlan<Contract>>(registry, physical_id);
  registry.freeze();
  auto plan = registry.prepare<Contract>(context, args, {});
  require(plan.provider_id() == std::string(physical_id) + ":" + Contract::hash,
          "typed activation default must use the preserved ID");
  require(!plan.capture_safe(), "Hygon activation capture remains unqualified");

  ProbeRuntime::current = 1;
  require(!registry.can_prepare<Contract>(context, args, {}),
          "preparation must reject another current device");
  bool rejected = false;
  try {
    plan.run(context, args);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "execution must check device ownership again");
  ProbeRuntime::current = 0;
  plan.run(context, args);
}
} // namespace

int main() {
  using contracts::Gelu;
  using contracts::Sigmoid;
  using contracts::Silu;
  const Device device(ProbeRuntime::kDeviceType, 0);
  const Context context(device);
  std::array<float, 8> input{}, output{};
  const Tensor x(input.data(), {2, 2}, DataType::kFloat32, device, {3, 1});
  const Tensor y(output.data(), {2, 2}, DataType::kFloat32, device, {3, 1});
  const Tensor partial(input.data() + 1, {2, 2}, DataType::kFloat32, device, {3, 1});
  sdk::Registry gelu, sigmoid, silu;
  check_qualified<Gelu>(gelu, context, {x, y}, "pilot.hygon.gelu.0");
  check_qualified<Sigmoid>(sigmoid, context, {x, y}, "pilot.hygon.sigmoid.0");
  check_qualified<Silu>(silu, context, {x, x}, "pilot.hygon.silu.0");
  require(ProbeRuntime::submissions == 3, "only owning-device calls may submit");
  require(!gelu.can_prepare<Gelu>(context, {x, x}, {}) &&
              !sigmoid.can_prepare<Sigmoid>(context, {x, x}, {}),
          "GELU and Sigmoid require disjoint storage");
  require(!silu.can_prepare<Silu>(context, {x, partial}, {}),
          "SiLU accepts exact aliases and rejects partial overlap");
  constexpr auto max_elements = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  require(bool(hygon::qualify_activation<ProbeRuntime>(context, max_elements)) &&
              !hygon::qualify_activation<ProbeRuntime>(context, max_elements + 1),
          "qualification must enforce the kernel index boundary");
  std::cout << "HYGON_UNARY_ACTIVATION_QUALIFICATION_PASSED\n";
}

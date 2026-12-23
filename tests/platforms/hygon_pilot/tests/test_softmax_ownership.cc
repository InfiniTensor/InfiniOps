#include "../../../../providers/hygon/dtk/softmax/qualification.h"

#include <infini/ops/contracts/softmax.h>
#include <infini/ops/provider_sdk.h>

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Softmax;

struct RuntimeProbe {
  inline static int current_device = -1;
  inline static bool query_failed = true;
  inline static constexpr int kSuccess = 0;

  static int GetDevice(int *current) {
    *current = current_device;
    return query_failed ? 1 : kSuccess;
  }
};

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <class Run>
void require_rejection(Run run, const char *reason) {
  try {
    run();
  } catch (const std::invalid_argument &error) {
    require(std::string(error.what()) == reason, "unexpected rejection reason");
    return;
  }
  throw std::runtime_error("unsafe Softmax path was accepted");
}

class SubmissionProbe final : public sdk::Kernel<Contract> {
public:
  explicit SubmissionProbe(int &submitted) : submitted_(submitted) {}
  void execute(const Context &, const Contract::Args &,
               const Contract::Attrs &) override {
    ++submitted_;
  }

private:
  int &submitted_;
};
} // namespace

int main() {
  try {
    constexpr auto device_type = Device::Type::kHygon;
    const Device device(device_type, 3);
    const Context context(device);
    std::array<float, 4> input{}, output{};
    const Tensor x(input.data(), {2, 2}, DataType::kFloat32, device);
    const Tensor y(output.data(), {2, 2}, DataType::kFloat32, device);
    const Contract::Args args{x, y};
    auto unsupported = hygon::qualify_softmax<RuntimeProbe>(context, args, {2});
    require(!unsupported && unsupported.reason == "Hygon Softmax axis is out of range",
            "invalid axis should be rejected before querying the device");
    const Tensor wide_input(input.data(), {65536, 65536, 1}, DataType::kFloat32, device);
    const Tensor wide_out(output.data(), {65536, 65536, 1}, DataType::kFloat32, device);
    unsupported = hygon::qualify_softmax<RuntimeProbe>(context, {wide_input, wide_out}, {-1});
    require(!unsupported && unsupported.reason == "Hygon Softmax exceeds the row grid limit",
            "overflowing the two-dimensional row grid must be rejected before preparation");
    int allocated = 0, submitted = 0;
    sdk::Provider<Contract> provider{
        "test.hygon.softmax.owner", Contract::hash,
        hygon::qualify_softmax<RuntimeProbe>,
        [&](const Context &, const Contract::Args &, const Contract::Attrs &) {
          ++allocated;
          return std::make_unique<SubmissionProbe>(submitted);
        }};
    provider.device = device_type;
    sdk::Registry registry;
    registry.add<Contract>(std::move(provider));
    registry.set_default<Contract>(device_type, "test.hygon.softmax.owner");
    registry.freeze();

    require_rejection([&] { registry.prepare<Contract>(context, args, {}); },
                      "Hygon Softmax could not query the current device");
    RuntimeProbe::query_failed = false;
    require_rejection([&] { registry.prepare<Contract>(context, args, {}); },
                      "Hygon Softmax could not query the current device");
    RuntimeProbe::current_device = 0;
    require(!registry.can_prepare<Contract>(context, args, {}),
            "misplaced metadata preparation must be unavailable");
    require_rejection([&] { registry.prepare<Contract>(context, args, {}); },
                      "Hygon Softmax requires its owning device");
    require(allocated == 0 && submitted == 0,
            "unsafe preparation did not create a kernel");

    RuntimeProbe::current_device = 3;
    auto plan = registry.prepare<Contract>(context, args, {});
    require(allocated == 1 && submitted == 0, "safe preparation creates one kernel");
    plan.run(context, args);
    RuntimeProbe::current_device = 0;
    require_rejection([&] { plan.run(context, args); },
                      "Hygon Softmax requires its owning device");
    require(allocated == 1 && submitted == 1,
            "wrong-device execution did not reprepare or submit");
    RuntimeProbe::current_device = 3;
    plan.run(context, args);
    require(allocated == 1 && submitted == 2,
            "same plan still works after restoring the owner device");
    std::cout << "HYGON_SOFTMAX_PREPARE_AND_RUN_OWNERSHIP_PASSED\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

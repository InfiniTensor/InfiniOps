#include "../../../../providers/hygon/dtk/copy/qualification.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Copy;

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
  throw std::runtime_error("unsafe Copy path was accepted");
}

class SubmissionProbe final : public sdk::Kernel<Contract> {
public:
  explicit SubmissionProbe(const void *&last_out) : last_out_(last_out) {}
  void execute(const Context &, const Contract::Args &args,
               const Contract::Attrs &) override {
    last_out_ = args.out.data();
  }

private:
  const void *&last_out_;
};
} // namespace

int main() {
  try {
    constexpr auto device_type = Device::Type::kHygon;
    const Device device(device_type, 3);
    const Context context(device);
    std::array<float, 257> input{}, output{}, rebound{};
    const Tensor x(input.data(), {2, 3}, DataType::kFloat32, device, {4, 1});
    const Tensor y(output.data(), {2, 3}, DataType::kFloat32, device, {4, 1});
    const Tensor next(rebound.data(), {2, 3}, DataType::kFloat32, device, {4, 1});
    const Contract::Args args{x, y};
    require(!x.IsContiguous() && !y.IsContiguous(), "copy requires native metadata");

    int current = -1, max_threads = 256, max_grid_x = 1;
    int launch_checks = 0, preparations = 0;
    const void *last_out = nullptr;
    sdk::Provider<Contract> provider{
        "test.hygon.copy.owner", Contract::hash,
        [&](const Context &ctx, const Contract::Args &call, const Contract::Attrs &) {
          return hygon::qualify_copy(ctx, call, current);
        },
        [&](const Context &, const Contract::Args &call, const Contract::Attrs &) {
          ++launch_checks;
          hygon::require_copy_launch_limits(call.out.numel(), max_threads, max_grid_x);
          ++preparations;
          return std::make_unique<SubmissionProbe>(last_out);
        }};
    provider.device = device_type;
    sdk::Registry registry;
    registry.add<Contract>(std::move(provider));
    registry.set_default<Contract>(device_type, "test.hygon.copy.owner");
    registry.freeze();

    constexpr auto owner_reason = "Hygon Copy requires its owning device";
    require_rejection([&] { registry.prepare<Contract>(context, args, {}); }, owner_reason);
    current = 0;
    require(!registry.can_prepare<Contract>(context, args, {}), "wrong device advertised Copy");
    require_rejection([&] { registry.prepare<Contract>(context, args, {}); }, owner_reason);
    require(launch_checks == 0 && preparations == 0 && !last_out,
            "wrong-device preparation did not check launch limits or allocate");
    current = 3;
    max_grid_x = 0;
    require_rejection([&] { registry.prepare<Contract>(context, args, {}); },
                      "Hygon Copy requires valid device launch limits");
    max_grid_x = 1;

    const auto contiguous_args = [&](std::size_t count) -> Contract::Args {
      return {Tensor(input.data(), {count}, DataType::kFloat32, device),
              Tensor(output.data(), {count}, DataType::kFloat32, device)};
    };
    for (const int block : {128, 256}) {
      max_threads = block;
      registry.prepare<Contract>(context, contiguous_args(block), {});
      require_rejection([&] { registry.prepare<Contract>(context, contiguous_args(block + 1), {}); },
                        "Hygon Copy exceeds the native grid range");
    }
    require(launch_checks == 5 && preparations == 2 && !last_out,
            "ineligible launch limits must be rejected before native construction");

    auto plan = registry.prepare<Contract>(context, args, {});
    plan.run(context, args);
    require(launch_checks == 6 && preparations == 3 && last_out == output.data(),
            "owning device must submit without a repeated launch-limits query");
    current = 0;
    const Contract::Args rebound_args{x, next};
    require_rejection([&] { plan.run(context, rebound_args); }, owner_reason);
    require(launch_checks == 6 && preparations == 3 && last_out == output.data(),
            "wrong device must not query launch limits or submit");
    current = 3;
    plan.run(context, rebound_args);
    require(launch_checks == 6 && preparations == 3 && last_out == rebound.data(),
            "same plan reuses rebound storage without a launch-limits query");
    std::cout << "HYGON_COPY_PREPARE_AND_RUN_OWNERSHIP_PASSED\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

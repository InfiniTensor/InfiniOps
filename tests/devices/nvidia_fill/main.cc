#include <infini/ops/build_config.h>
#include <infini/ops/contracts/fill.h>
#include <infini/ops/testing/output_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <iostream>

namespace infini::ops::testing {
template <class Invoke>
void run_nvidia_fill_case(const OutputCase &fixture, double value, Invoke invoke) {
  using namespace verification::cuda_fixture;
  Buffer output(fixture.initial);
  const Tensor out(output.data.get(), fixture.shape, DataType::kFloat32,
                   Device(Device::Type::kNvidia, 0),
                   suite_strides(fixture.shape, fixture.strides));
  invoke(value, out);
  checked(cudaStreamSynchronize(nullptr));
  require(output.read() == fixture.expected, "Fill differs from the shared scalar fixture");
}
} // namespace infini::ops::testing

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Fill;

void exercise_graph(Context context) {
  const std::vector<float> initial(6, -37.F);
  const std::vector<float> modern_expected{2.5F, 2.5F, -37.F, 2.5F, 2.5F, -37.F};
  Buffer original(initial), rebound(initial);
  const Tensor x(original.data.get(), {2, 2}, DataType::kFloat32, context.device, {3, 1});
  const Tensor y(rebound.data.get(), {2, 2}, DataType::kFloat32, context.device, {3, 1});
  auto plan = functional::prepare_fill(context, x, {2.5});
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "strided scalar Fill lost its prepared Graph capability");

  Stream stream;
  context.stream = stream.handle;
  verify_single_kernel_graph(stream.handle, rebound, initial, modern_expected, [&] {
    plan.run(context, {y});
  });

#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Fill::DefaultConfig(context.device.type());
  require(config.implementation_index() == 0 && Fill::CanMake(config, x, 2.5, x) &&
              !Fill::CanMake(config, x, x, x),
          "legacy Fill changed its scalar-only slot qualification");
  auto legacy = Fill::Make(config, x, 2.5, x);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy scalar Fill lost its Graph capability");
  Handle handle;
  handle.set_stream(context.stream);
  const std::vector<float> legacy_expected{-2.5F, -2.5F, -37.F, -2.5F, -2.5F, -37.F};
  verify_single_kernel_graph(stream.handle, rebound, initial, legacy_expected, [&] {
    (*legacy)(handle, y, -2.5, y);
  });
#endif
  require(original.read() == initial, "Fill wrote the address used only during preparation");
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.fill.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.fill";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "wrong NVIDIA Fill provider ID");
#include "cases.inc"
    exercise_graph(Context(Device(device, 0)));
    std::cout << "NVIDIA_FILL_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

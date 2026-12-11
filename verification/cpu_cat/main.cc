#include <infini/ops/build_config.h>
#include <infini/ops/contracts/cat.h>
#include <infini/ops/testing/cpu_tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include <iostream>

namespace {
using namespace infini::ops;

void verify_legacy_axis() {
#if INFINIOPS_ENABLE_LM_COMPAT
  const Device device(Device::Type::kCpu);
  std::vector<int> lhs{1, 3}, rhs{2, 4}, output(4);
  std::vector<Tensor> inputs{
      Tensor(lhs.data(), {2, 1}, DataType::kInt32, device),
      Tensor(rhs.data(), {2, 1}, DataType::kInt32, device)};
  const Tensor out(output.data(), {2, 2}, DataType::kInt32, device);
  const auto config = Cat::DefaultConfig(device.type());
  auto plan = Cat::Make(config, inputs, -1, out);
  Handle handle;
  (*plan)(handle, inputs, 0, out);
  if (output != std::vector<int>{1, 2, 3, 4})
    throw std::runtime_error("legacy Cat execution did not use its prepared axis");
  std::cout << "CPU_CAT_LEGACY_PREPARED_AXIS_PASS\n";
#endif
}
} // namespace

int main() {
  try {
    using namespace infini::ops;
    const auto &registry = sdk::global_registry();
#include "cases.inc"
    std::cout << "CPU_CAT_SHARED_PASS\n";
    verify_legacy_axis();
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

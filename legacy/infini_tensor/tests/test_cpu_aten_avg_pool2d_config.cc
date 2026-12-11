#include <infini/ops.h>

#include <array>

int main() {
  using namespace infini::ops;
  const auto cpu = Device::Type::kCpu;
  std::array<float, 4> source{1, 2, 3, 4};
  float output = 0;
  const Tensor input(source.data(), {1, 1, 2, 2}, DataType::kFloat32, Device(cpu));
  const Tensor out(&output, {1, 1, 1, 1}, DataType::kFloat32, Device(cpu));
  const std::vector<std::int64_t> kernel{2, 2}, stride{1, 1}, padding{0, 0};
  if (AvgPool2d::active_implementation_indices(cpu) != std::vector<std::size_t>{8})
    return 1;
  const auto supported = [&](const Config &config) {
    return AvgPool2d::CanMake(config, input, kernel, stride, padding,
                              false, true, std::nullopt, out);
  };
  if (supported(Config{}) || supported(Config::Automatic()))
    return 2;
  Config slot;
  slot.set_implementation_index(8);
  if (!supported(slot))
    return 3;
  auto plan = AvgPool2d::Make(slot, input, kernel, stride, padding,
                               false, true, std::nullopt, out);
  if (plan->capture_safe() || plan->workspace_size_in_bytes() != 0)
    return 4;
  (*plan)(Handle{}, input, kernel, stride, padding, false, true, std::nullopt, out);
  return output == 2.5f ? 0 : 5;
}

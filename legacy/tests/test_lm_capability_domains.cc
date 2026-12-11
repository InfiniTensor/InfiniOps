// Same-source public protocol test. Metadata-only inputs for absent routes are
// never submitted; no CUDA runtime or device allocations are needed here.
#include <infini/ops.h>

#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

using namespace infini::ops;
namespace {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class Function>
void invalid(Function function, const std::string &message) {
  try {
    function();
  } catch (const std::invalid_argument &error) {
    require(typeid(error) == typeid(std::invalid_argument),
            "public factory changed the exact exception type");
    require(error.what() == message, "public factory changed error text");
    return;
  }
  throw std::runtime_error("missing factory rejection");
}
struct CountingConfig : Config {
  std::shared_ptr<int> clones = std::make_shared<int>(0);
  std::unique_ptr<Config> Clone() const override {
    ++*clones;
    return std::make_unique<CountingConfig>(*this);
  }
};
int assertions = 0;
template <class Key, class... Args>
void absent(const char *label, Device::Type device, bool enabled,
            const Args &...args) {
  const Handle handle;
  // In the fixed source ActiveDevices<Key> ignores Key and filters only the
  // globally enabled RT devices. An empty operator/device slot list therefore
  // rejects explicit slots, whereas AUTO returns false from CanMake.
  for (const auto slot :
       {std::size_t{0}, Config::kAutomaticImplementation, std::size_t{913}}) {
    CountingConfig config;
    config.set_implementation_index(slot);
    const bool automatic = slot == Config::kAutomaticImplementation;
    if (!enabled || automatic)
      require(!Key::CanMake(config, args...), "absent route became supported");
    else
      invalid([&] { (void)Key::CanMake(config, args...); },
              "requested operator implementation is not active");
    ++assertions;
    const std::string message =
        !enabled ? "operator device is not enabled"
        : automatic
            ? "no active operator implementation supports these parameters"
            : "requested operator implementation is not active";
    invalid([&] { (void)Key::Make(config, args...); }, message);
    ++assertions;
    invalid([&] { Key::Call(handle, config, args...); }, message);
    ++assertions;
    require(*config.clones == 0,
            "absent route cloned configuration before rejecting");
  }
  invalid([&] { (void)Key::DefaultConfig(device); },
          enabled ? "operator has no active implementation for this device"
                  : "operator device is not enabled");
  ++assertions;
  std::cout << "PASS " << label << " checks=10 config_clones=0\n";
}
} // namespace

int main() {
  try {
    constexpr bool nvidia_enabled = DeviceEnabled<Device::Type::kNvidia>::value;
    constexpr bool cpu_enabled = DeviceEnabled<Device::Type::kCpu>::value;
    constexpr bool other_enabled =
        DeviceEnabled<Device::Type::kCambricon>::value;
    std::vector<float> input{1, 2, 3, 4}, output(4, -77);
    const Device cpu(Device::Type::kCpu), nvidia(Device::Type::kNvidia),
        disabled(Device::Type::kCambricon);
    const Tensor c(input.data(), {2, 2}, DataType::kFloat32, cpu),
        co(output.data(), {2, 2}, DataType::kFloat32, cpu),
        n(input.data(), {2, 2}, DataType::kFloat32, nvidia),
        no(output.data(), {2, 2}, DataType::kFloat32, nvidia),
        d(input.data(), {2, 2}, DataType::kFloat32, disabled),
        dout(output.data(), {2, 2}, DataType::kFloat32, disabled);
    absent<Copy>("copy_cpu", cpu.type(), cpu_enabled, c, false, co);
    absent<RowL2Normalize>("row_l2_nvidia", nvidia.type(), nvidia_enabled, n,
                           1e-5, no);
    const std::vector<int64_t> size{2, 2};
    const std::optional<double> scale;
    const Tensor bc(input.data(), {1, 1, 2, 2}, DataType::kFloat32, cpu),
        bco(output.data(), {1, 1, 2, 2}, DataType::kFloat32, cpu),
        bn(input.data(), {1, 1, 2, 2}, DataType::kFloat32, nvidia),
        bno(output.data(), {1, 1, 2, 2}, DataType::kFloat32, nvidia);
    absent<UpsampleBicubic2d>("bicubic_cpu_api_only", cpu.type(), cpu_enabled,
                              bc, size, false, scale, scale, bco);
    absent<UpsampleBicubic2d>("bicubic_nvidia_api_only", nvidia.type(),
                              nvidia_enabled, bn, size, false, scale, scale,
                              bno);
    absent<Add>("add_absent_other_device", disabled.type(), other_enabled, d, d,
                1.0, dout);
    require(assertions == 50, "capability case inventory changed");
    for (auto value : output)
      require(value == -77, "unsupported route wrote output");
    require(input == std::vector<float>({1, 2, 3, 4}),
            "unsupported route wrote input");
    std::cout << "PASS capability_protocol_checks=50 executed_kernels=0 "
                 "sdk_qualified=false\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}

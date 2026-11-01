#include <infini/ops.h>
#include <iostream>
#include <stdexcept>
#include <string>
using namespace infini::ops;
template<class Key>
bool check(const char *name, Device::Type device, const char *expected) {
  std::string result;
  try {
    const auto config = Key::DefaultConfig(device);
    result = "accepted index " + std::to_string(config.implementation_index());
  } catch(const std::invalid_argument &error) {
    result = error.what();
  } catch(const std::exception &error) {
    result = "wrong exception: " + std::string(error.what());
  }
  const bool matched = result == expected;
  std::cout << name << '\t' << result << '\t' << (matched ? "MATCH" : "MISMATCH") << '\n';
  return matched;
}
int main() {
  const bool disabled = check<Add>("Add/Cambricon", Device::Type::kCambricon,
                                   "operator device is not enabled");
  const bool absent = check<UpsampleBicubic2d>(
      "UpsampleBicubic2d/NVIDIA", Device::Type::kNvidia,
      "operator has no active implementation for this device");
  return disabled && absent ? 0 : 1;
}

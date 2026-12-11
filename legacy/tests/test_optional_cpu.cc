#include <infini/ops.h>

#include <array>
#include <stdexcept>

int main() {
  using namespace infini::ops;
  const auto cpu = Device::Type::kCpu;
  if (!Add::active_implementation_indices(cpu).empty())
    return 1;

  std::array<float, 1> storage{7};
  const Tensor tensor(storage.data(), {1}, DataType::kFloat32, Device(cpu));
  if (Add::CanMake(Config{}, tensor, tensor, tensor))
    return 2;
  try {
    Add::Call(tensor, tensor, tensor);
    return 3;
  } catch (const std::invalid_argument &) {
    return storage[0] == 7 ? 0 : 4;
  }
}

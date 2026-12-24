#include "common/cuda_style/causal_conv1d/domain.h"

#include <stdexcept>

using namespace infini::ops;
using namespace infini::ops::cuda_style::causal_conv;

static_assert(history_fits(std::numeric_limits<std::int64_t>::max() - 3));
static_assert(!history_fits(std::numeric_limits<std::int64_t>::max() - 2));
static_assert(grid_fits(std::numeric_limits<int>::max() - 1, 65535));
static_assert(!grid_fits(std::numeric_limits<int>::max(), 65535));
static_assert(!grid_fits(1, 65536));

int main() {
  const Device device(Device::Type::kCpu);
  const Tensor x(nullptr, {1, 6, 8}, DataType::kFloat32, device);
  const Tensor weight(nullptr, {8, 1, 4}, DataType::kFloat32, device);
  const Tensor short_weight(nullptr, {8, 1, 3}, DataType::kFloat32, device);
  const Tensor cu(nullptr, {4}, DataType::kInt32, device);
  const Tensor strided(nullptr, {3}, DataType::kInt64, device, {2});
  if (request_count(x, {}) != 1 || request_count(x, cu) != 3 ||
      !qualify_geometry(x, weight, cu, {}, {}) || qualify_geometry(x, short_weight, cu, {}, {}) ||
      qualify_geometry(x, weight, strided, {}, {}) || qualify_geometry(x, weight, cu, strided, {}) ||
      qualify_geometry(x, weight, cu, {}, strided))
    throw std::runtime_error("causal convolution indexing limits changed");
}

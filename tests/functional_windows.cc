#include <infini/ops/rules/functional_windows.h>
#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using namespace infini::ops::rules::functional_metadata;

Tensor shape(const Sizes &dims) {
  static float storage[4096];
  return Tensor(storage, dims, DataType::kFloat32, Device(Device::Type::kCpu));
}

void require(bool ok) {
  if (!ok) throw std::runtime_error("unexpected spatial metadata decision");
}

void test_windows() {
  std::size_t n;
  require(window_length(3, 2, 2, 1, 1, n, true) && n == 2);
  require(window_length(8, 3, 2, 1, 2, n) && n == 3);
  require(window_length(3, 3, 2, 1, 2, n, false, true, 1) && n == 8);
  require(!window_length(4, 3, 0, 0, 1, n));
  require(!window_length(4, 3, 1, 0, 1, n, false, true, 1));
  require(!window_length(5, 4, 1, 0, std::numeric_limits<std::int64_t>::max(), n));
  require(pool(shape({2, 3, 7}), shape({2, 3, 4}), 1, {2}, {}, {0}, {1}, true));
  require(!pool(shape({2, 3, 7}), shape({2, 3, 4}), 1, {2}, {}, {0}, {1}, false));
}

void test_convolutions() {
  const auto x = shape({2, 4, 11, 13}), weight = shape({6, 2, 3, 3});
  const auto y = shape({2, 6, 5, 6});
  require(convolution(x, weight, shape({6}), y, {2}, Axes{1}, {2}, 2, false, {0}, 2));
  require(!convolution(x, weight, shape({4}), y, {2}, Axes{1}, {2}, 2, false, {0}, 2));
  require(!convolution(x, weight, {}, y, {2}, Axes{1}, {2}, 1, false, {0}, 2));
  require(convolution(y, weight, {}, x, {2}, Axes{1}, {2}, 2, true, {0}, 2));
  require(convolution(x, weight, {}, shape({2, 6, 11, 13}), {1}, "same", {1}, 2, false, {0}, 2));
  require(!convolution(x, weight, {}, x, {2}, "same", {1}, 2, false, {0}, 2));
}

void test_geometry() {
  auto x = shape({1, 3, 5, 4});
  require(columns(x, shape({1, 12, 12}), {2, 2}, {1, 1}, {0, 0}, {1, 1}, {}));
  require(columns(shape({1, 12, 12}), x, {2, 2}, {1, 1}, {0, 0}, {1, 1}, {5, 4}));
  require(!columns(x, shape({1, 12, 11}), {2, 2}, {1, 1}, {0, 0}, {1, 1}, {}));
  require(padded(x, shape({1, 3, 5, 6}), {1, 1}, "constant", 0));
  require(!padded(x, x, {std::numeric_limits<std::int64_t>::min(), 0}, "constant", 0));
  require(!padded(x, shape({1, 3, 5, 8}), {4, 0, 0, 0}, "reflect", 2));
  require(affine_grid(shape({1, 2, 3}), shape({1, 5, 4, 2}), {1, 3, 5, 4}));
  require(sampled_grid(x, shape({1, 5, 4, 2}), x, 1, 2, 2));
  require(!sampled_grid(x, shape({2, 5, 4, 2}), x, 1, 2, 2));
}
} // namespace

int main() {
  test_windows();
  test_convolutions();
  test_geometry();
}

#include <infini/ops/rules/functional_broadcast.h>
#include <infini/ops/rules/functional_shapes.h>

#include <limits>
#include <stdexcept>

using namespace infini::ops;
namespace metadata = infini::ops::rules::functional_metadata;

static void check(bool condition) {
  if (!condition)
    throw std::runtime_error("unexpected functional metadata result");
}

// Null descriptors deliberately prevent host reads or data-dependent checks.
static Tensor tensor(std::vector<std::size_t> shape, DataType dtype = DataType::kFloat32) {
  return Tensor(nullptr, shape, dtype, Device(Device::Type::kCpu));
}

int main() {
  using Axes = std::vector<std::int64_t>;
  const auto x = tensor({2, 3});
  const auto row = tensor({1, 3});
  const auto col = tensor({2, 1});
  const auto scalar = tensor({});
  const auto indices = tensor({2}, DataType::kInt64);

  check(metadata::reduce(x, indices, 1, false));
  check(metadata::reduce(x, col, -1, true));
  check(metadata::reduce(x, scalar, Axes{0, 1}, false));
  check(!metadata::reduce(x, indices, Axes{1, -1}, false));
  check(!metadata::reduce(x, indices, 9, false));
  check(!metadata::reduce(x, tensor({3}), 1, false));
  check(!metadata::axis(x, std::numeric_limits<std::int64_t>::min()));
  check(metadata::axis(scalar, -1));
  check(!metadata::axis(scalar, 1));
  check(metadata::select_k(x, tensor({2, 2}), -1, 2, true, false));
  check(metadata::select_k(x, indices, 1, 3, false, false));
  check(!metadata::select_k(x, indices, 1, 4, false, false));
  check(!metadata::select_k(x, indices, 1, 0, false, false));

  check(metadata::broadcast(row, col, x));
  check(!metadata::broadcast(row, col, row));
  check(metadata::broadcast_many(x, {&scalar, &row, &col}));
  check(!metadata::broadcast_many(col, {&scalar, &row, &col}));
  check(metadata::broadcast(tensor({0, 3}), row, tensor({0, 3})));
  check(metadata::linear(x, tensor({4, 3}), tensor({2, 4})));
  check(!metadata::linear(x, tensor({4, 2}), tensor({2, 4})));
  check(metadata::linear(x, tensor({3}), tensor({2})));
  check(metadata::spatial(tensor({2, 3, 6}), tensor({2, 3, 4}), Axes{4}));
  check(!metadata::spatial(tensor({2, 3, 6}), tensor({2, 3, 4}), Axes{-1}));
  check(metadata::stack({x, x}, tensor({2, 3, 2}), -1));
  check(!metadata::stack({x, row}, tensor({2, 3, 2}), -1));
  check(!metadata::stack({}, scalar, 0));

  const std::vector<Tensor> outputs{x, scalar};
  metadata::Gradients tape(outputs);
  check(tape.consume(std::optional<Tensor>{}));
  check(tape.consume(std::vector<Tensor>{indices, x}));
  check(!tape.complete({x}));
  check(tape.consume(scalar));
  check(tape.complete({x}));
  check(!tape.complete({indices}));
  check(!tape.consume(x));
  metadata::Gradients mismatch(outputs);
  check(!mismatch.consume(tensor({2, 3}, DataType::kFloat16)));
}

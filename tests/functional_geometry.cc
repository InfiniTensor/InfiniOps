#include <infini/ops/rules/functional_indexing.h>
#include <infini/ops/rules/functional_layout.h>
#include <infini/ops/rules/functional_matrix.h>
#include <infini/ops/rules/functional_sequences.h>
#include <infini/ops/rules/functional_spectral.h>
#include <infini/ops/rules/functional_statistics.h>

#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using namespace infini::ops::rules::functional_metadata;

Tensor shape(const Sizes &s, DataType type = DataType::kFloat32) {
  static float storage[4096];
  return Tensor(storage, s, type, Device(Device::Type::kCpu));
}
void check(bool valid) {
  if (!valid)
    throw std::runtime_error("incorrect generated metadata relation");
}

void sampling() {
  const auto x = shape({3, 9});
  check(samples(x, shape({3, 5}), 5, false));
  check(!samples(x, shape({3, 0}), 0, true));
  check(!samples(x, shape({3, 10}), 10, false));
  check(samples(x, shape({3, 10}), 10, true));
  check(!samples(x, shape({2, 5}), 5, true));
  const auto empty = shape({0});
  check(distinct(x, {}, shape({2}), false, empty, false, empty));
  check(!distinct(x, {}, shape({2}), true, empty, false, empty));
  check(distinct(x, -1, shape({3, 2}), true, shape({9}), true, shape({2})));
  check(!distinct(x, -1, shape({3, 2}), true, shape({9}), true, shape({9})));
  const auto counts = shape({9}, DataType::kInt64);
  check(repeated(x, shape({3, 14}), -1, 14, &counts, 0));
  check(!repeated(x, shape({3, 14}), -1, 15, &counts, 0));
  check(!repeated(x, shape({3, 14}), -1, {}, nullptr, 2));
  check(repeated(x, shape({3, 18}), -1, {}, nullptr, 2));
  check(coordinates(x, shape({15, 2}), {}));
  check(!coordinates(x, shape({28, 2}), {}));
  check(!coordinates(x, shape({15, 2}), 3));
  check(!integer_index(x, {shape({3})}, shape({3, 9})));
  check(!integer_index(x, {shape({2}, DataType::kInt64), counts}, shape({2, 9})));
}

void lists_and_axes() {
  const auto x = shape({2, 5});
  check(parts(x, {shape({2, 3}), shape({2, 2})}, -1, Partition::Chunk, 2));
  check(!parts(x, {shape({2, 2}), shape({2, 3})}, -1, Partition::Chunk, 2));
  check(parts(x, {shape({2, 2}), shape({2, 3})}, -1, Partition::Sizes, Axes{2, 3}));
  check(!parts(x, {shape({2, 2}), shape({2, 3})}, -1, Partition::Sizes, Axes{2, 4}));
  check(!parts(x, {}, -1, Partition::Chunk, 0));
  check(!joined({x, shape({5})}, shape({2, 10}), Join::hstack));
  check(move_dims(x, shape({5, 2}), {0}, {-1}));
  check(!move_dims(x, x, {0, -2}, {0, 1}));
  check(!pixel(x, x, 2, true));
  check(pixel(shape({2, 12, 3, 5}), shape({2, 3, 6, 10}), 2, true));
  check(diagonal(shape({3, 5}), shape({3}), 2, 0, 1, false, false, false));
  check(!diagonal(shape({3, 5}), shape({3}), 3, 0, 1, false, false, false));
  check(combinations(shape({5}), shape({10, 3}), 3, false));
  check(!combinations(shape({5}), shape({10, 3}), 3, true));
  check(!tile(shape({2}), shape({1}), {std::numeric_limits<std::int64_t>::max()}, false, false));
  check(gradient(x, {x, x}, {0, -1}, 1));
  check(!gradient(x, {x, x}, {0, -2}, 1));
  check(!gradient(x, {x}, {0}, 2));
}

void matrices() {
  const auto a = shape({2, 2, 2}), b = shape({2, 2});
  check(solve(a, b, b, true, true));
  check(!solve(a, b, b, true, false));
  check(solve(a, b, a, true, false));
  check(matrix_tolerance(b, shape({3}), shape({3}), {}, false));
  check(matrix_tolerance(b, shape({3, 2, 2}), shape({3}), {}, true));
  check(!matrix_tolerance(b, shape({3}), shape({3}), shape({4}), false));
  check(!solve(a, shape({2}), b, true, false));
  auto x = shape({2, 6, 3}), empty = shape({0});
  check(least_squares(x, shape({2, 6}), shape({2, 3}), shape({2, 1}), empty, empty, "gels"));
  check(!least_squares(x, shape({2, 6}), shape({2, 3}), shape({2}), empty, empty, "gels"));
  check(decomposition(x, empty, shape({2, 3, 3}), "r"));
  check(decomposition(x, x, shape({2, 3, 3}), "reduced"));
  check(!decomposition(x, x, shape({2, 3, 3}), "complete"));
  check(decomposition(x, shape({2, 6, 6}), shape({2, 3}), shape({2, 3, 3}), true));
  check(!decomposition(x, shape({2, 6, 6}), shape({2, 3}), shape({2, 3, 3}), false));
}

void transforms() {
  const auto x = shape({3, 4, 9});
  check(spectrum(x, shape({3, 4, 5, 2}), Axes{-1}, {}, false, true, true, false, {}));
  check(!spectrum(x, shape({3, 4, 5, 2}), Axes{-1, 2}, {}, false, true, true, false, {}));
  check(!spectrum(x, shape({3, 4, 5, 2}), Axes{-1}, Axes{0}, false, true, true, false, {}));
  check(frames(shape({20}), shape({5, 6, 2}), 8, 4, 8, true, true, {}));
  check(!frames(shape({20}), shape({5, 6, 2}), 8, 0, 8, true, true, {}));
  check(attention(shape({2, 4, 7, 8}), shape({1, 2, 3, 8}), shape({1, 2, 3, 9}),
                  shape({2, 4, 7, 9}), true, nullptr));
  check(!attention(shape({2, 4, 7, 8}), shape({1, 2, 3, 8}), shape({1, 2, 3, 9}),
                   shape({2, 4, 7, 9}), false, nullptr));
  for (int m = 1; m < 8; ++m)
    for (int n = 1; n < 8; ++n)
      for (int k = -8; k <= 8; ++k)
        for (bool upper : {false, true}) {
          std::size_t count = 0;
          for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
              count += upper ? j - i >= k : j - i <= k;
          check(triangle(shape({2, count}), m, n, k, upper));
          check(!triangle(shape({2, count + 1}), m, n, k, upper));
        }
}
} // namespace

int main() {
  sampling();
  lists_and_axes();
  matrices();
  transforms();
}

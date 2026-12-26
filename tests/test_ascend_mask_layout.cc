#include "ascend/aclnn/predicates/mask_layout.h"

#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
  using infini::ops::ascend::predicates::packed_mask_view;
  using Shape = std::vector<std::int64_t>;
  const auto check = [](Shape shape, Shape strides, bool expected) {
    if (packed_mask_view(shape, strides) != expected)
      throw std::runtime_error("unexpected mask layout qualification");
  };
  check({1, 16, 4096, 2048}, {268435456, 16777216, 4096, 1}, true);
  check({2, 1, 3, 3}, {15, 300, 5, 1}, true);
  check({1, 4, 13, 4095}, {212940, 53235, 4095, 0}, true);
  check({2, 2}, {3, 0}, false);
  check({2, 2}, {0, 0}, false);
  check({2, 2, 3}, {5, 3, 0}, false);
  check({2, 1}, {2, 1}, true);
  check({2, 2}, {4, 1}, true);
  check({2, 2}, {5, 2}, false);
  check({2, 2}, {0, 2}, false);
  check({2, 2}, {1, 2}, false);
  check({2, 2, 2}, {9, 4, 1}, false);
  check({2, 2}, {5, 1}, false);
  check({2, 2}, {1}, false);
  check({2, 2}, {-1, 1}, false);
  check({2, 0}, {4, 1}, false);
  check({}, {}, false);
  check(Shape(9, 2), Shape(9, 1), false);
  check({std::numeric_limits<std::int64_t>::max(), 2}, {4, 1}, false);
  return 0;
}

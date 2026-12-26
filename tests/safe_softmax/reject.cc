#include "rows.h"
#include <iostream>

int main() {
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  const auto inf = std::numeric_limits<float>::infinity();
  using safe_rows::matches;
  if (!matches(0.f, 0, 0, 4) || matches(-0.f, 0, 0, 4) ||
      matches(1.e-9f, 0, 0, 4) || matches(nan, 0, 3, 4)) return 1;
  for (int row = 1; row <= 4; ++row) {
    if (!matches(nan, row, 0, 4) || matches(0.f, row, 1, 4) ||
        matches(inf, row, 2, 4) || matches(-inf, row, 3, 4)) return 1;
  }
  if (matches(nan, 5, 0, 4) || matches(0.f, 5, 3, 4) ||
      matches(1.f, 6, 0, 4) || matches(nan, 7, 0, 4)) return 1;
  std::cout << "Rejected negative zero, tiny nonzero, missing and spurious NaNs, and invalid probabilities\n";
}

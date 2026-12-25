#pragma once

// Marlin V1 layout. All addresses below are element offsets (not bytes).
// Inverse maps follow the public checkpoint format in suites/generators/w4_marlin.py.
#ifndef INFINIOPS_MARLIN_FN
#define INFINIOPS_MARLIN_FN inline
#endif
namespace infini::ops::marlin {
INFINIOPS_MARLIN_FN unsigned scale(unsigned col, bool single) {
  if (single) return (col & ~31u) | ((col & 6) << 2) | ((col & 24) >> 2) | (col & 1);
  return (col & ~63u) | ((col & 7) << 3) | ((col & 56) >> 3);
}
INFINIOPS_MARLIN_FN unsigned awq(unsigned col) {
  return (col & ~7u) | ((col & 1) << 2) | ((col & 6) >> 1);
}
INFINIOPS_MARLIN_FN unsigned zero(unsigned col) { return awq(scale(col, false)); }
INFINIOPS_MARLIN_FN unsigned weight(unsigned k, unsigned col, unsigned n) {
  const unsigned tile = (k / 16) * (n / 64) + col / 64;
  const unsigned word = (col % 8 * 4 + (k % 8) / 2) * 4 + (col / 16) % 4;
  const unsigned lane = (k & 1) * 4 + (col / 8) % 2 * 2 + (k / 8) % 2;
  return tile * 1024 + word * 8 + lane;
}
} // namespace infini::ops::marlin
#undef INFINIOPS_MARLIN_FN

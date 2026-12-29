#include "ascend/ascendc/gated_delta_ops/launch.h"
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {
void check(bool condition) {
  if (!condition) {
    std::cerr << "Invalid gated delta task ownership\n";
    std::exit(1);
  }
}
void verify(unsigned cores, unsigned groups, unsigned tiles, unsigned tokens) {
  const auto blocks = infini_gdr::launch_blocks(cores, groups, tiles, tokens);
  const unsigned pairs = (tiles + 1) / 2;
  const unsigned rows = tokens * groups;
  const unsigned limit = cores;
  check(blocks.pairs == (tiles % 2 ? 1 : std::min(limit, pairs * groups)));
  check(blocks.finish == std::min(limit, (rows + 7) / 8));
  std::vector<unsigned> owners(groups * tiles, 0);
  for (unsigned b = 0; b < blocks.pairs; ++b) {
    for (unsigned task = b; task < groups * pairs; task += blocks.pairs) {
      const unsigned start = (task / pairs) * tiles + 2 * (task % pairs);
      for (unsigned j = start; j < std::min(start + 2, (task / pairs + 1) * tiles); ++j) {
        check(!owners.at(j));
        owners[j] = b + 1;
      }
    }
  }
  // No BF16 32-byte write unit may span two blocks, including odd-width
  // group boundaries. Each (group,tile) owns a distinct workspace slice.
  for (unsigned i = 0; i < owners.size(); ++i)
    check(owners[i] && owners[i] == owners[i & ~1u]);
  std::vector<unsigned> done(rows, 0);
  for (unsigned b = 0; b < blocks.finish; ++b)
    for (unsigned task = b; task < (rows + 7) / 8; task += blocks.finish)
      for (unsigned r = 8 * task; r < std::min(rows, 8 * task + 8); ++r)
        ++done.at(r);
  for (auto n : done) check(n == 1);
}
} // namespace

int main() {
  using infini_gdr::launch_limit;
  check(launch_limit(24) == 24);
  check(launch_limit(24, 24, 48) == 48);
  check(launch_limit(24, 24, 19) == 19);
  check(launch_limit(17, 17, 31) == 31);
  check(!launch_limit(23, 24, 48));
  check(!launch_limit(24, 24, 0));
  check(!launch_limit(24, 0, 48));
  check(!launch_limit(0));
  for (unsigned cores : {1, 7, 19, 23, 24, 25, 32, 48})
    for (unsigned groups : {1, 2, 3, 47, 48, 49, 96})
      for (unsigned tiles : {1, 2, 3, 4, 15, 16, 17, 32})
        for (unsigned t : {1, 7, 8, 9, 141, 256, 273, 296, 306})
          verify(cores, groups, tiles, t);
  const auto large = infini_gdr::launch_blocks(48, 1, 2, 268435455);
  check(large.pairs == 1 && large.finish == 48);
  std::cout << "Ascend GDR launch coverage OK\n";
}

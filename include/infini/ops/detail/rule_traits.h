#pragma once

namespace infini::ops::detail {
// A rule may overload its validator for this tag. Original five-argument
// validators need no changes and keep the original bool alias parameter.
struct RuleQuery {};
enum class Aliasing { Disjoint, ExactInput, SnapshotInput };

struct RuleTraits {
  static constexpr bool representation = false;
  // Legacy external validators own their alias policy, including snapshots.
  static constexpr bool accepts(Aliasing) {
    return true;
  }
};
} // namespace infini::ops::detail

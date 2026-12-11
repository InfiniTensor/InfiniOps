#include "../route_checks.h"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace hygon_pilot;
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void check_dual_contract(const char *name, std::size_t aten_slot) {
  const auto native = std::string("pilot.hygon.") + name + ".0:test-hash";
  const auto aten = std::string("hygon.aten.") + name + ":test-hash";
  const auto check = [&](const Route &actual, AtenRoute mode) {
    return matches_native_aten(actual, mode, native, aten, aten_slot);
  };
  const Route single{{0}, 0, {native}}, combined{{0, aten_slot}, 0, {aten, native}};
  require(check(single, AtenRoute::absent) && !check(combined, AtenRoute::absent),
          "native-only inventory must reject the optional slot");
  require(check(combined, AtenRoute::present) && !check(single, AtenRoute::present),
          "combined inventory requires the optional slot");
  require(check(single, AtenRoute::optional) && check(combined, AtenRoute::optional),
          "an operator probe must work with either valid assembly");
  for (auto mode : {AtenRoute::present, AtenRoute::optional}) {
    require(!check({{0, aten_slot + 1}, 0, combined.providers}, mode), "wrong slot");
    require(!check({{0, aten_slot, 9}, 0, combined.providers}, mode), "extra slot");
    require(!check({{0, aten_slot}, aten_slot, combined.providers}, mode), "wrong default");
    require(!check({{0, aten_slot}, 0, {native}}, mode), "missing typed alternate");
    require(!check({{0}, 0, combined.providers}, mode), "missing legacy alternate");
    require(!check({{0, aten_slot}, 0, {aten, native, "extra"}}, mode), "extra typed route");
    require(!check({{0, aten_slot}, 0, {aten + "-wrong", native}}, mode), "wrong contract hash");
  }
}
} // namespace

int main() {
  check_dual_contract("add", 1);
  check_dual_contract("gemm", 2);
  check_dual_contract("rotary_embedding", 1);
  const auto automatic = std::numeric_limits<std::size_t>::max();
  const hygon_pilot::Route linked{{16}, automatic, {"linked:test-hash"}};
  require(!hygon_pilot::matches({{16}, 16, linked.providers}, linked), "lost automatic default");
  require(!hygon_pilot::matches({{0, 16}, automatic, linked.providers}, linked), "extra attention slot");
  std::cout << "PASS host route inventory fixtures\n";
}

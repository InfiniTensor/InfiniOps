#include "../src/aten_call_scope.h"

#include <cstdlib>
#include <thread>

using namespace infini::ops;
void check(bool ok) { if (!ok) std::abort(); }

int main() {
  const AtenCall sample{"contract", "schema", "overload", 1, 2, nullptr, 0};
  check(!current_aten_call() && !claim_aten_call(&sample));
  {
    detail::AtenCallScope outer(sample);
    const auto *first = current_aten_call();
    check(first && !claim_aten_call(&sample));
    std::thread([&] {
      check(!current_aten_call());
      detail::AtenCallScope other(sample);
      check(claim_aten_call(current_aten_call()));
    }).join();
    try {
      detail::AtenCallScope nested(sample);
      check(!claim_aten_call(first) && claim_aten_call(current_aten_call()));
      throw 1;
    } catch (int) {
      check(current_aten_call() == first && claim_aten_call(first));
    }
    check(!claim_aten_call(first));
  }
  check(!current_aten_call() && !claim_aten_call(nullptr));
}

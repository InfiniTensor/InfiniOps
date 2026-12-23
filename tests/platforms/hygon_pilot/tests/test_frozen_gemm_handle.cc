#include "../../../../providers/hygon/dtk/gemm/handle_policy.h"
#include <atomic>
#include <stdexcept>
#include <thread>
#include <iostream>

namespace {
struct Mock {
  struct Handle {};
  using BlasHandle = Handle *;
  static constexpr int kBlasSuccess = 0;
  inline static std::atomic<int> creates{0}, destroys{0};
  inline static thread_local int failures = 0;
  static int BlasCreate(BlasHandle *out) {
    ++creates;
    if (failures == 2) { --failures; *out = nullptr; return 1; }
    *out = new Handle;
    if (failures == 1) { --failures; return 1; }
    return 0;
  }
  static int BlasDestroy(BlasHandle h) { ++destroys; delete h; return 0; }
};
void require(bool x) { if (!x) throw std::runtime_error("frozen GEMM handle protocol"); }
}
int main() {
  using infini::ops::hygon::FrozenGemmHandle;
  Mock::BlasHandle handles[2]{};
  std::exception_ptr errors[2]{};
  std::thread a([&] { try {
    Mock::failures = 2;
    for (int i = 0; i != 2; ++i) {
      bool failed = false;
      try { (void)FrozenGemmHandle<Mock>::get(); }
      catch (const std::runtime_error &) { failed = true; }
      require(failed);
    }
    handles[0] = FrozenGemmHandle<Mock>::get();
    require(handles[0] && handles[0] == FrozenGemmHandle<Mock>::get());
  } catch (...) { errors[0] = std::current_exception(); } });
  a.join();
  require(!errors[0] && Mock::creates == 3 && Mock::destroys == 1);
  std::thread b([&] { try {
    handles[1] = FrozenGemmHandle<Mock>::get();
    require(handles[1] && handles[1] == FrozenGemmHandle<Mock>::get());
  } catch (...) { errors[1] = std::current_exception(); } });
  b.join();
  require(!errors[1] && handles[0] != handles[1] && Mock::creates == 4 && Mock::destroys == 1);
  delete handles[0]; delete handles[1];
  std::cout << "HYGON_FROZEN_GEMM_HANDLE_PROTOCOL_PASSED\n";
}

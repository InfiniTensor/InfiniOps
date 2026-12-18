#include "driver.h"

#include <hip/hip_runtime_api.h>

#include <map>
#include <stdexcept>
#include <string>

namespace infini::ops::hygon_moe {
namespace {
struct Kernel {
  const unsigned char* data;
  const char* name;
  unsigned threads, shared;
};
#include HCU_MOE_BINARY

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("HCU routed GEMM: ") +
                             hipGetErrorString(status));
}

struct Module {
  hipModule_t module = nullptr;
  hipFunction_t function = nullptr;
  explicit Module(const Kernel& kernel) {
    Check(hipModuleLoadData(&module, kernel.data));
    auto status = hipModuleGetFunction(&function, module, kernel.name);
    if (status != hipSuccess) {
      (void)hipModuleUnload(module);
      Check(status);
    }
  }
  Module(const Module&) = delete;
  ~Module() { (void)hipModuleUnload(module); }
};
thread_local std::map<std::pair<int, int>, Module> modules;
}  // namespace

bool RoutedGemmReady(int tile) {
  int device;
  Check(hipGetDevice(&device));
  return modules.find({device, tile}) != modules.end();
}

void RoutedGemm(const void* x, const void* w, void* out, const int* routes,
                const int* experts, const int* count, int pairs, int ne,
                int divisor, int n, int k, int tile, int blocks, void* stream) {
  // Module handles are device-specific. Warm these up on the execution
  // thread before capture; subsequent launches reuse the same function.
  int device;
  Check(hipGetDevice(&device));
  const Kernel& kernel = tile == 16 ? k16 : tile == 32 ? k32 : k64;
  auto fn = modules.try_emplace({device, tile}, kernel).first->second.function;
  void* scratch = nullptr;
  void* args[] = {&x,  &w,       &out, &routes, &experts, &count,  &pairs,
                  &ne, &divisor, &n,   &k,      &scratch, &scratch};
  Check(hipModuleLaunchKernel(fn, n / 64, blocks, 1, kernel.threads, 1, 1,
                              kernel.shared, static_cast<hipStream_t>(stream),
                              args, nullptr));
}
}  // namespace infini::ops::hygon_moe

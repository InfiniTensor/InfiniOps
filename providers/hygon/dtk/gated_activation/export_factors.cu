// Offline only. Use the same gfx936 DTK frontend as the package, with a
// single visible device. The build verifies the exact bytes before inclusion.
#include "factors.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using namespace gate_math;

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

template<bool Gelu>
void emit(const char *name) {
  constexpr unsigned count = 2 * per_sign<Gelu>;
  static_assert(count % threads == 0);
  float2 *device = nullptr;
  std::vector<float2> host(count);
  const auto bytes = count * sizeof(float2);
  check(cudaMalloc(reinterpret_cast<void **>(&device), bytes));
  tabulate<Gelu, true><<<count / threads, threads>>>(device);
  check(cudaGetLastError());
  check(cudaMemcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
  std::printf("__device__ const uint2 %s[%u] = {\n", name, count);
  for (auto entry : host) {
    unsigned bits[2];
    static_assert(sizeof(bits) == sizeof(entry));
    std::memcpy(bits, &entry, sizeof(entry));
    std::printf("{0x%08xu,0x%08xu},\n", bits[0], bits[1]);
  }
  std::puts("};");
}
} // namespace

int main() {
  int devices = 0;
  check(cudaGetDeviceCount(&devices));
  if (devices != 1) return 1;
  emit<true>("gelu_factors");
  emit<false>("silu_factors");
  return std::fflush(stdout) == 0 ? 0 : 1;
}

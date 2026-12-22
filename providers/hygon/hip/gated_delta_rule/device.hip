#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <stdexcept>
#include "gdr.h"
#include "../../../common/cuda_style/gated_delta_rule/scan.cuh"
namespace infini::ops::hygon_delta {
namespace {
struct Native {
  using Stream = hipStream_t;
  using Scalar = hip_bfloat16;
  __device__ static float shuffle_xor(float x, int delta) { return __shfl_xor(x, delta, 32); }
  __device__ static float load(const void *p, int i) { return float(static_cast<const Scalar *>(p)[i]); }
  __device__ static void store(void *p, int i, float value) {
    std::uint32_t bits; __builtin_memcpy(&bits, &value, sizeof(bits));
    const bool nan = (bits & 0x7fffffffu) > 0x7f800000u;
    Scalar out; out.data = static_cast<std::uint16_t>(nan ? (bits >> 16) | 0x40u :
        (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    static_cast<Scalar *>(p)[i] = out;
  }
  static void check() { const auto rc = hipGetLastError(); if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc)); }
};
} // namespace
void submit(gd::Shape s, gd::Inputs x, void *out, const void *dy, gd::Gradients grad, void *workspace, void *stream) {
  gd::launch<Native>(s, x, out, dy, grad, workspace, stream);
}
} // namespace infini::ops::hygon_delta

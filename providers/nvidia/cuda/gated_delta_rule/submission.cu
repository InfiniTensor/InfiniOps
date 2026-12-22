#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdexcept>

#include "../../../common/cuda_style/gated_delta_rule/scan.cuh"

namespace infini::ops::cuda_delta {
namespace gd = cuda_style::gated_delta;
namespace {
struct Native {
  using Stream = cudaStream_t;
  using Scalar = __nv_bfloat16;
  __device__ static float shuffle_xor(float x, int delta) {
    return __shfl_xor_sync(0xffffffffu, x, delta);
  }
  __device__ static float load(const void *p, int i) {
    return __bfloat162float(static_cast<const Scalar *>(p)[i]);
  }
  __device__ static void store(void *p, int i, float value) {
    static_cast<Scalar *>(p)[i] = __float2bfloat16_rn(value);
  }
  static void check() {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};
} // namespace

gd::Launch submit;
void submit(gd::Shape s, gd::Inputs x, void *out, const void *dy, gd::Gradients grad,
            void *workspace, void *stream) {
  gd::launch<Native>(s,x,out,dy,grad,workspace,stream);
}
} // namespace infini::ops::cuda_delta

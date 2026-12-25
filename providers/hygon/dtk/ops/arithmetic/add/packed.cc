#include <infini/ops/contracts/add.h>
#include <infini/ops/online.h>
#include <cuda_runtime.h>

namespace {
using namespace infini::ops;

__global__ void add_vectors(const float4 *x, const float4 *y, float4 *out, std::size_t count) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
    const float4 a = x[i], b = y[i];
    out[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
  }
}

struct Packed final : sdk::Implementation<contracts::Add> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    int ordinal = -1;
    if (v.alpha != 1 || !a.out.numel() || a.out.numel() % 4 || cudaGetDevice(&ordinal) != cudaSuccess ||
        ordinal != ctx.device.index())
      return Support::No("packed add requires complete vectors and alpha=1");
    for (const auto *t : {&a.input, &a.other, &a.out}) {
      if (t->dtype() != DataType::kFloat32 || !t->IsContiguous() || t->shape() != a.out.shape() ||
          reinterpret_cast<std::uintptr_t>(t->data()) % alignof(float4))
        return Support::No("packed add requires equal aligned contiguous FP32 tensors");
    }
    return Support::Yes();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto count = a.out.numel() / 4;
    const auto blocks = std::min<std::size_t>(65535, (count + 255) / 256);
    add_vectors<<<blocks, 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
        static_cast<const float4 *>(a.input.data()), static_cast<const float4 *>(a.other.data()),
        static_cast<float4 *>(const_cast<void *>(a.out.data())), count);
    if (cudaPeekAtLastError() != cudaSuccess)
      throw std::runtime_error("packed add launch failed");
  }
};
} // namespace
INFINIOPS_IMPLEMENTATION(CANDIDATE, Packed)

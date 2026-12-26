#include <cuda_runtime.h>
#include "../../../../../common/gpu/cast_accumulate.h"

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
// The contract excludes aliasing and requires an FP32 accumulator. Use flat
// indices only when both views follow the same contiguous logical order.
template<class T>
__global__ void accumulate_dense(const T *__restrict__ x, float *__restrict__ out, Size n) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const float value = float(x[i]);
    // DTK may commute the dense add. Preserve the strided kernel's source
    // NaN payload even when the accumulator is also NaN.
    out[i] = value + (isnan(value) ? 0.0f : out[i]);
  }
}

struct HygonCastAccumulate final : FloatingKernel<contracts::CastAccumulate> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    const auto support = Native::supports(ctx, a, v);
    if (!support) return support;
    int owner = -1;
    if (ctx.device.type() != Device::Type::kHygon ||
        (ctx.stream && (hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != ctx.device.index())))
      return Support::No("Hygon CastAccumulate requires a stream on the active device");
    return support;
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size n = a.out.numel();
    if (!n) return;
    if (!a.input.IsContiguous() || !a.out.IsContiguous())
      return Native{}.execute(ctx, a, v);

    auto *out = static_cast<float *>(const_cast<void *>(a.out.data()));
    const auto stream = static_cast<Stream>(ctx.stream);
    if (a.input.dtype() == DataType::kBFloat16)
      accumulate_dense<<<blocks(n), 256, 0, stream>>>(static_cast<const BFloat *>(a.input.data()), out, n);
    else
      accumulate_dense<<<blocks(n), 256, 0, stream>>>(static_cast<const __half *>(a.input.data()), out, n);
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, HygonCastAccumulate)

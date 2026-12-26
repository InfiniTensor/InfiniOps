#include <cuda_runtime.h>
#include <infini/ops/contracts/bias_activation.h>
#include "../../../../../common/gpu/floating.h"

#include <cstdint>

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
// Match DTK Add(alpha=1) followed by DTK Gelu, including the cast at
// their boundary even when the caller does not request the saved tensor.
template<int N> struct alignas(N * sizeof(BFloat)) Pack {
  BFloat lane[N];
};

template<bool Tanh, int N>
__global__ void bias_gelu(const Pack<N> *x, const Pack<N> *bias,
                          Pack<N> *y, Pack<N> *pre, unsigned width) {
  const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  const unsigned i = blockIdx.y * width + col;
  const auto input = x[i], b = bias[col];
  Pack<N> saved, result;
#pragma unroll
  for (int j = 0; j < N; ++j) {
    saved.lane[j] = __float2bfloat16(__bfloat162float(input.lane[j]) + __bfloat162float(b.lane[j]));
    const float v = __bfloat162float(saved.lane[j]);
    float t;
    if constexpr (Tanh)
      t = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
    else
      t = erff(v * 0.70710678118654752440f);
    result.lane[j] = __float2bfloat16(0.5f * v * (1.f + t));
  }
  if (pre) pre[i] = saved;
  y[i] = result;
}

struct Rows final : FloatingKernel<contracts::BiasActivation> {
  static constexpr auto provider_id() { return "hygon.dtk.bias_activation.rows"; }

  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (v.act == 2 || a.x.size(0) > 65535 || a.x.size(1) > 65536 ||
        !a.x.IsContiguous() || !a.bias.IsContiguous() || !a.y.IsContiguous() ||
        (a.pre && !a.pre->IsContiguous()))
      return Support::No("DTK bias GELU requires contiguous matrices, L <= 65535 and C <= 65536");
    int owner = -1;
    if (ctx.device.type() != Device::Type::kHygon ||
        (ctx.stream && (hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != ctx.device.index())))
      return Support::No("DTK bias GELU requires a stream on the active device");
    return domain(ctx, a);
  }

  template<int N>
  static void launch(const Args &a, bool tanh, Stream stream) {
    using P = Pack<N>;
    const auto *x = static_cast<const P *>(a.x.data());
    const auto *bias = static_cast<const P *>(a.bias.data());
    auto *y = static_cast<P *>(const_cast<void *>(a.y.data()));
    auto *pre = a.pre ? static_cast<P *>(const_cast<void *>(a.pre->data())) : nullptr;
    const unsigned width = a.x.size(1) / N;
    constexpr unsigned threads = 128;
    const dim3 grid((width + threads - 1) / threads, a.x.size(0));
    if (tanh)
      bias_gelu<true, N><<<grid, threads, 0, stream>>>(x, bias, y, pre, width);
    else
      bias_gelu<false, N><<<grid, threads, 0, stream>>>(x, bias, y, pre, width);
    check_launch();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    // A retained plan may run on different allocations and streams.
    auto stream = static_cast<Stream>(ctx.stream);
    const auto addresses = reinterpret_cast<std::uintptr_t>(a.x.data()) |
                           reinterpret_cast<std::uintptr_t>(a.bias.data()) |
                           reinterpret_cast<std::uintptr_t>(a.y.data()) |
                           (a.pre ? reinterpret_cast<std::uintptr_t>(a.pre->data()) : 0);
    if (!(addresses % alignof(Pack<4>)) && a.x.size(1) % 4 == 0)
      launch<4>(a, v.act == 1, stream);
    else
      launch<1>(a, v.act == 1, stream);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(VARIANT, Rows)

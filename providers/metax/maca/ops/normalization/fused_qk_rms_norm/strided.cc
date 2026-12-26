#include <mcr/mc_runtime.h>
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/fused_qk_rms_norm.h"

namespace {
struct HeadRows {
  const BFloat *input, *weight;
  BFloat *output;
  Size heads, input_pitch, input_step, output_pitch, output_step;

  HeadRows(const Tensor &x, const Tensor &w, const Tensor &y)
      : input(static_cast<const BFloat *>(x.data())),
        weight(static_cast<const BFloat *>(w.data())),
        output(static_cast<BFloat *>(const_cast<void *>(y.data()))),
        heads(x.size(1)), input_pitch(x.stride(0)), input_step(x.stride(1)),
        output_pitch(y.stride(0)), output_step(y.stride(1)) {}
};

// One thread owns a whole head. Hoist the strided address calculations
// without changing the left-to-right FP32 reduction into a tree.
__global__ void ordered128(HeadRows q, HeadRows kv, Size qrows, Size n, float eps) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += Size(gridDim.x) * blockDim.x) {
    const auto &r = i < qrows ? q : kv;
    const Size row = i < qrows ? i : i - qrows;
    const Size token = row / r.heads, head = row % r.heads;
    const auto *x = r.input + token * r.input_pitch + head * r.input_step;
    auto *y = r.output + token * r.output_pitch + head * r.output_step;
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(x) |
                           reinterpret_cast<std::uintptr_t>(y) |
                           reinterpret_cast<std::uintptr_t>(r.weight)) & 15) == 0;
    float sum = 0;
    for (int j = 0; j < 128; j += 8) {
      BFloat values[8];
      if (aligned)
        __builtin_memcpy(values, __builtin_assume_aligned(x + j, 16), 16);
      else
        __builtin_memcpy(values, x + j, 16);
#pragma unroll
      for (int lane = 0; lane < 8; ++lane) {
        const float v = float(values[lane]);
        sum += v * v;
      }
    }
    const float inv = 1.f / sqrtf(sum / 128.f + eps);
    for (int j = 0; j < 128; j += 8) {
      BFloat values[8], weights[8];
      if (aligned) {
        __builtin_memcpy(values, __builtin_assume_aligned(x + j, 16), 16);
        __builtin_memcpy(weights, __builtin_assume_aligned(r.weight + j, 16), 16);
      } else {
        __builtin_memcpy(values, x + j, 16);
        __builtin_memcpy(weights, r.weight + j, 16);
      }
#pragma unroll
      for (int lane = 0; lane < 8; ++lane)
        values[lane] = BFloat((float(values[lane]) * inv) * float(weights[lane]));
      if (aligned)
        __builtin_memcpy(__builtin_assume_aligned(y + j, 16), values, 16);
      else
        __builtin_memcpy(y + j, values, 16);
    }
  }
}

struct MetaxQk final : FloatingKernel<contracts::FusedQkRmsNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return Native::supports(ctx, a, v);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Size qh = a.q.size(1), kh = a.kv.size(1);
    if (a.q.dtype() != DataType::kBFloat16 || a.q.size(2) != 128 || a.kv.size(2) != 128 ||
        (qh != 8 && qh != 16 && qh != 40) || (kh != 4 && kh != 8))
      return Native{}.execute(ctx, a, v);

    const Size tokens = a.q.size(0), n = tokens * (qh + kh);
    if (!n) return;
    ordered128<<<blocks(n), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        HeadRows(a.q, a.q_weight, a.q_output), HeadRows(a.kv, a.kv_weight, a.kv_output),
        tokens * qh, n, float(v.eps));
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, MetaxQk)

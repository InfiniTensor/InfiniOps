#include "../../numeric.h"

struct BangPerTensorQuantI8 {
  BangArray x, packed, scale;
  int count;
  bool dynamic;
};
void launch_bang_per_tensor_quant_i8_strided(BangPerTensorQuantI8, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void update_scale(BangPerTensorQuantI8 a) {
  __nram__ float previous[1];
  if (taskId >= a.count) return;
  float peak = 0.f;
  for (int i = taskId; i < a.count; i += taskDim) {
    const float magnitude = fabsf(load(a.x, i));
    if (magnitude > peak) peak = magnitude;
  }
  // Each core contributes one maximum to the persistent GDRAM scale.
  // The scalar atomic returns the prior value to private NRAM.
  __bang_atomic_max(previous, static_cast<float *>(a.scale.data), peak / 127.f, 1);
}

__mlu_global__ void quantize(BangPerTensorQuantI8 a) {
  const float inv = 1.f / load(a.scale, 0);
  for (int i = taskId; i < a.count; i += taskDim) {
    const float x = load(a.x, i) * inv;
    const int code = x >= 127.f ? 127 : x <= -127.f ? -127 : int(roundf(x));
    static_cast<signed char *>(a.packed.data)[physical(a.packed, i)] = static_cast<signed char>(code);
  }
}
} // namespace
void launch_bang_per_tensor_quant_i8_strided(BangPerTensorQuantI8 a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  if (a.dynamic) {
    update_scale<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
    check_bang_launch();
  }
  // Queue order makes all scale updates visible before quantization.
  quantize<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/per_tensor_quant_i8.h>
namespace {
struct Native final : Numeric<contracts::PerTensorQuantI8> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.x.numel()) return;
    launch_bang_per_tensor_quant_i8_strided({array_of(a.x), array_of(a.packed), array_of(a.scale),
        int(a.x.numel()), !v.is_static}, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)

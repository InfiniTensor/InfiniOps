#include "../../device.h"

struct DoubleLayout {
  int rank;
  int shape[8], stride[8];
};

#ifdef INFINIOPS_BANG_DEVICE
#include "../../widen.h"
namespace {
__mlu_global__ void widen(const unsigned *x, unsigned *y, DoubleLayout out, int n) {
  for (int i = taskId; i < n; i += taskDim) {
    int offset = 0, r = i;
    for (int j = out.rank - 1; j >= 0; --j) {
      offset += (r % out.shape[j]) * out.stride[j];
      r /= out.shape[j];
    }
    widen_float(x[i], y + 2 * offset);
  }
}
}
void bang_widen_float(const void *x, void *y, DoubleLayout out, int n, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 1, 1};
  widen<<<grid, cnrtFuncTypeUnion1, queue>>>(static_cast<const unsigned *>(x),
      static_cast<unsigned *>(y), out, n);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/cast.h>
void bang_widen_float(const void *, void *, DoubleLayout, int, cnrtQueue_t);
namespace {
struct Widen final : sdk::Implementation<contracts::Cast> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!active_queue(ctx) || a.input.dtype() != DataType::kFloat32 ||
        a.out.dtype() != DataType::kFloat64 || !a.input.IsContiguous() ||
        a.out.ndim() > 8 || a.out.numel() > (1u << 24))
      return Support::No("requires contiguous FP32 source and bounded FP64 view");
    if (a.out.numel()) {
      size_t budget = 0x3fffffff;
      for (size_t i = 0; i < a.out.ndim(); ++i) {
        if (size_t(a.out.stride(i)) > budget / std::max<size_t>(1, a.out.size(i) - 1))
          return Support::No("Cast destination exceeds 32-bit word addressing");
        budget -= a.out.stride(i) * (a.out.size(i) - 1);
      }
    }
    return Support::Yes();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    DoubleLayout desc{};
    desc.rank = int(a.out.ndim());
    for (int d = 0; d < desc.rank; ++d) {
      desc.shape[d] = a.out.size(d);
      desc.stride[d] = a.out.stride(d);
    }
    bang_widen_float(a.input.data(), output_of(a.out), desc, int(a.out.numel()),
                     static_cast<cnrtQueue_t>(ctx.stream));
  }
};
}
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Widen)

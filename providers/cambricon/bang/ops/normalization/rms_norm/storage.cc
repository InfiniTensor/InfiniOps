#include "../../real.h"

struct StorageRmsNorm {
  BangArray input, weight, out;
  int rows, width;
  float eps;
};
void launch_bang_rms_norm_storage(StorageRmsNorm, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageRmsNorm a) {
  using namespace bang_fp64;
  for (int i = taskId; i < a.rows; i += taskDim) {
    const int offset = i * a.width;
    float squares = 0;
    for (int j = 0; j < a.width; ++j) {
      const float x = narrow(read(a.input, offset+j));
      squares += x*x;
    }
    const float scale = 1.f / sqrtf(squares / a.width + a.eps);
    for (int j = 0; j < a.width; ++j) {
      const float x = narrow(read(a.input, offset+j));
      const float w = a.weight.type == kBangF64 ? narrow(read(a.weight, j)) : load(a.weight, j);
      write(a.out, offset+j, widen(x * scale * w));
    }
  }
}
} // namespace
void launch_bang_rms_norm_storage(StorageRmsNorm a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/rms_norm.h>
namespace {
struct Native final : Numeric<contracts::RmsNorm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU RmsNorm exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.input.dtype() == DataType::kFloat64;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_rms_norm_storage({
        array_of(a.input), array_of(a.weight), array_of(a.out),
        int(a.out.numel() / a.out.size(-1)), int(a.out.size(-1)), v.eps},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)

#include <cuda_runtime.h>
#include "../../../../../common/gpu/silu_and_mul.h"
#include "../../../common/packed_silu.cuh"

namespace {
struct Packed final : PrecisionKernel<contracts::SiluAndMul> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return Native::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (hygon::packed_silu::launch<false>(a.input, a.out, static_cast<Stream>(ctx.stream)))
      check_launch();
    else
      Native{}.execute(ctx, a, v);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Packed)

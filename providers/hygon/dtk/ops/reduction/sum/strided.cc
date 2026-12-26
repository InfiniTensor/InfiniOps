#include <cuda_runtime.h>
#include "../../../../../common/gpu/sum.h"

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
// A rejected stream must not become eligible through the domain extension.
struct StridedSum final : sdk::Implementation<contracts::Sum> {
  static Support supports(const Context &ctx, const Args &args, const Attrs &attrs) {
    int owner = -1;
    if (ctx.stream && (hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != ctx.device.index()))
      return Support::No("Hygon strided Sum requires a matching stream");
    return Native::supports(ctx, args, attrs);
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    Native{}.execute(ctx, args, attrs);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, StridedSum)

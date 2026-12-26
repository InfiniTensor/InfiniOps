#include <mcr/mc_runtime.h>
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/mul.h"
#include "../../../stream_context.h"

namespace {
struct StridedMul final : sdk::Implementation<contracts::Mul> {
  using Base = Native;
  static Support supports(const Context &ctx, const Args &args, const Attrs &attrs) {
    if (ctx.stream && !metax::owns_stream(ctx))
      return Support::No("MetaX Mul requires a stream on the active context");
    return Base::supports(ctx, args, attrs);
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    Base{}.execute(ctx, args, attrs);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, StridedMul)

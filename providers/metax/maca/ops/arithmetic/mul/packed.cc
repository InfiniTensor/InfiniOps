#include <infini/ops/contracts/mul.h>
#include <mcr/mc_runtime.h>
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/packed_math.h"
#include "../../../stream_context.h"

namespace {
struct PackedMul final : sdk::Implementation<contracts::Mul> {
  using Base = PackedMath<contracts::Mul, true>;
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

INFINIOPS_IMPLEMENTATION(CANDIDATE, PackedMul)

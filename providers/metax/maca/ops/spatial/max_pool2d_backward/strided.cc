#include "../../../common/primary_handle.h"
#include "../../../stream_context.h"
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/max_pool2d_backward.h"

namespace {
// A failed default qualification may select this domain instead. Keep
// its existing default-stream support, but reject foreign explicit streams.
struct StridedPool final : sdk::Implementation<contracts::MaxPool2dBackward> {
  const metax::ContextIdentity owner_ = metax::current_context();

  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (ctx.device.type() != Device::Type::kMetax ||
        (ctx.stream ? !metax::owns_stream(ctx) : !metax::current_context().context))
      return Support::No("MetaX strided MaxPool2dBackward requires an active context and matching stream");
    return Native::supports(ctx, a, v);
  }

  Support binding_support(const Context &) const override {
    if (!owner_.context || !(metax::current_context() == owner_))
      return Support::No("MetaX strided MaxPool2dBackward requires its preparing context");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    Native{}.execute(ctx, a, v);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, StridedPool)

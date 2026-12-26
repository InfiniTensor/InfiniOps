#include "kernel.h"
#include "../../cnnl/common/workspace.h"
#include <infini/ops/contracts/residual_rms_norm.h>
#include <infini/ops/contracts/residual_rms_norm_backward.h>
#include <infini/ops/contracts/rms_norm_backward.h>
#include <infini/ops/contracts/rms_norm_with_stats.h>
#include <infini/ops/source_provider.h>
#include <infini/rt/extensions.h>

#include <cstring>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace cambricon::offset_rms;
namespace rt = infini::rt::runtime;
constexpr auto device = Device::Type::kCambricon;

void *owner(const Context &ctx) {
  if (!ctx.stream || ctx.device.type() != device) return nullptr;
  const auto g = rt::CurrentGraphContext(static_cast<cnrtQueue_t>(ctx.stream));
  if (!g.valid() || g.scope != rt::GraphContext::Scope::Native || g.device != ctx.device)
    return nullptr;
  return g.context;
}

const Word *read_bf(const Tensor &t) { return static_cast<const Word *>(t.data()); }
Word *write_bf(const Tensor &t) { return const_cast<Word *>(read_bf(t)); }

template<class C>
class Offset final : public sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static constexpr bool back = std::is_same_v<C, contracts::RmsNormBackward> ||
                               std::is_same_v<C, contracts::ResidualRmsNormBackward>;
  static constexpr bool residual = std::is_same_v<C, contracts::ResidualRmsNorm> ||
                                   std::is_same_v<C, contracts::ResidualRmsNormBackward>;
  void *context_;
  std::size_t bytes_ = 0;

  static const Tensor &input(const Args &a) {
    if constexpr (back && residual) return a.sum;
    else return a.x;
  }

public:
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    const auto &x = input(a);
    if (v.mode != 1 || x.size(1) != width || x.size(0) > 1024 ||
        !x.IsContiguous() || !a.w.IsContiguous() || !a.r.IsContiguous())
      return Support::No("expected dense OFFSET RMSNorm with width 2560 and at most 1024 rows");
    if constexpr (back) {
      if (!a.dx.IsContiguous() || !a.dy.IsContiguous() || (a.dw && !a.dw->IsContiguous()))
        return Support::No("expected dense gradients");
      if constexpr (residual)
        if (!a.dskip.IsContiguous() || (a.dsum && !a.dsum->IsContiguous()))
          return Support::No("expected dense residual gradients");
    } else {
      if (!a.y.IsContiguous()) return Support::No("expected dense output");
      if constexpr (residual)
        if (!a.skip.IsContiguous() || !a.sum.IsContiguous())
          return Support::No("expected dense residual operands");
    }
    cnrtDeviceProp_t prop{};
    int isa = 0;
    if (!owner(ctx) || cnrtGetDeviceProperties(&prop, ctx.device.index()) != cnrtSuccess ||
        std::strcmp(prop.name, "MLU590-M9D") != 0 ||
        cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, ctx.device.index()) != cnrtSuccess || isa != 592)
      return Support::No("expected an owned native MLU590-M9D queue");
    return Support::Yes();
  }

  Offset(const Context &ctx, const Args &a, const Attrs &) : context_(owner(ctx)) {
    if (!context_) throw std::invalid_argument("missing OFFSET RMSNorm context");
    if constexpr (back) {
      if (a.dw) bytes_ = workers * width * sizeof(float);
    }
  }
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }
  Support binding_support(const Context &ctx) const override {
    return owner(ctx) == context_ ? Support::Yes() : Support::No("OFFSET RMSNorm context changed");
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto &x = input(a);
    Rows rows{read_bf(x), read_bf(a.w), int(x.size(0)), v.eps};
    if constexpr (back) {
      rows.dy = read_bf(a.dy);
      rows.out = write_bf(a.dx);
      rows.saved = static_cast<const float *>(a.r.data());
      const Tensor *skip = nullptr, *dsum = nullptr;
      if constexpr (residual) {
        skip = &a.dskip;
        rows.dskip = write_bf(a.dskip);
        if (a.dsum) {
          dsum = &*a.dsum;
          rows.dsum = read_bf(*dsum);
        }
      }
      if (a.dw) {
        cambricon::cnnl::check_workspace(ctx, bytes_, {&x, &a.w, &a.r, &a.dy, &a.dx, &*a.dw, skip, dsum});
        rows.dw = write_bf(*a.dw);
        rows.partials = static_cast<float *>(ctx.workspace);
      }
    } else {
      rows.out = write_bf(a.y);
      rows.inverse = static_cast<float *>(const_cast<void *>(a.r.data()));
      if constexpr (residual) {
        rows.skip = read_bf(a.skip);
        rows.sum = write_bf(a.sum);
      }
    }
    launch(static_cast<cnrtQueue_t>(ctx.stream), rows);
  }
};

template<class C> void add(sdk::Registry &r) {
  auto p = sdk::source::make_provider<Offset<C>>(std::string("cambricon.bang.offset.") + C::key);
  p.device = device;
  r.add<C>(std::move(p));
}
struct OffsetTraining {
  static void publish(sdk::Registry &);
};
void OffsetTraining::publish(sdk::Registry &r) {
  add<contracts::RmsNormWithStats>(r);
  add<contracts::RmsNormBackward>(r);
  add<contracts::ResidualRmsNorm>(r);
  add<contracts::ResidualRmsNormBackward>(r);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, OffsetTraining)

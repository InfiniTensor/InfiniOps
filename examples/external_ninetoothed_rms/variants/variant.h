#pragma once

#include "../providers/row.h"
#include <infini/ops/contracts/rms_norm.h>
#include <infini/ops/source_provider.h>

namespace nine::variants {
using Op = contracts::RmsNorm;

class Plan final : public RowPlan<Op> {
public:
  using RowPlan<Op>::RowPlan;
  void execute(const Context &ctx, const Op::Args &a, const Op::Attrs &attrs) override {
    launch(ctx, a.input, a.weight, a.out, attrs.eps);
  }
};

template <std::size_t N>
sdk::Provider<Op> describe(const char *id, const char *entry, const Image (&images)[N]) {
  const auto image = [&images](const Op::Args &a) {
    return lookup(a.input, a.weight, a.out, images);
  };
  return {id, Op::hash,
      [image](const Context &ctx, const Op::Args &a, const Op::Attrs &) {
        if (ctx.device.type() != Device::Type::kNvidia || !compatible(ctx.device, image(a)))
          return Support::No("no compatible NineToothed image");
        if (ctx.stream) {
          CUcontext active{}, owner{};
          triton_cuda_aot::check(cuCtxGetCurrent(&active), "query current context");
          triton_cuda_aot::check(cuStreamGetCtx(static_cast<CUstream>(ctx.stream), &owner),
                                 "query stream context");
          if (active != owner)
            return Support::No("foreign NineToothed stream");
        }
        return Support::Yes();
      },
      [image, entry](const Context &ctx, const Op::Args &a, const Op::Attrs &) {
        CUstreamCaptureStatus status{};
        triton_cuda_aot::check(cuStreamIsCapturing(static_cast<CUstream>(ctx.stream), &status),
                               "query capture before NineToothed prepare");
        if (status != CU_STREAM_CAPTURE_STATUS_NONE)
          throw std::invalid_argument("prepare NineToothed before capture");
        return std::make_unique<Plan>(ctx.device, *image(a), entry);
      }, Device::Type::kNvidia};
}
} // namespace nine::variants

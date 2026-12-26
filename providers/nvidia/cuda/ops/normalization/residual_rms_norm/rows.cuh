#pragma once
#include <infini/ops/source_provider.h>
#include "../../../plan_metadata.h"
#include "../../../../../common/aten/operators/gpu/bfloat16.h"
#include "../../../../../common/aten/operators/gpu/norm_reduce.h"

namespace infini::ops::nvidia::residual {
using aten_ops::gpu::Bits;
using aten_ops::gpu::narrow;
using aten_ops::gpu::widen;
using aten_ops::gpu::norm_detail::block_sum;

inline const Bits *read(const Tensor &t) { return static_cast<const Bits *>(t.data()); }
inline Bits *write(const Tensor &t) { return const_cast<Bits *>(read(t)); }

template<class C>
struct Rows : sdk::Implementation<C> {
  PlanMetadata owner;
  bool capture_safe() const override { return true; }

  Support binding_support(const Context &ctx) const override {
    if (!owner.compatible(static_cast<cudaStream_t>(ctx.stream)))
      return Support::No("residual RMSNorm requires its preparing CUDA context");
    return Support::Yes();
  }

  static Support supports(const Context &ctx, const typename C::Args &a, const typename C::Attrs &) {
    int device = -1;
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread ||
        !PlanMetadata::accepts(stream) || cudaGetDevice(&device) != cudaSuccess ||
        device != ctx.device.index())
      return Support::No("residual RMSNorm requires an explicit stream on the active device");
    bool dense = true;
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      dense = dense && t.device() == ctx.device && t.IsContiguous();
    });
    if (!dense || a.sum.size(0) > 8192 || a.sum.size(1) > 5120)
      return Support::No("residual RMSNorm requires contiguous rows, L <= 8192 and C <= 5120");
    return Support::Yes();
  }
};

// Preserve the logical lanes and warp reduction order of the GPU norm family.
// For full training rows avoid dynamic item counts and per-element predicates.
template<class Launch>
void dispatch(int width, Launch launch) {
  using std::integral_constant;
  if (width <= 128) launch(integral_constant<int, 128>{}, integral_constant<int, 1>{});
  else if (width <= 256) launch(integral_constant<int, 256>{}, integral_constant<int, 1>{});
  else if (width <= 1024) launch(integral_constant<int, 256>{}, integral_constant<int, 4>{});
  else if (width == 4096) launch(integral_constant<int, 512>{}, integral_constant<int, 8>{});
  else launch(integral_constant<int, 512>{}, integral_constant<int, 10>{});
}
} // namespace infini::ops::nvidia::residual

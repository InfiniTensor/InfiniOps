#pragma once

#include <infini/ops/contracts/resize_bilinear2d.h>

#include <mcr/mc_runtime.h>
#include "device_kernel.cuh"

namespace infini::ops::metax::resize_bilinear2d {
using Contract = contracts::ResizeBilinear2d;
using resize_bilinear2d_detail::Layout;
inline constexpr auto device = Device::Type::kMetax;
inline constexpr char provider_family[] = "pilot.metax.resize_bilinear2d.0";

INFINIOPS_INTERNAL Support supported_layout(const Context &, const Contract::Args &, const Contract::Attrs &);
INFINIOPS_INTERNAL mcCtx_t require_context(const Context &);
INFINIOPS_INTERNAL Layout prepare_layout(const Tensor &input, const Tensor &out, bool align);
INFINIOPS_INTERNAL void submit(const Context &, const Contract::Args &, const Layout &);
} // namespace infini::ops::metax::resize_bilinear2d

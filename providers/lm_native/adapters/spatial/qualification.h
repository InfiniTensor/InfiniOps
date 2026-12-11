#pragma once
#include <infini/ops/runtime.h>
#include <limits>
#include <optional>
#include <vector>
#if defined(WITH_NVIDIA) && WITH_NVIDIA
#include <cuda_runtime_api.h>
#endif

namespace infini::ops::compat::native_qualification {
INFINIOPS_INTERNAL inline std::string pad_constant_mode_v1(const Tensor &) { return "constant"; }
INFINIOPS_INTERNAL inline std::optional<double> pad_fill_v1(double value) { return value; }
INFINIOPS_INTERNAL inline std::vector<int64_t> resize_output_size_v1(const Tensor &out) {
  return {static_cast<int64_t>(out.size(2)), static_cast<int64_t>(out.size(3))};
}
INFINIOPS_INTERNAL inline bool convolution_transposed_v1(const Tensor &) { return false; }
INFINIOPS_INTERNAL inline std::vector<int64_t> convolution_output_padding_v1(const Tensor &input) {
  return std::vector<int64_t>(input.ndim() - 2, 0);
}
INFINIOPS_INTERNAL inline Support spatial_nvidia_owner_v1(const Context &ctx) {
#if defined(WITH_NVIDIA) && WITH_NVIDIA
  int current = -1;
  if (ctx.device.type() != Device::Type::kNvidia || cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index())
    return Support::No("pinned spatial provider requires its owning NVIDIA device");
  return Support::Yes();
#else
  (void)ctx;
  return Support::No("NVIDIA spatial provider is not built");
#endif
}
INFINIOPS_INTERNAL inline Support pad_constant_v1(const Context &ctx, const Tensor &, const Tensor &,
    const std::vector<int64_t> &, double) {
  // The native static supports owns mode, layout, rank and device bounds.
  return spatial_nvidia_owner_v1(ctx);
}
INFINIOPS_INTERNAL inline Support resize_bilinear2d_v1(const Context &ctx, const Tensor &, const Tensor &,
    bool, const std::optional<double> &, const std::optional<double> &) {
  return spatial_nvidia_owner_v1(ctx);
}
INFINIOPS_INTERNAL inline Support convolution_v1(const Context &ctx, const Tensor &, const Tensor &,
    const std::optional<Tensor> &, const Tensor &out, const std::vector<int64_t> &,
    const std::vector<int64_t> &, const std::vector<int64_t> &, int64_t) {
  auto support = spatial_nvidia_owner_v1(ctx);
  if (!support) return support;
#if defined(WITH_NVIDIA) && WITH_NVIDIA
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, ctx.device.index()) != cudaSuccess || p.maxThreadsPerBlock < 128)
    return Support::No("pinned convolution device block capability is unavailable");
  const auto block = p.maxThreadsPerBlock >= 1024 ? 1024 : p.maxThreadsPerBlock >= 512 ? 512 :
                     p.maxThreadsPerBlock >= 256 ? 256 : 128;
  // The pinned CUDA kernel forms linear from unsigned blockIdx/threadIdx.
  if (out.numel() > std::numeric_limits<unsigned>::max() ||
      (out.numel() && (out.numel() - 1) / block + 1 > std::size_t(p.maxGridSize[0])))
    return Support::No("pinned convolution output exceeds the native grid/index domain");
#else
  (void)out;
#endif
  return support;
}
} // namespace infini::ops::compat::native_qualification

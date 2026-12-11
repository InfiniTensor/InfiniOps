#pragma once
#include <infini/ops/rules/w4_marlin_v1.h>
#if defined(WITH_NVIDIA) && WITH_NVIDIA
#include <cuda_runtime_api.h>
#endif

namespace infini::ops::compat::native_qualification {
// Empty views are only the legacy ABI representation of a missing operand.
// The returned metadata belongs to the generated argument tuple, not a cache.
INFINIOPS_INTERNAL inline Tensor w4_optional_i32_v1(const std::optional<Tensor> &t, const Tensor &reference) {
  return t ? *t : Tensor(nullptr, {0}, DataType::kInt32, reference.device());
}
INFINIOPS_INTERNAL inline Tensor w4_optional_float_v1(const std::optional<Tensor> &t, const Tensor &reference) {
  return t ? *t : Tensor(nullptr, {0}, reference.dtype(), reference.device());
}
INFINIOPS_INTERNAL inline int64_t w4_columns_v1(const Tensor &scales) { return scales.size(1); }
INFINIOPS_INTERNAL inline int64_t w4_repack_k_v1(const Tensor &out) { return out.size(0) * 16; }
INFINIOPS_INTERNAL inline int64_t w4_repack_n_v1(const Tensor &out) { return out.size(1) / 2; }
namespace w4_detail {
inline bool dims(std::size_t k, std::size_t n) {
  const auto limit = std::size_t(std::numeric_limits<int>::max());
  return k && n && k % 128 == 0 && n % 64 == 0 && k <= limit && n <= limit / 2 && k / 8 <= limit / n;
}
inline bool group(int64_t g) { return g == -1 || g == 32 || g == 64 || g == 128; }
inline bool buffer(const Tensor &t, std::size_t alignment, bool contiguous = true) {
  return (!contiguous || t.IsContiguous()) &&
      (!t.data() || reinterpret_cast<std::uintptr_t>(t.data()) % alignment == 0);
}
inline bool buffer(const std::optional<Tensor> &t, std::size_t alignment) { return !t || buffer(*t, alignment); }
inline Support device(const Context &ctx) {
  if (ctx.device.type() != Device::Type::kNvidia || ctx.device.index() < 0)
    return Support::No("pinned Marlin requires an NVIDIA device");
#if defined(WITH_NVIDIA) && WITH_NVIDIA
  // Query a device explicitly: unlike preparation, a support query must not
  // change the caller's current CUDA device or set kernel launch attributes.
  int count = 0, major = 0, sms = 0, shared = 0;
  const int index = ctx.device.index();
  if (cudaGetDeviceCount(&count) != cudaSuccess || index >= count ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, index) != cudaSuccess || major < 8 ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, index) != cudaSuccess || sms <= 0 ||
      cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, index) != cudaSuccess || shared <= 0)
    return Support::No("pinned Marlin requires an existing SM80+ device and valid launch limits");
  return Support::Yes();
#else
  return Support::No("pinned Marlin NVIDIA implementation is not built");
#endif
}
} // namespace w4_detail
INFINIOPS_INTERNAL inline Support w4_parameters_v1(const Context &ctx, const Tensor &scales,
    const Tensor &scales_out, const std::optional<Tensor> &qzeros, const std::optional<Tensor> &zeros_out,
    int64_t scheme, int64_t k, int64_t group) {
  (void)scheme;
  if (k <= 0 || !w4_detail::dims(k, scales.size(1)) || !w4_detail::group(group) ||
      scales.size(0) > std::size_t(std::numeric_limits<int>::max()) / scales.size(1) ||
      !w4_detail::buffer(scales, 4) || !w4_detail::buffer(scales_out, 4) ||
      !w4_detail::buffer(qzeros, 4) || !w4_detail::buffer(zeros_out, 4))
    return Support::No("pinned Marlin parameter dimensions, contiguous layout or alignment are unsupported");
  return w4_detail::device(ctx);
}
INFINIOPS_INTERNAL inline Support w4_repack_v1(const Context &ctx, const Tensor &qweight,
    const Tensor &out, const std::optional<Tensor> &perm, int64_t) {
  if (!w4_detail::dims(out.size(0) * 16, out.size(1) / 2) ||
      !w4_detail::buffer(qweight, 16) || !w4_detail::buffer(out, 16) || !w4_detail::buffer(perm, 16))
    return Support::No("pinned Marlin repack dimensions, contiguous layout or alignment are unsupported");
  return w4_detail::device(ctx);
}
INFINIOPS_INTERNAL inline Support w4_gemm_v1(const Context &ctx, const Tensor &a, const Tensor &weight,
    const Tensor &scales, const Tensor &out, const std::optional<Tensor> &zeros,
    const std::optional<Tensor> &g_idx, const std::optional<Tensor> &perm, const std::optional<Tensor> &bias,
    int64_t, int64_t group, bool full, float) {
  const auto m = a.size(0), k = a.size(1), n = out.size(1), g = scales.size(0);
  const auto limit = std::size_t(std::numeric_limits<int>::max());
  if (!w4_detail::dims(k, n) || !w4_detail::group(group) || m > limit / k || m > limit / n || g > limit / n ||
      a.stride(1) != 1 || a.stride(0) < int64_t(k) || a.stride(0) % 8 || a.stride(0) > int64_t(limit) ||
      !w4_detail::buffer(a, 16, false) || !w4_detail::buffer(weight, 16) ||
      !w4_detail::buffer(scales, 16) || !w4_detail::buffer(out, 16) || !w4_detail::buffer(zeros, 16) ||
      !w4_detail::buffer(g_idx, full ? 4 : 16) || !w4_detail::buffer(perm, 4) || !w4_detail::buffer(bias, 4))
    return Support::No("pinned Marlin GEMM indexing, row layout or operand alignment is unsupported");
  return w4_detail::device(ctx);
}
} // namespace infini::ops::compat::native_qualification

#pragma once

#include <infini/ops/detail/device_properties.h>
#include <infini/ops/runtime.h>
#include <cambricon_decode_profile.h>
#include <cnrt.h>
#include <cstring>

namespace infini::ops::cambricon::decode {
// Capability checks are made when preparing a Plan, outside native capture.
// The ordinary contract still decides eager support. The build profile
// describes BF16 decode only, not arbitrary BANG or CNNL programs.
inline bool runtime_matches(const Context &ctx) {
  int current = -1;
  device_properties::DeviceName<cnrtDeviceProp_t> prop{};
  if (!ctx.stream || cnrtGetDevice(&current) != cnrtSuccess ||
      current != ctx.device.index() ||
      !device_properties::read(prop, current, cnrtGetDeviceProperties, cnrtSuccess) ||
      std::strcmp(prop.name, device) != 0)
    return false;
  int major = 0, minor = 0, patch = 0;
  if (cnrtGetLibVersion(&major, &minor, &patch) != cnrtSuccess ||
      major != cnrt_version[0] || minor != cnrt_version[1] || patch != cnrt_version[2])
    return false;
  return true;
}

inline constexpr std::size_t hidden = query_heads * head_width;
inline constexpr std::size_t packed_qkv = hidden + 2 * kv_heads * head_width;

inline bool batch(std::size_t rows) {
  return rows && rows <= max_batch;
}

inline bool bf16(const Tensor &t) {
  return t.dtype() == DataType::kBFloat16;
}

inline bool residual_matrix(const Tensor &t) {
  return t.ndim() == 2 && batch(t.size(0)) && t.size(1) == hidden && t.IsContiguous();
}

inline bool decode_cast(const Tensor &x, const Tensor &out) {
  if (x.ndim() != 2 || !batch(x.size(0)) || !x.IsContiguous() || !out.IsContiguous())
    return false;
  const bool promote = bf16(x) && out.dtype() == DataType::kFloat32;
  if (x.size(1) == vocabulary) return promote;
  return x.size(1) == hidden && (promote || (x.dtype() == DataType::kFloat32 && bf16(out)));
}

inline bool projection(const Tensor &a, const Tensor &b, const Tensor &y) {
  if (a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2 ||
      !bf16(a) || !batch(a.size(0)) || !a.IsContiguous() || !y.IsContiguous() ||
      b.stride(0) != 1 || b.stride(1) != std::ptrdiff_t(b.size(0)))
    return false;
  const auto in = a.size(1), out = y.size(1);
  return (in == hidden && (out == packed_qkv || out == hidden ||
                           out == 2 * activation_width || out == vocabulary)) ||
         (in == activation_width && out == hidden);
}

inline bool norm(const Tensor &x, const Tensor &weight) {
  if (!bf16(x) || !bf16(weight) || !weight.IsContiguous()) return false;
  if (x.ndim() == 2 && x.size(1) == hidden)
    return batch(x.size(0)) && x.IsContiguous();
  if (x.size(-1) != head_width || x.stride(-1) != 1) return false;
  if (x.ndim() == 3)
    return batch(x.size(0)) && (x.size(1) == query_heads || x.size(1) == kv_heads) &&
           x.stride(1) == std::ptrdiff_t(head_width);
  return x.ndim() == 2 && x.IsContiguous() &&
         ((x.size(0) % query_heads == 0 && batch(x.size(0) / query_heads)) ||
          (x.size(0) % kv_heads == 0 && batch(x.size(0) / kv_heads)));
}
} // namespace infini::ops::cambricon::decode

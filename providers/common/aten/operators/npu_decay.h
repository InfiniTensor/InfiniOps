#pragma once

#include "kernel.h"
#include <torch_npu/csrc/core/npu/NPUStream.h>

extern "C" void launch_npu_decay(void *stream, unsigned char *a, unsigned char *b,
    unsigned char *alog, unsigned char *bias, unsigned char *dg, unsigned char *db,
    unsigned char *y, unsigned char *p, unsigned char *dlog, unsigned char *dbias,
    unsigned rows, unsigned heads, unsigned flags);

namespace infini::ops::aten_ops {
template<bool Reverse, typename Args, typename Attrs>
bool npu_decay(const Args &a, const Attrs &v) {
  const auto rows = a.a.size(1), heads = a.a.size(2);
  if (rows > 192 || heads % 16 || heads > 16 * 48 || v.softplus_beta != 1 ||
      v.threshold != 20 || !a.a.IsContiguous() || !a.b0.IsContiguous() ||
      !a.a_log.IsContiguous() || !a.dt_bias.IsContiguous()) return false;
  auto ptr = [](const Tensor &x) {
    return static_cast<unsigned char *>(const_cast<void *>(x.data()));
  };
  auto stream = c10_npu::getCurrentNPUStream().stream();
  if constexpr (Reverse) {
    if (!a.dg.IsContiguous() || !a.dbeta.IsContiguous() || !a.da.IsContiguous() ||
        !a.db0.IsContiguous() || (a.da_log && !a.da_log->IsContiguous()) ||
        (a.ddt_bias && !a.ddt_bias->IsContiguous())) return false;
    const unsigned flags = 1 | (a.da_log ? 2 : 0) | (a.ddt_bias ? 4 : 0);
    launch_npu_decay(stream, ptr(a.a), ptr(a.b0), ptr(a.a_log), ptr(a.dt_bias), ptr(a.dg),
                     ptr(a.dbeta), ptr(a.da), ptr(a.db0), a.da_log ? ptr(*a.da_log) : nullptr,
                     a.ddt_bias ? ptr(*a.ddt_bias) : nullptr, rows, heads, flags);
  } else {
    if (!a.g.IsContiguous() || !a.beta.IsContiguous()) return false;
    launch_npu_decay(stream, ptr(a.a), ptr(a.b0), ptr(a.a_log), ptr(a.dt_bias), nullptr,
                     nullptr, ptr(a.g), ptr(a.beta), nullptr, nullptr, rows, heads, 0);
  }
  return true;
}
} // namespace infini::ops::aten_ops

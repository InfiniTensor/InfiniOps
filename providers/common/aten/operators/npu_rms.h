#pragma once
#include "kernel.h"
#include <torch_npu/csrc/core/npu/NPUStream.h>
#ifdef INFINIOPS_ATEN_ASCENDC_RMS_BACKWARD
#include <acl/acl_rt.h>
#include <cstring>
#endif

extern "C" void launch_npu_rms(void *stream, void *x, void *skip, void *weight, void *y,
                               void *sum, void *r, unsigned rows, unsigned width,
                               float eps, unsigned flags);
#ifdef INFINIOPS_ATEN_ASCENDC_RMS_BACKWARD
extern "C" void launch_npu_rms_backward(void *stream, void *dy, void *x, void *w, void *r,
                                        void *dx, void *dw, void *partial, unsigned rows,
                                        unsigned width, unsigned parts, unsigned offset);
#endif
namespace infini::ops::aten_ops {
#ifdef INFINIOPS_ATEN_ASCENDC_RMS_BACKWARD
inline bool npu_rms_backward(const Tensor &dy, const Tensor &x, const Tensor &w,
                             const Tensor &r, const Tensor &dx,
                             const std::optional<Tensor> &dw, bool offset) {
  // Contract validation supplies BF16 matrices, FP32 statistics, disjoint
  // outputs and valid attributes. Each of 32 parts holds at most 32 rows.
  constexpr unsigned parts = 32;
  const auto rows = x.size(0), width = x.size(1);
  if (rows < 128 || rows > parts * 32 || width < 1024 || width > 5120 || width % 128 ||
      !x.IsContiguous() || !dy.IsContiguous() || !w.IsContiguous() || !r.IsContiguous() ||
      !dx.IsContiguous() || (dw && !dw->IsContiguous())) return false;
  const char *soc = aclrtGetSocName();
  if (!soc || std::strcmp(soc, "Ascend910B2C") != 0) return false;

  auto address = [](const Tensor &t) { return const_cast<void *>(t.data()); };
  auto partial = dw ? at::empty({parts, int64_t(width)}, view(r).options()) : at::Tensor();
  // Drain queued ATen producers before submitting both native kernels on
  // the allocation stream. No retry is safe after the first submission.
  auto stream = c10_npu::getCurrentNPUStream().stream(/*need_empty=*/true);
  launch_npu_rms_backward(stream, address(dy), address(x), address(w), address(r),
                          address(dx), dw ? address(*dw) : nullptr,
                          dw ? partial.data_ptr() : nullptr, rows, width, parts, offset);
  return true;
}
#endif

inline bool npu_rms(const Tensor &x, const Tensor &w, const Tensor &y, const Tensor &r,
                    float eps, bool offset, const Tensor *skip = nullptr,
                    const Tensor *sum = nullptr) {
  if (x.ndim() != 2 || x.size(1) % 128 || x.size(1) > 5120 || x.size(0) > 512 ||
      !x.IsContiguous() || !w.IsContiguous() || !y.IsContiguous() || !r.IsContiguous() ||
      (skip && (!skip->IsContiguous() || !sum->IsContiguous()))) return false;
  auto address = [](const Tensor &t) { return const_cast<void *>(t.data()); };
  launch_npu_rms(c10_npu::getCurrentNPUStream().stream(), address(x),
                 skip ? address(*skip) : nullptr, address(w), address(y),
                 sum ? address(*sum) : nullptr, address(r), x.size(0), x.size(1),
                 eps, 2 * offset + (skip != nullptr));
  return true;
}
} // namespace infini::ops::aten_ops

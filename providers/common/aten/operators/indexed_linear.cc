#include "kernel.h"
#include <infini/ops/contracts/indexed_linear.h>
#include <infini/ops/contracts/indexed_linear_backward.h>
#ifdef INFINIOPS_ATEN_ASCENDC
#include <torch_npu/csrc/core/npu/NPUStream.h>
extern "C" void launch_npu_indexed(void *, unsigned char *, unsigned char *, unsigned char *,
                                   unsigned char *, unsigned char *, unsigned char *,
                                   unsigned, unsigned, int64_t);
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
#include "gpu/head.h"
#endif

namespace infini::ops::aten_ops {
namespace {
#ifdef INFINIOPS_ATEN_ASCENDC
bool indexed(const Tensor &x, const Tensor &w, const Tensor &ids, const Tensor &scores,
             const Tensor *dx = nullptr, const Tensor *dw = nullptr) {
  if (x.size(1) > 5120 || x.size(1) % 128 || !x.IsContiguous() || !w.IsContiguous() ||
      !ids.IsContiguous() || !scores.IsContiguous() || (dx && !dx->IsContiguous()) ||
      (dw && !dw->IsContiguous())) return false;
  auto ptr = [](const Tensor &t) { return static_cast<unsigned char *>(const_cast<void *>(t.data())); };
  launch_npu_indexed(c10_npu::getCurrentNPUStream().stream(), ptr(x), ptr(w), ptr(ids),
                     ptr(scores), dx ? ptr(*dx) : nullptr, dw ? ptr(*dw) : nullptr,
                     x.size(1), ids.numel(), w.stride(0));
  return true;
}
#endif

struct Candidates : Kernel<contracts::IndexedLinear> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &) {
#ifdef INFINIOPS_ATEN_ASCENDC
    if (a.x.size(0) == 1 && a.ids.numel() >= 2 && a.ids.numel() <= 5 && indexed(a.x, a.w, a.ids, a.scores)) return;
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (a.x.size(0) == 1 && a.ids.numel() >= 2 && a.ids.numel() <= 5 &&
        a.x.IsContiguous() && a.ids.IsContiguous() && a.scores.IsContiguous() &&
        a.w.stride(1) == 1 && a.x.size(1) <= (1 << 20)) {
      gpu::candidates(a.x.data(), a.w.data(), static_cast<const int64_t *>(a.ids.data()),
                      static_cast<float *>(const_cast<void *>(a.scores.data())),
                      a.x.size(1), a.ids.size(0), a.w.stride(0));
      return;
    }
#endif
    const auto rows = view(a.w).index_select(0, view(a.ids));
    view(a.scores).copy_(at::mm(view(a.x), rows.t()));
  }
};

struct CandidatesBackward : Kernel<contracts::IndexedLinearBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &) {
#ifdef INFINIOPS_ATEN_ASCENDC
    if (a.x.size(0) == 1 && a.ids.numel() >= 2 && a.ids.numel() <= 5 && indexed(a.x, a.w, a.ids, a.dscores, &a.dx, a.dw_rows ? &*a.dw_rows : nullptr)) return;
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (a.x.size(0) == 1 && a.ids.numel() >= 2 && a.ids.numel() <= 5 &&
        a.x.IsContiguous() && a.ids.IsContiguous() && a.dscores.IsContiguous() &&
        a.dx.IsContiguous() && (!a.dw_rows || a.dw_rows->IsContiguous()) &&
        a.w.stride(1) == 1 && a.x.size(1) <= (1 << 20)) {
      gpu::candidates_backward(a.x.data(), a.w.data(), static_cast<const int64_t *>(a.ids.data()),
                               static_cast<const float *>(a.dscores.data()),
                               const_cast<void *>(a.dx.data()),
                               a.dw_rows ? const_cast<void *>(a.dw_rows->data()) : nullptr,
                               a.x.size(1), a.ids.size(0), a.w.stride(0));
      return;
    }
#endif
    auto grad = view(a.dscores).to(at::kBFloat16);
    auto dx = view(a.dx);
    at::mm_out(dx, grad, view(a.w).index_select(0, view(a.ids)));
    if (a.dw_rows) {
      auto rows = view(*a.dw_rows);
      // A single input row is an outer product with no reduction.
      if (grad.size(0) == 1) at::mul_out(rows, grad.t(), view(a.x));
      else at::mm_out(rows, grad.t(), view(a.x));
    }
  }
};
} // namespace
} // namespace infini::ops::aten_ops

struct AtenIndexedLinear {
  static void publish(infini::ops::sdk::Registry &r);
};

void AtenIndexedLinear::publish(infini::ops::sdk::Registry &r) {
  using namespace infini::ops::aten_ops;
  bind<Candidates>(r);
  bind<CandidatesBackward>(r);
}

INFINIOPS_IMPLEMENTATION(GROUP, AtenIndexedLinear)

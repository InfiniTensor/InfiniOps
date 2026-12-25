#include "kernel.h"
#include <infini/ops/contracts/lora_linear.h>
#include <infini/ops/contracts/lora_linear_backward.h>
#ifdef INFINIOPS_ATEN_DTK
#include "dtk/lora.h"
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
#include "gpu/lora.h"
#endif
#include <torch/version.h>
#ifdef INFINIOPS_ATEN_CUBLAS
#include <ATen/cuda/CUDABlas.h>
#if CUDA_VERSION >= 12000
#include "gpu/lora_lt.h"
#endif
#elif defined(INFINIOPS_ATEN_MCBLAS)
#include <mcblas/mcblas.h>
// MACA exports the stream-local accessor in torch_cuda without CUDA headers.
namespace at::cuda { mcblasHandle_t getCurrentCUDABlasHandle(); }
#ifdef INFINIOPS_ATEN_GPU_KERNELS
#include "maca/lora.h"
#endif
#endif
#include <algorithm>
#include <limits>


namespace infini::ops::aten_ops {
namespace {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
bool adapter(const at::Tensor &z, const Tensor &weight, const at::Tensor &dst,
             float scale, bool reverse) {
#ifdef INFINIOPS_ATEN_BANG
  // A vector core holds the complete rank-8 weight in NRAM. Larger token
  // counts favour the device GEMM, especially in the reverse pass.
  if (dst.size(1) % 128 || dst.size(1) > (reverse ? 3584 : 2560) ||
      dst.size(0) > (reverse ? 160 : 384))
    return false;
#elif defined(INFINIOPS_ATEN_CUBLAS)
  if (dst.size(0) > (reverse || dst.size(1) % 32 ? 512 : 1024)) return false;
#elif defined(INFINIOPS_ATEN_MCBLAS) || defined(USE_MACA)
  // mcBLAS and a scalar rank-8 dot can round to different BF16 values.
  // Preserve the library projection before residual cancellation.
  if (!reverse || dst.size(0) > 256) return false;
#endif
  if (!z.is_contiguous() || !weight.IsContiguous() || !dst.is_contiguous() ||
      z.size(1) != 8 || dst.size(0) > 65535 * 4 || dst.size(1) > 65536 ||
      dst.numel() > INT32_MAX || (reinterpret_cast<uintptr_t>(z.data_ptr()) & 15) ||
      (!reverse && (reinterpret_cast<uintptr_t>(weight.data()) & 15))) return false;
#ifdef INFINIOPS_ATEN_DTK
  if (!reverse) return dtk::add_rank8(z.data_ptr(), weight.data(), dst.data_ptr(),
                                      dst.size(0), dst.size(1), scale);
#endif
  gpu::add_adapter(z.data_ptr(), weight.data(), dst.data_ptr(), dst.size(0), dst.size(1), scale, reverse);
  return true;
}
#endif

// Only partition independent output dimensions. No split reduction, padding
// or intermediate full-size projection is required.
template<bool Reverse>
void project(at::Tensor &out, const at::Tensor &x, const at::Tensor &weight) {
  const auto w = Reverse ? weight : weight.t();
#if defined(INFINIOPS_ATEN_CUBLAS) && CUDA_VERSION >= 12000
  if (gpu::project_frozen<Reverse>(out, x, weight)) return;
#elif defined(INFINIOPS_ATEN_MCBLAS)
  // Wide gradients can use a faster mcBLAS tile if the output is split
  // into two aligned column ranges with the original leading dimension.
  if (Reverse && x.size(0) <= 192 && w.size(1) > 16384 && w.size(1) <= 24576 &&
      w.size(1) % 512 == 0 && w.size(0) % 256 == 0 &&
      out.is_contiguous() && x.is_contiguous() && w.is_contiguous()) {
    const auto span = w.size(1) / 2;
    for (int i = 0; i < 2; ++i) {
      auto block = out.narrow(1, i * span, span);
      at::mm_out(block, x, w.narrow(1, i * span, span));
    }
    return;
  }
#endif
  at::mm_out(out, x, w);
}

struct LoRA : Kernel<contracts::LoraLinear> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
    auto z = view(a.z), y = view(a.y);
#if defined(INFINIOPS_ATEN_MCBLAS) && defined(INFINIOPS_ATEN_GPU_KERNELS)
    if (!maca::project_pair(a))
#endif
    {
      const auto x = view(a.x);
#ifdef INFINIOPS_ATEN_BANG
      // Overlap host setup for the rank-eight update with the long GEMM.
      project<false>(y, x, view(a.w));
      at::mm_out(z, x, view(a.a).t());
#else
      at::mm_out(z, x, view(a.a).t());
      project<false>(y, x, view(a.w));
#endif
    }
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (adapter(z, a.b0, y, v.scale, false)) return;
#endif
    auto b = view(a.b0);
#ifdef INFINIOPS_ATEN_ASCENDC
    // A singleton batch selects the small-K BMM path without packing a
    // transposed weight. Keep the output BF16 before scaling and addition.
    const bool batched = z.size(1) == 8 && z.is_contiguous() && b.is_contiguous() &&
                         (b.size(0) >= 5120 || (b.size(0) >= 4096 && z.size(0) >= 512));
    auto delta = batched ? at::bmm(z.unsqueeze(0), b.t().unsqueeze(0)).squeeze(0)
                         : at::mm(z, b.t());
#else
    auto delta = at::mm(z, b.t());
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) && (defined(INFINIOPS_ATEN_MCBLAS) || defined(INFINIOPS_ATEN_DTK))
    // On C500 the two library passes have higher throughput for long sequences.
    const bool fuse = backend() != Device::Type::kMetax || y.size(0) <= 512;
    if (fuse && v.scale != 1.0f && y.numel() > 0 && y.numel() <= INT32_MAX && y.numel() % 8 == 0 &&
        y.is_contiguous() && delta.is_contiguous() &&
        !((reinterpret_cast<uintptr_t>(y.data_ptr()) | reinterpret_cast<uintptr_t>(delta.data_ptr())) & 15)) {
      gpu::add_scaled_adapter(delta.data_ptr(), y.data_ptr(), static_cast<int>(y.numel()), v.scale);
      return;
    }
#endif
#ifdef INFINIOPS_ATEN_BANG
    // CNNL can shift the exponent of the rounded BF16 product exactly.
    if (v.scale == 2.0f) {
      y.add_(delta, v.scale);
      return;
    }
#endif
    if (v.scale != 1.0f) delta.mul_(v.scale);
    y.add_(delta);
  }
};

struct LoRABackward : Kernel<contracts::LoraLinearBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
    const auto dy = view(a.dy);
#if defined(INFINIOPS_ATEN_MCBLAS) || defined(INFINIOPS_ATEN_BANG)
    // Issue the long projection first. The independent adapter work
    // below stays on the current stream and only reads the original dy.
    at::Tensor projected;
    if (a.dx) {
      projected = view(*a.dx);
      project<true>(projected, dy, view(a.w));
    }
#endif
    auto du = v.scale == 1.0f ? dy : dy * v.scale;
    auto db = view(a.db0), da = view(a.da);
    const auto dz = at::mm(du, view(a.b0));
#ifdef INFINIOPS_ATEN_GPU_KERNELS
    const auto rows = du.size(0), hidden = du.size(1), features = da.size(1);
    const int max_rows = backend() == Device::Type::kMetax ? 256 :
                         backend() == Device::Type::kNvidia ? 512 : 1024;
    if (dz.size(1) == 8 && rows >= 32 && rows <= max_rows && features % 32 == 0 && hidden % 32 == 0 &&
        features <= 65536 && hidden <= 65536 && a.x.IsContiguous() && a.z.IsContiguous() &&
        da.is_contiguous() && db.is_contiguous() && du.is_contiguous() && dz.is_contiguous() &&
        !((reinterpret_cast<uintptr_t>(a.z.data()) | reinterpret_cast<uintptr_t>(dz.data_ptr())) & 15)) {
      gpu::adapter_parameters(a.x.data(), dz.data_ptr(), du.data_ptr(), a.z.data(),
                              da.data_ptr(), db.data_ptr(), rows, features, hidden);
    } else
#endif
    {
      at::mm_out(db, du.t(), view(a.z));
      at::mm_out(da, dz.t(), view(a.x));
    }
    if (a.dx) {
      // The parameter gradients have consumed dU before the update
      // allocates a temporary on this stream.
      du = at::Tensor();
#if defined(INFINIOPS_ATEN_MCBLAS) || defined(INFINIOPS_ATEN_BANG)
      auto &dx = projected;
#else
      auto dx = view(*a.dx);
      project<true>(dx, dy, view(a.w));
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
      if (adapter(dz, a.a, dx, 1.f, true)) return;
#endif
      dx.add_(at::mm(dz, view(a.a)));
    }
  }
};
} // namespace
} // namespace infini::ops::aten_ops

struct AtenLoraLinear {
  static void publish(infini::ops::sdk::Registry &r);
};

void AtenLoraLinear::publish(infini::ops::sdk::Registry &r) {
  using namespace infini::ops::aten_ops;
  bind<LoRA>(r);
  bind<LoRABackward>(r);
}

INFINIOPS_IMPLEMENTATION(GROUP, AtenLoraLinear)

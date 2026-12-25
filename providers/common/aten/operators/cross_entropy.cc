#include "kernel.h"
#include <infini/ops/contracts/vocab_cross_entropy.h>
#include <infini/ops/contracts/vocab_cross_entropy_backward.h>
#include <infini/ops/contracts/linear_cross_entropy.h>
#include <infini/ops/contracts/linear_cross_entropy_backward.h>
#ifdef INFINIOPS_ATEN_ASCENDC
#include "npu_entropy.h"
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
#include "gpu/head.h"
#endif
#include <torch/version.h>
#ifdef INFINIOPS_ATEN_CUBLAS
#include <ATen/cuda/CUDABlas.h>
#elif defined(INFINIOPS_ATEN_MCBLAS)
#include <mcblas/mcblas.h>
namespace at::cuda { mcblasHandle_t getCurrentCUDABlasHandle(); }
#endif
#include <algorithm>
#include <limits>

namespace infini::ops::aten_ops {
namespace {
constexpr float invalid_loss = std::numeric_limits<float>::quiet_NaN();

#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
bool dense_logits(const at::Tensor &z) {
#ifdef INFINIOPS_ATEN_BANG
  // CNCC's vector reduction requires an aligned row and tile tail.
  if (z.size(1) % 64 != 0 || z.stride(0) % 4 != 0) return false;
#endif
  return (z.scalar_type() == at::kBFloat16 || z.scalar_type() == at::kFloat) &&
         z.size(0) <= 65535 && z.size(1) <= 256 * gpu::ce_block &&
         z.stride(1) == 1 && z.stride(0) >= z.size(1);
}

bool fused_ce(const at::Tensor &z, const at::Tensor &target, const at::Tensor &maximum,
              const at::Tensor &inv, const at::Tensor &loss) {
  if (!dense_logits(z) || !target.is_contiguous() || !maximum.is_contiguous() ||
      !inv.is_contiguous() || !loss.is_contiguous()) return false;
  const auto tiles = (z.size(1) + gpu::ce_block - 1) / gpu::ce_block;
  auto partial = at::empty({z.size(0), tiles, 2}, z.options().dtype(at::kFloat));
  gpu::entropy(z.data_ptr(), z.scalar_type() == at::kBFloat16, target.data_ptr<int64_t>(),
               maximum.data_ptr<float>(), inv.data_ptr<float>(), loss.data_ptr<float>(),
               z.size(0), z.size(1), z.stride(0), partial.data_ptr<float>());
  return true;
}

bool fused_grad(const at::Tensor &z, const at::Tensor &ids, const at::Tensor &maximum,
                const at::Tensor &inv, const at::Tensor &dy, const at::Tensor &out,
                int64_t start, int64_t vocab) {
  if (!dense_logits(z) || !ids.is_contiguous() || !maximum.is_contiguous() ||
      !inv.is_contiguous() || !dy.is_contiguous() || !out.is_contiguous()) return false;
  gpu::entropy_backward(z.data_ptr(), z.scalar_type() == at::kBFloat16, ids.data_ptr<int64_t>(),
                        maximum.data_ptr<float>(), inv.data_ptr<float>(), dy.data_ptr<float>(),
                        out.data_ptr(), z.size(0), z.size(1), z.stride(0), start, vocab);
  return true;
}
#endif

at::Tensor invalid_labels(const at::Tensor &labels, int64_t vocab) {
  return labels.lt(0).logical_or_(labels.ge(vocab));
}

// Reuse the private FP32 logits as probability scratch. Never write to a
// borrowed input. In full rows the caller poisons the invalid dloss entries.
template<bool Full>
at::Tensor score_gradient(at::Tensor logits, const at::Tensor &offsets,
                          const at::Tensor &row_max, const at::Tensor &inverse_sum,
                          const at::Tensor &dloss) {
  auto prob = logits.sub_(row_max.unsqueeze(1)).exp_().mul_(inverse_sum.unsqueeze(1));
  auto index = offsets.clamp(0, logits.size(1) - 1).unsqueeze(1);
  auto selected = prob.gather(1, index);
  if constexpr (Full) selected.sub_(1);
  else selected.sub_(offsets.eq(index.squeeze(1)).to(at::kFloat).unsqueeze(1));
  prob.scatter_(1, index, selected);
  return prob.mul_(dloss.unsqueeze(1));
}

// Bound temporary FP32 logits even for long suffixes. Every row is reduced
// over the full vocabulary. Input logits can alias other read-only tensors.
int64_t row_block(int64_t vocab) {
  return std::max<int64_t>(1, (16LL << 20) / vocab);
}

int64_t projection_block(int64_t rows, int64_t vocab) {
  // Short suffixes fit in one transient 64 MiB FP32 tile. Nothing is
  // saved for backward except the two row statistics.
  if (vocab <= (16LL << 20) / rows) return vocab;
  const auto budget = (8LL << 20) / rows / 256 * 256;
  return std::clamp<int64_t>(budget, 256, 131072);
}

void reduce_logits(at::Tensor z, const at::Tensor &target, at::Tensor maximum,
                   at::Tensor inv, at::Tensor loss, bool borrowed) {
  at::amax_out(maximum, z, 1);
  auto index = target.clamp(0, z.size(1) - 1);
  auto selected = z.gather(1, index.unsqueeze(1)).squeeze(1);
  if (borrowed) z = z - maximum.unsqueeze(1);
  else z.sub_(maximum.unsqueeze(1));
  auto denom = z.exp_().sum(1);
  at::reciprocal_out(inv, denom);
  at::sub_out(loss, maximum, selected);
  loss.add_(denom.log_()).masked_fill_(target.ne(index), invalid_loss);
}

#if defined(INFINIOPS_ATEN_CUBLAS) || defined(INFINIOPS_ATEN_MCBLAS)
#define INFINIOPS_DIRECT_BF16_GEMM
// PyTorch before 2.9 cannot request an FP32 result from BF16 mm. Use the
// handle bound to the active device and stream. Row-major dx = dz * W
// becomes column-major dx^T = W^T * dz^T without a transpose or cast.
void accumulate_projection(at::Tensor &dx, const at::Tensor &dz,
                           const at::Tensor &w, bool first) {
  const auto grad = dz.contiguous();
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  const float one = 1.0f, beta = first ? 0.0f : 1.0f;
#ifdef INFINIOPS_ATEN_MCBLAS
  mcblasPointerMode_t mode;
  TORCH_CHECK(mcblasGetPointerMode(handle, &mode) == MCBLAS_STATUS_SUCCESS &&
              mode == MCBLAS_POINTER_MODE_HOST, "mcBLAS requires host GEMM scalars");
  auto status = mcblasGemmEx(
      handle, MCBLAS_OP_N, MCBLAS_OP_N, static_cast<int>(w.size(1)),
      static_cast<int>(grad.size(0)), static_cast<int>(w.size(0)), &one,
      w.data_ptr(), MACA_R_16BF, static_cast<int>(w.stride(0)),
      grad.data_ptr(), MACA_R_16BF, static_cast<int>(grad.size(1)), &beta,
      dx.data_ptr(), MACA_R_32F, static_cast<int>(dx.size(1)),
      MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT);
  TORCH_CHECK(status == MCBLAS_STATUS_SUCCESS, "mcBLAS BF16 GEMM failed: ", int(status));
#else
  at::cuda::blas::PointerModeGuard guard(handle, CUBLAS_POINTER_MODE_HOST);
  TORCH_CUDABLAS_CHECK(cublasGemmEx(
      handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(w.size(1)),
      static_cast<int>(grad.size(0)), static_cast<int>(w.size(0)), &one,
      w.data_ptr(), CUDA_R_16BF, static_cast<int>(w.stride(0)),
      grad.data_ptr(), CUDA_R_16BF, static_cast<int>(grad.size(1)), &beta,
      dx.data_ptr(), CUDA_R_32F, static_cast<int>(dx.size(1)),
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
#endif
}
#endif

struct VocabCE : Kernel<contracts::VocabCrossEntropy> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &) {
    if (!a.logits.size(0)) return;
#ifdef INFINIOPS_ATEN_ASCENDC
    if (npu_vocab<false>(a)) return;
#endif
    const auto input = view(a.logits);
    const auto ids = view(a.targets);
    auto maximum = view(a.row_max), inv = view(a.inverse_sum), loss = view(a.loss);
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (fused_ce(input, ids, maximum, inv, loss)) return;
#endif
    const auto vocab = input.size(1), block = row_block(vocab);
    for (int64_t start = 0; start < input.size(0); start += block) {
      const int64_t n = std::min(block, input.size(0) - start);
      const auto target = ids.narrow(0, start, n);
      auto z = input.narrow(0, start, n).to(at::kFloat);
      reduce_logits(z, target, maximum.narrow(0, start, n), inv.narrow(0, start, n),
                    loss.narrow(0, start, n), input.scalar_type() == at::kFloat);
    }
  }
};

struct VocabCEBackward : Kernel<contracts::VocabCrossEntropyBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &) {
    if (!a.logits.size(0)) return;
#ifdef INFINIOPS_ATEN_ASCENDC
    if (npu_vocab<true>(a)) return;
#endif
    const auto input = view(a.logits), ids = view(a.targets);
    const auto maximum = view(a.row_max), inv = view(a.inverse_sum);
    auto out = view(a.grad_logits);
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (fused_grad(input, ids, maximum, inv, view(a.grad_loss), out, 0, input.size(1))) return;
#endif
    const auto vocab = input.size(1), block = row_block(vocab);
    const auto dy = view(a.grad_loss).masked_fill(invalid_labels(ids, vocab), invalid_loss);
    for (int64_t start = 0; start < input.size(0); start += block) {
      const int64_t n = std::min(block, input.size(0) - start);
      auto z = input.narrow(0, start, n).to(at::kFloat, false, true);
      out.narrow(0, start, n).copy_(score_gradient<true>(z,
          ids.narrow(0, start, n), maximum.narrow(0, start, n),
          inv.narrow(0, start, n), dy.narrow(0, start, n)));
    }
  }
};

struct LinearCE : Kernel<contracts::LinearCrossEntropy> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &) {
    const auto x = view(a.x), w = view(a.w), ids = view(a.target);
    const auto vocab = w.size(0);
    const auto tile = projection_block(x.size(0), vocab);
    if (tile >= vocab) {
      auto z = at::mm(x, w.t());
      auto maximum = view(a.row_max), inv = view(a.inverse_sum), loss = view(a.loss);
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
      if (fused_ce(z, ids, maximum, inv, loss)) return;
#elif defined(INFINIOPS_ATEN_ASCENDC)
      if (npu_entropy(z, ids, maximum, inv, loss)) return;
#endif
      reduce_logits(z.to(at::kFloat), ids, maximum, inv, loss, false);
      return;
    }
    at::Tensor maximum, total;
    at::Tensor selected;
    for (int64_t start = 0; start < vocab; start += tile) {
      const auto length = std::min(tile, vocab - start);
      auto z = at::mm(x, w.narrow(0, start, length).t()).to(at::kFloat);
      auto offset = start ? ids - start : ids;
      auto clamped = offset.clamp(0, length - 1);
      auto gathered = z.gather(1, clamped.unsqueeze(1)).squeeze(1);
      selected = start ? at::where(offset.eq(clamped), gathered, selected)
                       : gathered.masked_fill_(offset.ne(clamped), invalid_loss);
      auto local = z.amax(1);
      if (start == 0) {
        maximum = local;
        total = z.sub_(maximum.unsqueeze(1)).exp_().sum(1);
      } else {
        auto next = at::maximum(maximum, local);
        total.mul_((maximum - next).exp_()).add_(z.sub_(next.unsqueeze(1)).exp_().sum(1));
        maximum = next;
      }
    }
    view(a.row_max).copy_(maximum);
    auto inv = view(a.inverse_sum), loss = view(a.loss);
    at::reciprocal_out(inv, total);
    at::sub_out(loss, maximum, selected);
    loss.add_(total.log_());
  }
};

// Keep BF16 logits in place for the device kernel. The ATen expression
// releases its FP32 scratch before the subsequent matrix multiplication.
at::Tensor project_grad(const at::Tensor &x, const at::Tensor &rows, const at::Tensor &ids,
                        const at::Tensor &maximum, const at::Tensor &inv, const at::Tensor &dy,
                        int64_t start, int64_t vocab) {
  auto z = at::mm(x, rows.t());
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
  if (fused_grad(z, ids, maximum, inv, dy, z, start, vocab)) return z;
#elif defined(INFINIOPS_ATEN_ASCENDC)
  // CANN does not support aliased input/output addresses for this
  // vector kernel. Keep a separate BF16 gradient until the GEMM.
  {
    auto dz = at::empty(z.sizes(), z.options());
    if (npu_entropy(z, ids, maximum, inv, dy, dz, start, vocab)) return dz;
  }
#endif
  auto grad = dy.masked_fill(invalid_labels(ids, vocab), invalid_loss);
  auto fp = z.to(at::kFloat);
  z = at::Tensor();
  if (rows.size(0) == vocab)
    return score_gradient<true>(fp, ids, maximum, inv, grad).to(at::kBFloat16);
  return score_gradient<false>(fp, start ? ids - start : ids, maximum, inv, grad).to(at::kBFloat16);
}

struct LinearCEBackward : Kernel<contracts::LinearCrossEntropyBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &) {
    const auto x = view(a.x), w = view(a.w), ids = view(a.target);
    const auto maximum = view(a.row_max), inv = view(a.inverse_sum);
    const auto vocab = w.size(0);
    const auto dy = view(a.dloss);
    auto block = projection_block(x.size(0), vocab);
#ifdef INFINIOPS_ATEN_MCBLAS
    // An unaligned reduction dimension makes MACA select a much slower
    // BF16 dX GEMM. Accumulate an aligned prefix and a short tail into
    // FP32, rounding only the final dX. Forward still uses one projection.
    if (block == vocab && vocab >= 4096 && vocab % 16 != 0)
      block = vocab / 256 * 256;
#endif
    if (block >= vocab) {
      auto dz = project_grad(x, w, ids, maximum, inv, dy, 0, vocab);
      // There are no partial gradients to accumulate. Round only the
      // final GEMM result to BF16, as in a standalone linear backward.
      auto dx = view(a.dx);
      at::mm_out(dx, dz, w);
      if (a.dw) {
        auto dw = view(*a.dw);
        at::mm_out(dw, dz.t(), x);
      }
      return;
    }
    // Keep the expanded tile of W below 128 MiB for the supplied hidden sizes.
    // Accumulating BF16 partial results would round once per tile.
    const auto expansion_limit = std::max<int64_t>(256, (32LL << 20) / x.size(1) / 256 * 256);
    auto tile = std::min(expansion_limit, block);
#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9
    // Validated on DTK torch 2.9 and torch_mlu 2.12. Keep the FP32
    // accumulator and avoid expanding each BF16 weight tile to FP32.
    // DTK has a high fixed cost for mixed output on narrow matrices.
    const bool wide = x.size(1) >= 4096 && x.size(0) >= 32 && vocab >= 65536;
    const bool mixed = backend() == Device::Type::kNvidia ||
                       backend() == Device::Type::kAscend ||
                       (backend() == Device::Type::kHygon && wide) ||
                       (TORCH_VERSION_MINOR >= 12 && backend() == Device::Type::kCambricon);
    if (mixed) tile = block;
#endif
    at::Tensor dx;
#ifdef INFINIOPS_DIRECT_BF16_GEMM
    // Use the vendor kernel only for regular dense rows. Preserve the
    // strided ATen path for views and irregular small test matrices.
    const bool direct = w.stride(1) == 1 && w.size(1) % 8 == 0 &&
                        w.stride(0) >= w.size(1) && w.stride(0) <= std::numeric_limits<int>::max() &&
                        x.size(0) <= std::numeric_limits<int>::max();
    if (direct) {
      tile = block;
      dx = at::empty(x.sizes(), x.options().dtype(at::kFloat));
    }
#endif
    auto dw = a.dw ? view(*a.dw) : at::Tensor();
    for (int64_t start = 0; start < vocab; start += tile) {
      const auto length = std::min(tile, vocab - start);
      auto rows = w.narrow(0, start, length);
      auto dz = project_grad(x, rows, ids, maximum, inv, dy, start, vocab);
#ifdef INFINIOPS_DIRECT_BF16_GEMM
      if (direct) accumulate_projection(dx, dz, rows, !start);
      else
#endif
#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9
      if (mixed) {
        auto partial = at::mm(dz, rows, at::kFloat);
        if (start) dx.add_(partial);
        else dx = partial;
      }
      else
#endif
      {
        if (start) dx.addmm_(dz.to(at::kFloat), rows.to(at::kFloat));
        else dx = at::mm(dz.to(at::kFloat), rows.to(at::kFloat));
      }
      if (dw.defined()) {
        auto out = dw.narrow(0, start, length);
        at::mm_out(out, dz.t(), x);
      }
    }
    view(a.dx).copy_(dx);
  }
};
} // namespace
} // namespace infini::ops::aten_ops

struct AtenCrossEntropy {
  static void publish(infini::ops::sdk::Registry &r);
};

void AtenCrossEntropy::publish(infini::ops::sdk::Registry &r) {
  using namespace infini::ops::aten_ops;
  bind<VocabCE>(r);
  bind<VocabCEBackward>(r);
  bind<LinearCE>(r);
  bind<LinearCEBackward>(r);
}

INFINIOPS_IMPLEMENTATION(GROUP, AtenCrossEntropy)

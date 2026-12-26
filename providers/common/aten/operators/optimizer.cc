#include "kernel.h"
#ifdef INFINIOPS_ATEN_DTK
#include "dtk/adam.h"
#endif
#ifdef INFINIOPS_ATEN_ASCENDC
#include <torch_npu/csrc/core/npu/NPUStream.h>
extern "C" void launch_npu_adam(void *, unsigned char *, unsigned char *, unsigned char *,
                                unsigned char *, unsigned char *, unsigned char *, unsigned,
                                float, float, float, float, float);
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
#include "gpu/head.h"
#endif
#include <infini/ops/contracts/multi_tensor_adamw_cast.h>
#include <torch/version.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace infini::ops::aten_ops {
namespace {
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
template<class T>
T *output(const Tensor &t) {
  return static_cast<T *>(const_cast<void *>(t.data()));
}
#endif

struct AdamWCast : Kernel<contracts::MultiTensorAdamwCast> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }

  static at::Tensor correction(const at::Tensor &t, double beta) {
    if (beta == 0) return at::ones_like(t);
    return (t * std::log(beta)).expm1_().neg_();
  }

  static void cast(at::TensorList param, at::TensorList master) {
#if __has_include(<ATen/ops/_foreach_copy.h>)
    at::_foreach_copy_(param, master);
#else
    for (std::size_t j = 0; j < master.size(); ++j) param[j].copy_(master[j]);
#endif
  }

  static void update(const Args &a, const Attrs &v, std::size_t begin, std::size_t end) {
    std::vector<at::Tensor> grad, m, second, step, master, param;
    for (auto j = begin; j < end; ++j) {
      grad.push_back(view(a.grad[j]).view({-1}).to(at::kFloat));
      m.push_back(view(a.m[j]).view({-1}));
      second.push_back(view(a.v[j]).view({-1}));
      step.push_back(view(a.step[j]));
      master.push_back(view(a.master[j]).view({-1}));
      param.push_back(view(a.param[j]).view({-1}));
    }

    // Keep independent counters on-device. Never convert them to Scalar or
    // assume all parameters have participated in the same number of steps.
    if (backend() == Device::Type::kAscend) {
      // ACL foreach-add does not support Int64 counters.
      for (auto &s : step) s.add_(1);
    } else {
      at::_foreach_add_(step, 1);
    }
#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 8
    // The CUDA fused expression can change the final BF16 cast by one
    // representable value. Keep the prescribed staged update there.
    const bool fused = TORCH_VERSION_MINOR >= 12 && backend() == Device::Type::kCambricon;
    if (fused && float(v.beta1) < 1 && float(v.beta2) < 1) {
      // torch_mlu 1.33 reads fused optimizer counters as FP32 even when
      // passed an Int64 tensor. Keep Int64 state and convert only the inputs.
      const auto times = at::stack(step).to(at::kFloat).unbind(0);
      at::_fused_adamw_(master, grad, m, second, {}, times, v.lr, v.beta1, v.beta2,
                        v.wd, v.eps, false, false);
      cast(param, master);
      return;
    }
#endif
    at::_foreach_mul_(master, 1.0 - v.lr * v.wd);
    at::_foreach_lerp_(m, grad, 1.0 - v.beta1);
    at::_foreach_mul_(second, v.beta2);
    at::_foreach_addcmul_(second, grad, grad, 1.0 - v.beta2);
    grad.clear();

    const auto t = at::stack(step).to(at::kFloat);
    auto rate = correction(t, v.beta1).reciprocal_().mul_(-v.lr);
    auto variance_scale = correction(t, v.beta2).rsqrt_();
    auto denom = at::_foreach_sqrt(second);
    for (std::size_t j = 0; j < denom.size(); ++j) {
      denom[j].mul_(variance_scale.select(0, j));
    }
    at::_foreach_add_(denom, v.eps);
    for (std::size_t j = 0; j < denom.size(); ++j) {
      denom[j].reciprocal_().mul_(rate.select(0, j));
    }
    at::_foreach_addcmul_(master, m, denom);
    cast(param, master);
  }

  static void run(const Args &a, const Attrs &v) {
#ifdef INFINIOPS_ATEN_ASCENDC
    bool aligned = a.grad.size() <= 8 && float(v.beta1) < 1 && float(v.beta2) < 1;
    for (const auto &g : a.grad) aligned = aligned && g.numel() % 16 == 0 && g.numel() <= 32768;
    if (aligned) {
      auto ptr = [](const Tensor &t) { return static_cast<unsigned char *>(const_cast<void *>(t.data())); };
      auto stream = c10_npu::getCurrentNPUStream().stream();
      for (std::size_t j = 0; j < a.grad.size(); ++j) {
        launch_npu_adam(stream, ptr(a.grad[j]), ptr(a.master[j]), ptr(a.m[j]), ptr(a.v[j]),
                        ptr(a.step[j]), ptr(a.param[j]), a.grad[j].numel(), v.lr, 1. - v.lr * v.wd,
                        1. - v.beta1, 1. - v.beta2, v.eps);
      }
      return;
    }
#endif
#if defined(INFINIOPS_ATEN_GPU_KERNELS) || defined(INFINIOPS_ATEN_BANG)
    if (a.grad.size() <= gpu::AdamBatch::capacity && float(v.beta1) < 1 && float(v.beta2) < 1) {
      gpu::AdamBatch batch{};
      std::size_t i = 0;
      for (; i < a.grad.size() && a.grad[i].numel() <= 32768; ++i)
        batch.shards[i] = {a.grad[i].data(), output<float>(a.master[i]), output<float>(a.m[i]),
                           output<float>(a.v[i]), output<int64_t>(a.step[i]), output<void>(a.param[i]),
                           int(a.grad[i].numel())};
      if (i == a.grad.size()) {
        gpu::adam(batch, i, v.lr, v.wd, v.beta1, v.beta2, v.eps);
        return;
      }
    }
#endif
#ifdef INFINIOPS_ATEN_DTK
    // The single-CTA path above owns small lists. Check the whole remainder
    // before advancing any counter so a fallback cannot repeat an update.
    if (float(v.beta1) < 1 && float(v.beta2) < 1 &&
        std::all_of(a.grad.begin(), a.grad.end(), [](const Tensor &g) {
          return g.numel() <= std::numeric_limits<int>::max();
        })) {
      for (std::size_t j = 0; j < a.grad.size();) {
        dtk::AdamTiles batch{};
        int count = 0;
        for (; j < a.grad.size() && count < batch.capacity; ++count, ++j)
          batch.shards[count] = {a.grad[j].data(), output<float>(a.master[j]), output<float>(a.m[j]),
                                 output<float>(a.v[j]), output<int64_t>(a.step[j]), output<void>(a.param[j]),
                                 int(a.grad[j].numel())};
        dtk::adam(batch, count, v.lr, v.wd, v.beta1, v.beta2, v.eps);
      }
      return;
    }
#endif
    // Avoid retaining all converted gradients at once. A single
    // large shard may exceed the target size and forms a group on its own.
    for (std::size_t begin = 0; begin < a.grad.size();) {
      std::size_t end = begin, elements = 0;
      do {
        elements += a.grad[end++].numel();
      } while (end < a.grad.size() && end - begin < 128 &&
               elements + a.grad[end].numel() <= (8U << 20));
      update(a, v, begin, end);
      begin = end;
    }
  }
};
} // namespace
} // namespace infini::ops::aten_ops

struct AtenOptimizerGroup {
  static void publish(infini::ops::sdk::Registry &r);
};

void AtenOptimizerGroup::publish(infini::ops::sdk::Registry &r) {
  using namespace infini::ops::aten_ops;
  bind<AdamWCast>(r);
}

INFINIOPS_IMPLEMENTATION(GROUP, AtenOptimizerGroup)

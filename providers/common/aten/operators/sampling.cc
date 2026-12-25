#include "kernel.h"
#include <infini/ops/contracts/categorical_sample.h>
#include <infini/ops/contracts/indexed_log_softmax_backward.h>
#include <limits>

namespace infini::ops::aten_ops {
namespace {
struct Sample : Kernel<contracts::CategoricalSample> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
    auto logp = view(a.logp);
    logp.copy_(at::log_softmax(view(a.logits) / v.temperature, 0));
    auto noise = view(a.uniforms).clamp_min(std::numeric_limits<float>::min());
    noise.log_().neg_().log_().neg_().add_(logp);
    view(a.indices).copy_(noise.argmax(1));
  }
};

struct IndexedLogSoftmaxGrad : Kernel<contracts::IndexedLogSoftmaxBackward> {
  static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }
  static void run(const Args &a, const Attrs &v) {
    auto dy = view(a.dy), dx = view(a.dlogits);
    dx.copy_(view(a.logp).exp().mul_(dy.sum()).neg_());
    dx.index_add_(0, view(a.indices).to(at::kLong), dy);
    dx.div_(v.temperature);
  }
};
} // namespace
} // namespace infini::ops::aten_ops

struct AtenSampling {
  static void publish(infini::ops::sdk::Registry &r);
};

void AtenSampling::publish(infini::ops::sdk::Registry &r) {
  using namespace infini::ops::aten_ops;
  bind<Sample>(r);
  bind<IndexedLogSoftmaxGrad>(r);
}

INFINIOPS_IMPLEMENTATION(GROUP, AtenSampling)

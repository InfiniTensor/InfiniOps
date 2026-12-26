#include "kernel.h"
#include <infini/ops/contracts/gelu_backward.h>
#include <infini/ops/contracts/layer_norm_backward.h>
#include <infini/ops/contracts/layer_norm_training.h>
#include <infini/ops/contracts/safe_softmax.h>
#include <infini/ops/contracts/softmax_backward.h>

#if __has_include(<ATen/ops/_safe_softmax.h>)
#include <ATen/ops/_safe_softmax.h>
#endif

namespace infini::ops::aten_ops {
namespace {
Support dense(const Tensor &t) {
  if (t.dtype() != DataType::kFloat32 || !t.IsContiguous())
    return Support::No("ATen training requires contiguous FP32 tensors");
  return Support::Yes();
}

#if __has_include(<ATen/ops/_safe_softmax.h>)
struct Safe : Kernel<contracts::SafeSoftmax> {
  static Support accepts(const Args &a, const Attrs &) {
    if (auto ok = dense(a.input); !ok) return ok;
    return dense(a.out);
  }
  static void run(const Args &a, const Attrs &v) {
    if (!a.input.numel()) return;
    // ATen has no out overload. Preserve all-masked rows without a host read.
    view(a.out).copy_(at::_safe_softmax(view(a.input), v.dim));
  }
};
#endif

struct SoftmaxGrad : Kernel<contracts::SoftmaxBackward> {
  static Support accepts(const Args &a, const Attrs &) {
    if (auto ok = dense(a.grad_output); !ok) return ok;
    if (auto ok = dense(a.output); !ok) return ok;
    return dense(a.grad_input);
  }
  static void run(const Args &a, const Attrs &v) {
    if (!a.output.numel()) return;
    auto dx = view(a.grad_input);
    at::_softmax_backward_data_out(dx, view(a.grad_output), view(a.output), v.dim, at::kFloat);
  }
};

struct GeluGrad : Kernel<contracts::GeluBackward> {
  static Support accepts(const Args &a, const Attrs &) {
    if (auto ok = dense(a.grad_output); !ok) return ok;
    if (auto ok = dense(a.input); !ok) return ok;
    return dense(a.grad_input);
  }
  static void run(const Args &a, const Attrs &v) {
    if (!a.input.numel()) return;
    auto dx = view(a.grad_input);
    at::gelu_backward_out(dx, view(a.grad_output), view(a.input), v.tanh_approximation ? "tanh" : "none");
  }
};

struct LayerTraining : Kernel<contracts::LayerNormTraining> {
  static Support accepts(const Args &a, const Attrs &) { return dense(a.input); }
  static void run(const Args &a, const Attrs &v) {
    auto out = view(a.out), mean = view(a.mean), rstd = view(a.rstd);
    auto weight = a.weight ? view(*a.weight) : at::Tensor();
    auto bias = a.bias ? view(*a.bias) : at::Tensor();
    auto x = view(a.input);
    at::native_layer_norm_out(out, mean, rstd, x, {x.size(-1)}, weight, bias, v.eps);
  }
};

struct LayerGrad : Kernel<contracts::LayerNormBackward> {
  static Support accepts(const Args &a, const Attrs &) { return dense(a.input); }
  static void run(const Args &a, const Attrs &v) {
    auto x = view(a.input);
    auto weight = a.weight ? view(*a.weight) : at::Tensor();
    // ATen uses bias as a metadata template for db. The contract does not
    // take the forward bias, and no gradient depends on its value.
    auto bias = a.grad_bias ? at::zeros({x.size(-1)}, x.options()) : at::Tensor();
    if (!weight.defined() && a.grad_weight)
      weight = at::ones({x.size(-1)}, x.options());
    auto grads = at::native_layer_norm_backward(
        view(a.grad_out), x, {x.size(-1)}, view(a.mean), view(a.rstd), weight, bias,
        {v.need_grad_input, v.need_grad_weight, v.need_grad_bias});
    if (a.grad_input) view(*a.grad_input).copy_(std::get<0>(grads));
    if (a.grad_weight) view(*a.grad_weight).copy_(std::get<1>(grads));
    if (a.grad_bias) view(*a.grad_bias).copy_(std::get<2>(grads));
  }
};
} // namespace
} // namespace infini::ops::aten_ops

struct AtenTrainingGroup {
  static void publish(infini::ops::sdk::Registry &r);
};

void AtenTrainingGroup::publish(infini::ops::sdk::Registry &r) {
  using namespace infini::ops::aten_ops;
  // Never send views back through the caller's PrivateUse1 dispatcher.
  using Type = infini::ops::Device::Type;
  if (backend() == Type::kAscend || backend() == Type::kCambricon) return;
#if __has_include(<ATen/ops/_safe_softmax.h>)
  bind<Safe>(r);
#endif
  bind<SoftmaxGrad>(r);
  bind<GeluGrad>(r);
  bind<LayerTraining>(r);
  bind<LayerGrad>(r);
}
INFINIOPS_IMPLEMENTATION(GROUP, AtenTrainingGroup)

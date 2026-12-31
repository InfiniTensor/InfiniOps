#pragma once
#include "boxed.h"
#include <torch/csrc/autograd/autograd.h>
#include <c10/core/InferenceMode.h>

namespace infini::ops::aten_ops::boxed {
// First-order VJP of a functional schema. The grad mode, graph, leaves and
// cotangents are local to this invocation. No caller .grad is populated.
class Tape {
  c10::InferenceMode inference_{false};
  at::AutoGradMode grad_{true};
  std::vector<at::Tensor> inputs_, outputs_;
  at::Tensor leaf(const Tensor &t) {
    auto x = view(t);
    if (x.is_floating_point()) {
      x.set_requires_grad(true);
      inputs_.push_back(x);
    }
    return x;
  }
  void collect(const at::Tensor &x) {
    if (x.is_floating_point()) outputs_.push_back(x);
  }
public:
  // Use one zero per metadata-only primal. A zero-stride expansion avoids a
  // second full-size allocation and never reads caller-owned gradient storage.
  void metadata(Stack &s, const Tensor &dst) {
    auto out = view(dst);
    TORCH_CHECK(out.is_floating_point(), "expected a floating gradient destination");
    auto x = out.new_zeros({}).expand(out.sizes());
    x.set_requires_grad(true);
    inputs_.push_back(x);
    s.emplace_back(std::move(x));
  }
  void input(Stack &s, const Tensor &t) { s.emplace_back(leaf(t)); }
  void input(Stack &s, const std::optional<Tensor> &t) {
    if (t) input(s, *t);
    else s.emplace_back();
  }
  void input(Stack &s, const std::vector<Tensor> &ts) {
    c10::List<at::Tensor> list;
    for (auto &t : ts) list.push_back(leaf(t));
    s.emplace_back(std::move(list));
  }
  void backward(Stack &s, const std::vector<Tensor> &grad) {
    for (auto &value : s) {
      if (value.isTensorList()) {
        for (auto &t : value.toTensorVector()) collect(t);
      } else collect(value.toTensor());
    }
    TORCH_CHECK(!inputs_.empty() && !outputs_.empty() && outputs_.size() == grad.size(),
                "invalid differentiable argument list");
    std::vector<at::Tensor> cotangents;
    for (size_t i = 0; i < grad.size(); ++i) {
      auto g = view(grad[i]);
      TORCH_CHECK(g.sizes() == outputs_[i].sizes() && g.scalar_type() == outputs_[i].scalar_type(),
                  "cotangent metadata mismatch");
      cotangents.push_back(g);
    }
    auto values = torch::autograd::grad(outputs_, inputs_, cotangents, false, false, false);
    s.clear();
    s.emplace_back(std::move(values));
  }
};
} // namespace infini::ops::aten_ops::boxed

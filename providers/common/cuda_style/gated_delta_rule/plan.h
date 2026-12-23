#pragma once
#include "geometry.h"
#include <infini/ops/contracts/gated_delta_rule.h>
#include <infini/ops/contracts/gated_delta_rule_backward.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace infini::ops::cuda_style::gated_delta {
using Forward = contracts::GatedDeltaRule;
using Backward = contracts::GatedDeltaRuleBackward;

template<class Contract, class Backend>
Support supports(const Context &ctx, const typename Contract::Args &a,
                 const typename Contract::Attrs &) {
  if (const auto ok = Backend::supports_device(ctx); !ok) return ok;
  if (a.q.dtype()!=DataType::kBFloat16 ||
      (a.q.size(3)!=64 && a.q.size(3)!=128) || a.v.size(3)%tile)
    return Support::No("gated delta requires BF16 Dk=64 or 128 and Dv divisible by 4");
  if (a.q.size(0)>65535 || a.q.size(2)>65535 ||
      a.q.numel()>INT_MAX || a.v.numel()>INT_MAX)
    return Support::No("gated delta exceeds launch or index bounds");
  if (!a.q.IsContiguous() || !a.k.IsContiguous() || !a.v.IsContiguous() ||
      !a.g.IsContiguous() || !a.beta.IsContiguous())
    return Support::No("gated delta expects contiguous data and gates");
  if constexpr (std::is_same_v<Contract, Forward>) {
    if (!a.out.IsContiguous()) return Support::No("expected a contiguous output");
  } else {
    if (!a.grad_out.IsContiguous() || !a.dq.IsContiguous() || !a.dk.IsContiguous() ||
        !a.dv.IsContiguous() || !a.dg.IsContiguous() || !a.dbeta.IsContiguous())
      return Support::No("expected contiguous gradients");
  }
  return Support::Yes();
}

inline void *writable(const Tensor &t) { return const_cast<void *>(t.data()); }

template<class Contract, class Backend>
class Plan final : public sdk::Implementation<Contract> {
  Shape shape_;
  std::size_t scratch_ = 0;
public:
  explicit Plan(const typename Contract::Args &a)
    : shape_{int(a.q.size(0)),int(a.q.size(1)),int(a.q.size(2)),int(a.q.size(3)),int(a.v.size(3)),
             int(std::ceil(std::sqrt(double(a.q.size(1)))))} {
    if constexpr (std::is_same_v<Contract, Backward>) {
      scratch_ = Workspace(shape_).bytes();
    }
  }
  bool capture_safe() const override { return false; }
  std::size_t workspace_size_in_bytes() const override { return scratch_; }
  void execute(const Context &ctx, const typename Contract::Args &a,
               const typename Contract::Attrs &) override {
    if (!Backend::current(ctx)) throw std::invalid_argument("gated delta device changed");
    const Inputs x{a.q.data(),a.k.data(),a.v.data(),static_cast<const float *>(a.g.data()),
                       static_cast<const float *>(a.beta.data())};
    if constexpr (std::is_same_v<Contract, Forward>) {
      Backend::launch(shape_,x,writable(a.out),nullptr,{},nullptr,ctx.stream);
    } else {
      if (!ctx.workspace || ctx.workspace_size_in_bytes < scratch_ ||
          reinterpret_cast<std::uintptr_t>(ctx.workspace)%alignof(float))
        throw std::invalid_argument("gated delta needs aligned FP32 workspace");
      Gradients grad{writable(a.dq),writable(a.dk),writable(a.dv),
                         static_cast<float *>(writable(a.dg)),static_cast<float *>(writable(a.dbeta))};
      Backend::launch(shape_,x,nullptr,a.grad_out.data(),grad,ctx.workspace,ctx.stream);
    }
  }
};

template<class Contract, class Backend>
void add(sdk::Registry &r, const char *id) {
  r.add<Contract>({id,Contract::hash,supports<Contract, Backend>,
      [](const Context &,const typename Contract::Args &a,const typename Contract::Attrs &) {
        return std::make_unique<Plan<Contract, Backend>>(a);
      },Backend::device});
}
} // namespace infini::ops::cuda_style::gated_delta

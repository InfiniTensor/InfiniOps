#pragma once

#include "tensor_view.h"
#include <infini/ops/provider_sdk.h>

namespace infini::ops::hygon::linked_torch {

inline Support qualify_floating(DataType type) {
  switch (type) {
  case DataType::kFloat16:
  case DataType::kBFloat16:
  case DataType::kFloat32:
  case DataType::kFloat64:
    return Support::Yes();
  default:
    return Support::No("Hygon ATen operator requires a floating input");
  }
}

template <class Contract, class Submit>
class UnaryPlan final : public sdk::Implementation<Contract> {
public:
  explicit UnaryPlan(Submit submit) : submit_(std::move(submit)) {}

  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    if (!args.out.numel())
      return;
    const c10::hip::HIPStreamGuard guard(stream(context));
    auto out = view(args.out);
    const bool same_view = args.input.data() == args.out.data() &&
                           args.input.dtype() == args.out.dtype() &&
                           args.input.shape() == args.out.shape() &&
                           args.input.strides() == args.out.strides();
    const auto input = same_view ? out : view(args.input);
    submit_(out, input, attrs);
  }

private:
  Submit submit_;
};

template <class Contract, class Supports, class Submit>
void add_unary(sdk::Registry &registry, const char *id, Supports supports,
               Submit submit) {
  registry.add<Contract>({
      std::string(id) + ':' + Contract::hash, Contract::hash, std::move(supports),
      [submit = std::move(submit)](const Context &, const typename Contract::Args &,
                                   const typename Contract::Attrs &) {
        return std::make_unique<UnaryPlan<Contract, Submit>>(submit);
      },
      Device::Type::kHygon});
}
} // namespace infini::ops::hygon::linked_torch

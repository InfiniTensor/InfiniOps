#include <infini/ops/contracts/fill.h>
#include <infini/ops/contracts/fill_from_tensor.h>

#include "submission.h"

#include <cmath>
#include <optional>
#include <type_traits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCambricon;

template <class Contract> class FillKernel final : public sdk::Implementation<Contract> {
public:
  explicit FillKernel(const Tensor &out)
      : shape_(out.shape()), strides_(out.strides()), fill_(out, shape_, strides_) {}

  std::size_t workspace_size_in_bytes() const override {
    return fill_.workspace_size_in_bytes();
  }

  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    if constexpr (std::is_same_v<Contract, contracts::Fill>)
      fill_.run(context.stream, context.workspace, nullptr, attrs.value, const_cast<void *>(args.out.data()));
    else
      fill_.run(context.stream, context.workspace, args.value.data(), 0.0, const_cast<void *>(args.out.data()));
  }

private:
  Tensor::Shape shape_;
  Tensor::Strides strides_;
  cambricon::fill::Submission<true> fill_;
};

template <class Contract> void register_fill_view(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.fill.0:") + Contract::hash;
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &, const typename Contract::Args &args,
          const typename Contract::Attrs &) {
         if (!cambricon::fill::supports_dtype(args.out.dtype()))
           return Support::No("unsupported Cambricon Fill dtype");
         if (args.out.ndim() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
           return Support::No("Cambricon Fill rank is too large");
         return Support::Yes();
       },
       [](const Context &, const typename Contract::Args &args,
          const typename Contract::Attrs &) {
         return std::make_unique<FillKernel<Contract>>(args.out);
       }, device});
  registry.set_default<Contract>(device, id);
}

struct cambricon_bang_fill final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_fill::publish(sdk::Registry &registry) {
  register_fill_view<contracts::Fill>(registry);
  register_fill_view<contracts::FillFromTensor>(registry);
#ifdef INFINIOPS_CAMBRICON_DENSE_ZERO_AUTO
  // A deployment selector replaces online sampling. Use the same conservative
  // range for each plan lifetime and leave explicit policies untouched.
  using Fill = contracts::Fill;
  registry.install_selector<Fill>(device,
      [](const sdk::Registry &reg, const Context &ctx, const Fill::Args &a,
         const Fill::Attrs &attrs, sdk::Use, std::optional<bool> capture)
          -> std::optional<sdk::Plan<Fill>> {
        if (capture.value_or(false) || a.out.dtype() != DataType::kBFloat16 ||
            a.out.numel() < 131072 || attrs.value != 0. || std::signbit(attrs.value))
          return std::nullopt;
        const Policy policy{"cambricon_bang.cambricon.creation.fill.dense_zero"};
        if (!reg.can_replace<Fill>(ctx, a, attrs, policy)) return std::nullopt;
        return reg.prepare_fixed<Fill>(ctx, a, attrs, policy);
      });
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_fill)

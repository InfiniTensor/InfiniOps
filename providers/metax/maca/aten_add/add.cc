#include <infini/ops/contracts/add.h>

#include "submission.h"
#include "torch/metax/c10.h"
#include "torch/tensor_.h"

#include <ATen/ops/add.h>

#include <cstdint>

namespace infini::ops::metax {

template <Device::Type DeviceType>
void submit_aten_add(int ordinal, const void *input, AddView input_view,
                    const void *other, AddView other_view, double alpha,
                    void *out, AddView out_view) {
  auto a = ToAtenTensor<DeviceType>(const_cast<void *>(input), input_view.shape,
                                   input_view.strides, input_view.dtype, ordinal);
  auto b = ToAtenTensor<DeviceType>(const_cast<void *>(other), other_view.shape,
                                   other_view.strides, other_view.dtype, ordinal);
  auto y = ToAtenTensor<DeviceType>(out, out_view.shape, out_view.strides, out_view.dtype, ordinal);
  const auto scale = a.is_floating_point() ? at::Scalar(alpha) : at::Scalar(static_cast<std::int64_t>(alpha));
  at::add_out(y, a, b, scale);
}

template void submit_aten_add<Device::Type::kCpu>(int, const void *, AddView, const void *,
                                                 AddView, double, void *, AddView);
template void submit_aten_add<Device::Type::kMetax>(int, const void *, AddView, const void *,
                                                   AddView, double, void *, AddView);

namespace {
using Contract = contracts::Add;

Tensor::Strides broadcast_strides(const Tensor &input, const Tensor &out) {
  Tensor::Strides strides(out.ndim(), 0);
  const auto leading = out.ndim() - input.ndim();
  for (Tensor::Size i = 0; i < input.ndim(); ++i)
    strides[leading + i] = input.size(i) == 1 ? 0 : input.stride(i);
  return strides;
}

template <Device::Type DeviceType> class AtenAddPlan final : public sdk::Implementation<Contract> {
public:
  explicit AtenAddPlan(const Contract::Args &args)
      : out_shape_(args.out.shape()), input_strides_(broadcast_strides(args.input, args.out)),
        other_strides_(broadcast_strides(args.other, args.out)), out_strides_(args.out.strides()) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const int ordinal = context.device.index();
    const auto submit = [&] {
      submit_aten_add<DeviceType>(ordinal, args.input.data(), {out_shape_, input_strides_, args.input.dtype()},
          args.other.data(), {out_shape_, other_strides_, args.other.dtype()}, attrs.alpha,
          const_cast<void *>(args.out.data()), {out_shape_, out_strides_, args.out.dtype()});
    };
    if constexpr (DeviceType == Device::Type::kMetax) {
      const typename C10<DeviceType>::StreamGuard guard{
          C10<DeviceType>::GetStreamFromExternal(context.stream, ordinal)};
      submit();
    } else {
      submit();
    }
  }

private:
  const Tensor::Shape out_shape_;
  const Tensor::Strides input_strides_, other_strides_, out_strides_;
};

template <Device::Type DeviceType> void add_route(sdk::Registry &registry, const char *id) {
  registry.add<Contract>({
      std::string(id) + ":" + Contract::hash, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (!rules::scalar_detail::floating_storage(args.out.dtype()))
          return Support::No("ATen Add typed route qualifies floating-point storage");
        if (DeviceType == Device::Type::kCpu && (context.device.index() != 0 || context.stream))
          return Support::No("ATen CPU execution requires device zero and a null stream");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<AtenAddPlan<DeviceType>>(args);
      },
      DeviceType});
}

struct metax_maca_aten_add final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_aten_add::publish(sdk::Registry &registry) {
  add_route<Device::Type::kCpu>(registry, "cpu.aten.add");
  add_route<Device::Type::kMetax>(registry, "metax.aten.add");
}
} // namespace
} // namespace infini::ops::metax

using metax_maca_aten_add = ::infini::ops::metax::metax_maca_aten_add;
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_aten_add)

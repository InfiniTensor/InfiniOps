#include <infini/ops/contracts/argmax.h>

#include "submission.h"
#include "torch/metax/c10.h"
#include "torch/tensor_.h"

#include <ATen/ops/argmax.h>

namespace infini::ops::metax {
namespace {
constexpr auto device = Device::Type::kMetax;
} // namespace

void submit_argmax(void *stream, int ordinal, const void *input, ArgmaxView input_view,
                   void *out, ArgmaxView out_view, std::optional<std::int64_t> dim, bool keepdim) {
  const C10<device>::StreamGuard guard{C10<device>::GetStreamFromExternal(stream, ordinal)};
  auto source = ToAtenTensor<device>(const_cast<void *>(input), input_view.shape,
                                     input_view.strides, input_view.dtype, ordinal);
  auto destination = ToAtenTensor<device>(out, out_view.shape, out_view.strides,
                                          out_view.dtype, ordinal);
  at::argmax_out(destination, source, dim, keepdim);
}

namespace {
using Contract = contracts::Argmax;

class ArgmaxPlan final : public sdk::Implementation<Contract> {
public:
  explicit ArgmaxPlan(const Contract::Args &args)
      : input_shape_(args.input.shape()), out_shape_(args.out.shape()),
        input_strides_(args.input.strides()), out_strides_(args.out.strides()),
        input_type_(args.input.dtype()), out_type_(args.out.dtype()) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submit_argmax(context.stream, context.device.index(),
                  args.input.data(), {input_shape_, input_strides_, input_type_},
                  const_cast<void *>(args.out.data()), {out_shape_, out_strides_, out_type_},
                  attrs.dim, attrs.keepdim);
  }

private:
  const Tensor::Shape input_shape_, out_shape_;
  const Tensor::Strides input_strides_, out_strides_;
  const DataType input_type_, out_type_;
};

struct metax_maca_linked_argmax final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_linked_argmax::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.aten.argmax:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        const auto dtype = args.input.dtype();
        if (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 && dtype != DataType::kFloat32)
          return Support::No("ATen Argmax requires FP16, BF16 or FP32 input");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<ArgmaxPlan>(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace
} // namespace infini::ops::metax

using metax_maca_linked_argmax = ::infini::ops::metax::metax_maca_linked_argmax;
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_linked_argmax)

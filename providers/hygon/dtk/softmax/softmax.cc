#include "kernel.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/softmax/submission.h"
#include "qualification.h"
#include "long_rows.cuh"

#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Softmax;
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;

class LongRowPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    const auto stream = static_cast<Backend::Stream>(context.stream);
    const auto count = static_cast<unsigned>(args.out.numel() / hygon::softmax_rows::width);
    if (args.input.dtype() == DataType::kFloat32)
      hygon::softmax_rows::launch<false, float>(stream, count, args.input.data(), nullptr, args.out.data());
    else
      hygon::softmax_rows::launch<false, __nv_bfloat16>(stream, count, args.input.data(), nullptr, args.out.data());
  }
};

class SoftmaxPlan final : public sdk::Implementation<Contract> {
public:
  SoftmaxPlan(const Contract::Args &args, std::size_t axis)
      : submission_(args.input, axis, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

private:
  cuda_style::SoftmaxSubmission<Backend> submission_;
};

struct hygon_dtk_softmax final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_softmax::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.softmax.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        auto qualified = hygon::qualify_softmax<Backend>(context, args, attrs);
        // The forward provider already accepts the active device's default stream.
        if (!qualified || !args.out.numel() || !context.stream) return qualified;
        if (!hygon::softmax_rows::owns_stream(context.stream, context.device.index()))
          return Support::No("Hygon Softmax requires a stream on the current device");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        std::size_t axis = 0;
        if (!rules::reduction_detail::axis_index(args.input, attrs.dim, axis))
          throw std::invalid_argument("Hygon Softmax axis is out of range");
        return hygon::prepare_softmax(args, axis);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

namespace infini::ops::hygon {
std::unique_ptr<sdk::Kernel<contracts::Softmax>>
prepare_softmax(const contracts::Softmax::Args &args, std::size_t axis) {
  const auto &x = args.input;
  if (axis + 1 == x.ndim() && x.size(axis) == softmax_rows::width && x.numel() &&
      (x.dtype() == DataType::kFloat32 || x.dtype() == DataType::kBFloat16) &&
      x.IsContiguous() && args.out.IsContiguous() &&
      RuntimeUtils<device>::GetOptimalBlockSize() == softmax_rows::threads)
    return std::make_unique<LongRowPlan>();
  return std::make_unique<SoftmaxPlan>(args, axis);
}
} // namespace infini::ops::hygon

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_softmax)

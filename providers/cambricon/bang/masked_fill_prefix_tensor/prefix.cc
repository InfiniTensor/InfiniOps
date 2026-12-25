#include <infini/ops/contracts/masked_fill_prefix_tensor.h>
#include <cnrt.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" void cam_prefix_mask(cnrtQueue_t, const void*, const void*, const void*,
                                void*, int, int, int);

namespace {
using namespace infini::ops;
using Contract = contracts::MaskedFillPrefixTensor;
constexpr auto device = Device::Type::kCambricon;

int element_bytes(DataType dtype) {
  switch (dtype) {
    case DataType::kInt64: return 8;
    case DataType::kFloat32: return 4;
    case DataType::kBFloat16:
    case DataType::kFloat16: return 2;
    default: return 0;
  }
}

class Plan final : public sdk::Implementation<Contract> {
 public:
  void execute(const Context& context, const Contract::Args& args, const Contract::Attrs&) override {
    const auto count = args.out.numel();
    if (!count) return;
    cam_prefix_mask(static_cast<cnrtQueue_t>(context.stream), args.input.data(), args.mask.data(),
                    args.value.data(), const_cast<void*>(args.out.data()), static_cast<int>(count),
                    static_cast<int>(count / args.mask.numel()), element_bytes(args.out.dtype()));
    if (cnrtGetLastError() != cnrtSuccess)
      throw std::runtime_error("Cambricon prefix mask launch failed");
  }
};

struct cambricon_bang_masked_fill_prefix_tensor final {
  static void publish(sdk::Registry& registry);
};

void cambricon_bang_masked_fill_prefix_tensor::publish(sdk::Registry& registry) {
  const auto id = std::string("pilot.cambricon.masked_fill_prefix_tensor.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context& context, const Contract::Args& args, const Contract::Attrs&) {
        if (context.device.type() != device || !context.stream || !element_bytes(args.input.dtype()) ||
            !args.input.IsContiguous() || !args.mask.IsContiguous() ||
            !args.value.IsContiguous() || !args.out.IsContiguous() ||
            args.out.numel() > std::numeric_limits<int>::max() / 2)
          return Support::No("Cambricon prefix mask requires contiguous INT64, FP32, FP16 or BF16 on an explicit stream");
        return Support::Yes();
      },
      [](const Context&, const Contract::Args&, const Contract::Attrs&) {
        return std::make_unique<Plan>();
      }, device});
  registry.set_default<Contract>(device, id);
}
}  // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_masked_fill_prefix_tensor)

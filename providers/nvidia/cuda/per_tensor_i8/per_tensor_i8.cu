#include <infini/ops/contracts/per_tensor_dequant_i8.h>
#include <infini/ops/contracts/per_tensor_quant_i8.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Quant = contracts::PerTensorQuantI8;
using Dequant = contracts::PerTensorDequantI8;
constexpr auto device = Device::Type::kNvidia;

template <class Contract, bool Quantizing>
bool static_scale(const typename Contract::Attrs &attrs) {
  if constexpr (Quantizing)
    return attrs.is_static;
  return true;
}

template <class Contract, bool Quantizing>
class ConversionPlan final : public sdk::Implementation<Contract> {
public:
  ConversionPlan(const typename Contract::Args &args, const typename Contract::Attrs &attrs)
      : submission_(args.x, args.packed, args.scale, Quantizing,
                    static_scale<Contract, Quantizing>(attrs)) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    const auto stream = static_cast<cudaStream_t>(context.stream);
    if constexpr (Quantizing)
      submission_.quantize(stream, args.x, args.packed, args.scale, attrs.is_static);
    else
      submission_.dequantize(stream, args.x, args.packed, args.scale);
  }

private:
  nvidia_per_tensor_i8_detail::Submission submission_;
};

template <class Contract, bool Quantizing>
void register_conversion(sdk::Registry &registry, const char *name) {
#ifdef INFINIOPS_NVIDIA_PER_TENSOR_I8_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.") + name + ".0:" + Contract::hash;
#else
  const auto id = std::string("nvidia.cuda.") + name;
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const typename Contract::Args &args, const typename Contract::Attrs &attrs) {
        return nvidia_per_tensor_i8_detail::supports(args.x, args.packed, args.scale,
                   Quantizing, static_scale<Contract, Quantizing>(attrs))
                   ? Support::Yes() : Support::No("unsupported per-tensor INT8 operands");
      },
      [](const Context &, const typename Contract::Args &args, const typename Contract::Attrs &attrs) {
        return std::make_unique<ConversionPlan<Contract, Quantizing>>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_PER_TENSOR_I8_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}

struct nvidia_cuda_per_tensor_i8 final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_per_tensor_i8::publish(sdk::Registry &registry) {
  register_conversion<Quant, true>(registry, "per_tensor_quant_i8");
  register_conversion<Dequant, false>(registry, "per_tensor_dequant_i8");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_per_tensor_i8)

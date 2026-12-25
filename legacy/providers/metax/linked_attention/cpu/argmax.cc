#include <infini/ops/compat/generated.h>

#include "torch/tensor_.h"
#include "../../../../../providers/common/aten/reduction_execution.h"
#include <ATen/ops/argmax.h>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCpu;
constexpr std::size_t slot = 8;
constexpr char provider_id[] = "cpu.aten.argmax";

class CpuArgmax final : public Argmax {
public:
  using Argmax::Argmax;

  void operator()(Tensor input, std::optional<int64_t> dim,
                  bool keepdim, Tensor out) const override {
    auto input_view = ToAtenTensor<device>(
        const_cast<void *>(input.data()), input_shape_, input_strides_, input_type_);
    auto output_view = ToAtenTensor<device>(
        out.data(), out_shape_, out_strides_, out_type_);
    aten::argmax_out(output_view, input_view, dim, keepdim);
  }
};

void register_argmax(sdk::Registry &registry) {
  compat::add_overload<Argmax, CpuArgmax, compat::ArgmaxOverload0>(
      registry, "Argmax", provider_id, device, slot, compat::legacy_interface_only);
}
} // namespace

struct metax_linked_cpu_aten_argmax final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_argmax(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_linked_cpu_aten_argmax)

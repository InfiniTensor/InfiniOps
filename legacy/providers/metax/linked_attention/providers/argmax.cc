#include <infini/ops/compat/generated.h>

#include "../../../../../providers/metax/maca/linked_argmax/submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr std::size_t slot = 8;
constexpr char provider_id[] = "metax.aten.argmax";

// Same ATen call and stream guard as the fixed SDK's generated slot 8.
class MetaXArgmax final : public Argmax {
public:
  using Argmax::Argmax;

  void operator()(const Tensor input, const std::optional<int64_t> dim,
                  const bool keepdim, Tensor out) const override {
    metax::submit_argmax(stream_, out.device().index(),
                        input.data(), {input_shape_, input_strides_, input_type_},
                        out.data(), {out_shape_, out_strides_, out_type_}, dim, keepdim);
  }
};

void register_argmax(sdk::Registry &registry) {
  compat::add_overload<Argmax, MetaXArgmax, compat::ArgmaxOverload0>(
      registry, "Argmax", provider_id, device, slot, compat::legacy_interface_only);
}
} // namespace

struct metax_linked_aten_argmax final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_argmax(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_linked_aten_argmax)

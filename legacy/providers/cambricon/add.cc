#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/bang/add/submission.h"
#include "../../../providers/cambricon/bang/common/binary_geometry.h"

namespace infini::ops {

template <>
class Operator<Add, Device::Type::kCambricon> : public Add {
public:
  Operator(const Tensor input, const Tensor other, double alpha, Tensor out)
      : Add(input, other, alpha, out), submission_(input.device()) {
    (void)cnrtMalloc(&default_workspace_, workspace_size_in_bytes());
  }

  Operator(const Tensor input, const Tensor other, Tensor out)
      : Operator(input, other, 1.0, out) {}

  ~Operator() { (void)cnrtFree(default_workspace_); }

  void operator()(const Tensor input, const Tensor other, double alpha, Tensor out) const override {
    const bool fast = cambricon::BinaryGeometry::linear(input_shape_, other_shape_, out_shape_,
        is_input_contiguous_, is_other_contiguous_, is_out_contiguous_);
    submission_.run(stream_, workspace_ ? workspace_ : default_workspace_,
                    {out_shape_, input_shape_, other_shape_, out_strides_, input_strides_,
                     other_strides_, output_size_, fast, is_out_contiguous_},
                    out_type_, input.data(), other.data(), out.data(), alpha);
  }

  std::size_t workspace_size_in_bytes() const override {
    return cambricon::AddSubmission::workspace_size_in_bytes(ndim_);
  }

private:
  void *default_workspace_ = nullptr;
  cambricon::AddSubmission submission_;
};
} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCambricon;
constexpr char provider_id[] = "pilot.cambricon.add.0";
using Native = Operator<Add, device>;

void register_add(sdk::Registry &registry) {
  compat::add_overload<Add, Native, compat::AddOverload0>(
      registry, "Add", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Add, Native, compat::AddOverload1>(
      registry, "Add", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_cambricon_add final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_add(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_add)

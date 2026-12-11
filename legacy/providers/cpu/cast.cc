#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/cpu/native/cast/submission.h"

namespace infini::ops {
namespace {
class CpuCast final : public Cast {
 public:
  using Cast::Cast;
  void operator()(Tensor input, Tensor out) const override {
    cpu::submit_cast(input.data(), out.data(), input_dtype_, out_dtype_,
                     output_size_, ndim_,
                     {input_shape_.data(), input_strides_.data(), is_input_contiguous_},
                     {out_shape_.data(), out_strides_.data(), is_out_contiguous_});
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_cpu_cast_0(Registry &registry) {
  compat::add_overload<Cast, CpuCast, compat::CastOverload0>(
      registry, "Cast", "lm.native.cpu.cast.0", Device::Type::kCpu, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops

#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "dispatcher.h"
#include "../../../providers/cpu/native/silu/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kCpu;

class CpuSilu final : public Silu {
 public:
  using Silu::Silu;

  void operator()(Tensor input, Tensor out) const override {
    if (!detail::ListContains(out_type_, AllFloatTypes{})) {
      DispatchFunc<AllFloatTypes>(out_type_, [](auto) {},
          "Operator<Silu, Device::Type::kCpu>::operator()");
    }
    cpu::submit_silu(input.data(), out.data(), out_type_,
                     {input_shape_.data(), out_shape_.data(), input_strides_.data(), out_strides_.data(),
                      output_size_, ndim_, is_input_contiguous_, is_out_contiguous_});
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_cpu_silu_0(Registry &registry) {
  static constexpr char id[] = "lm.native.cpu.silu.0";
  using Routes = compat::fixed_import::PinnedOverloads<
      id, Silu, CpuSilu, device, 0, compat::SiluOverload0>;
#ifdef INFINIOPS_FIXED_CPU_NATIVE_ROUTES
  compat::fixed_import::Assembly<Routes>::attach(registry);
#else
  Routes::add(registry);
#endif
}
} // namespace sdk
} // namespace infini::ops

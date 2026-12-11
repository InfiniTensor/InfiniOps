#include <infini/ops/compat/generated.h>

#include "../../../providers/cpu/native/mul/submission.h"

namespace infini::ops {
namespace {
class CpuNativeMul final : public Mul {
public:
  using Mul::Mul;

  void operator()(Tensor input, Tensor other, Tensor out) const override {
    if (!detail::ListContains(out_type_, AllTypes{})) {
      DispatchFunc<AllTypes>(out_type_, [](auto) {},
          "`Operator<Mul, Device::Type::kCpu>::operator()`");
    }
    cpu::submit_mul(input.data(), other.data(), out.data(), out_type_,
                    output_size_, ndim_,
                    {out_shape_.data(), input_strides_.data(), other_strides_.data(),
                     out_strides_.data(), is_input_contiguous_, is_other_contiguous_,
                     is_out_contiguous_});
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_infinitensor_cpu_native_mul(Registry &registry) {
  static constexpr char id[] = "cpu.native.mul";
  using Routes = compat::fixed_import::PinnedOperator<
      id, Mul, CpuNativeMul, Device::Type::kCpu, 0>;
#ifdef INFINIOPS_FIXED_CPU_NATIVE_ROUTES
  compat::fixed_import::Assembly<Routes>::attach(registry);
#else
  Routes::add(registry);
#endif
}
} // namespace sdk
} // namespace infini::ops

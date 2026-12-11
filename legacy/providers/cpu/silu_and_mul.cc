#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "dispatcher.h"
#include "../../../providers/cpu/native/silu_and_mul/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kCpu;

class CpuSiluAndMul final : public SiluAndMul {
public:
  using SiluAndMul::SiluAndMul;

  void operator()(const Tensor input, Tensor out) const override {
    const cpu::SiluAndMulLayout layout{
        output_size_, hidden_size_, ndim_, is_input_contiguous_, is_out_contiguous_};
    DispatchFunc<device, AllFloatTypes>(
        out_type_,
        [&](auto tag) {
          using T = typename decltype(tag)::type;
          cpu::submit_silu_and_mul<T>(input.data(), out.data(), layout,
                                      input_shape_.data(), input_strides_.data(),
                                      out_shape_.data(), out_strides_.data());
        },
        "Operator<SiluAndMul, Device::Type::kCpu>::operator()");
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_cpu_silu_and_mul_0(Registry &registry) {
  compat::add_overload<SiluAndMul, CpuSiluAndMul, compat::SiluAndMulOverload0>(
      registry, "SiluAndMul", "lm.native.cpu.silu_and_mul.0", device, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops

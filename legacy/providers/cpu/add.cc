#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "dispatcher.h"
#include "../../../providers/cpu/native/add_v2/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kCpu;

class CpuAdd final : public Add {
 public:
  using Add::Add;

  void operator()(Tensor input, Tensor other, double alpha, Tensor out) const override {
    run(input, other, alpha, out);
  }

  void run(const Tensor &input, const Tensor &other, double alpha, const Tensor &out) const {
    if (!detail::ListContains(out_type_, AllTypes{})) {
      DispatchFunc<AllTypes>(out_type_, [](auto) {},
          "`Operator<Add, Device::Type::kCpu>::operator()`");
    }
    cpu::submit_add(input.data(), other.data(), const_cast<void *>(out.data()), out_type_, alpha,
                    output_size_, ndim_,
                    {out_shape_.data(), input_strides_.data(), other_strides_.data(), out_strides_.data(),
                     is_input_contiguous_, is_other_contiguous_, is_out_contiguous_});
  }
};
} // namespace

namespace compat {
template <>
INFINIOPS_INTERNAL void execute_native<Add, CpuAdd, AddOverload0, true>(
    const CpuAdd &kernel, const AddOverload0::Args &args) {
  kernel.run(std::get<0>(args), std::get<1>(args), std::get<2>(args), std::get<3>(args));
}
} // namespace compat

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_cpu_add_0(Registry &registry) {
  static constexpr char id[] = "lm.native.cpu.add.0";
  using Routes = compat::fixed_import::PinnedOverloads<
      id, Add, CpuAdd, device, 0, compat::AddOverload0, compat::AddOverload1>;
#ifdef INFINIOPS_FIXED_CPU_NATIVE_ROUTES
  compat::fixed_import::Assembly<Routes>::attach(registry);
#else
  Routes::add(registry);
#endif
}
} // namespace sdk
} // namespace infini::ops

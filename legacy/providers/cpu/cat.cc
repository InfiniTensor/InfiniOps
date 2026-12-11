#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/cpu/native/cat/submission.h"

namespace infini::ops {
namespace {
class CpuCat final : public Cat {
 public:
  using Cat::Cat;

  void operator()(std::vector<Tensor> inputs, std::int64_t, Tensor out) const override {
    cpu::submit_cat(inputs, dim_, out);
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_cpu_cat_0(Registry &registry) {
  static constexpr char id[] = "lm.native.cpu.cat.0";
  using Routes = compat::fixed_import::PinnedOverloads<
      id, Cat, CpuCat, Device::Type::kCpu, 0, compat::CatOverload0>;
#ifdef INFINIOPS_FIXED_CPU_NATIVE_ROUTES
  compat::fixed_import::Assembly<Routes>::attach(registry);
#else
  Routes::add(registry);
#endif
}
} // namespace sdk
} // namespace infini::ops

#include <infini/ops/compat/generated.h>

#include "stream.h"
#include "torch/ops/gemm/gemm.cc"

#include <cmath>

namespace {
using namespace infini::ops;
constexpr std::size_t slot = 2;

template <Device::Type DeviceType>
using FrozenGemm = Operator<Gemm, DeviceType, slot>;

template <Device::Type DeviceType>
class TypedGemm final : public FrozenGemm<DeviceType> {
public:
  using FrozenGemm<DeviceType>::FrozenGemm;

  void operator()(Tensor a, Tensor b, std::optional<Tensor> c, std::optional<float> alpha,
                  std::optional<float> beta, std::optional<int> trans_a,
                  std::optional<int> trans_b, Tensor y) const override {
    compat::run_aten_alternate_on_stream<DeviceType>(this->stream_, y.device().index(),
        [&] { FrozenGemm<DeviceType>::operator()(a, b, c, alpha, beta, trans_a, trans_b, y); });
  }
};

struct Mapping : compat::GemmCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args,
                          const Contract::Attrs &attrs) {
    const auto alpha = attrs.alpha.value_or(1.0f);
    if (attrs.allow_reduced_precision_reduction || !attrs.allow_split_k)
      return Support::No("legacy GEMM requires the default reduction policy");
    if (attrs.full_fp32 || alpha == 0 || !std::isfinite(alpha))
      return Support::No("ATen GEMM requires default precision and finite nonzero alpha");
    if (args.a.dtype() != args.y.dtype() || args.b.dtype() != args.y.dtype() ||
        args.a.ndim() != args.y.ndim() || args.b.ndim() != args.y.ndim() ||
        (args.y.ndim() == 3 && (args.a.size(0) != args.y.size(0) ||
                               args.b.size(0) != args.y.size(0))))
      return Support::No("ATen GEMM requires matching dtypes and equal batch extents");
    return compat::alternate_aten_context(context);
  }
};

template <Device::Type DeviceType>
void add_route(sdk::Registry &registry, const char *id) {
  using Native = FrozenGemm<DeviceType>;
  compat::add_overload<Gemm, Native, compat::GemmOverload0>(
      registry, "Gemm", id, DeviceType, slot, compat::legacy_interface_only);
  compat::add_overload<Gemm, Native, compat::GemmOverload1>(
      registry, "Gemm", id, DeviceType, slot, compat::legacy_interface_only);
  compat::add_canonical_native_view<Gemm, TypedGemm<DeviceType>, Mapping>(
      registry, id, DeviceType, slot, compat::legacy_interface_only);
}

void register_gemm(sdk::Registry &registry) {
  add_route<Device::Type::kCpu>(registry, "cpu.aten.gemm");
  add_route<Device::Type::kMetax>(registry, "metax.aten.gemm");
}
} // namespace

struct metax_linked_aten_alternate_gemm final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_gemm(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_linked_aten_alternate_gemm)

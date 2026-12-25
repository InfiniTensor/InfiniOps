#include "native/cuda/hygon/runtime_.h"
#include <infini/ops/compat/generated.h>
#include "native/cuda/ops/triangular/kernel.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;

template <class Operation, bool Upper>
using TriangularBase = triangular_detail::CudaTriangular<Runtime<device>, Operation, Upper>;

template <class Operation, bool Upper>
class NativeTriangular : public TriangularBase<Operation, Upper> {
  using Base = TriangularBase<Operation, Upper>;

public:
  using Base::Base;

  static bool supports(const Tensor &input, std::int64_t diagonal, const Tensor &out) {
    try {
      triangular_detail::Validate<Operation, Upper>(input, diagonal, out);
    } catch (const std::invalid_argument &) {
      return false;
    }
    return true;
  }

  bool capture_safe() const override { return false; }
};

template <class Operation, class Invocation, bool Upper>
void add_triangle(sdk::Registry &registry, const char *name, const char *provider_id) {
  using Native = NativeTriangular<Operation, Upper>;
  compat::add_overload<Operation, Native, Invocation>(
      registry, name, provider_id, device, 0);
}

void register_triangular(sdk::Registry &registry) {
  add_triangle<Triu, compat::TriuOverload0, true>(registry, "Triu", "pilot.hygon.triu.0");
  add_triangle<Tril, compat::TrilOverload0, false>(registry, "Tril", "pilot.hygon.tril.0");
}
} // namespace

struct hygon_pilot_triangular final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_triangular(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_pilot_triangular)

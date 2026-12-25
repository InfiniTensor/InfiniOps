#include <infini/ops/contracts/tril.h>
#include <infini/ops/contracts/triu.h>

#include "execution.h"
#include "../common/view_copy.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;

bool dense_matrix(const Tensor &x, const Tensor &y) {
  return x.ndim() == 2 && x.dtype() == DataType::kFloat32 &&
         x.IsContiguous() && y.IsContiguous();
}

// A triangular mask is a row-wise prefix or suffix. Copy retained spans
// on the device without a floating conversion, preserving NaN payloads and
// signed zero. The packed output is separate even for exact input aliases.
template<bool Upper>
void mask_views(const Context &c, const Tensor &x, const Tensor &y, std::int64_t diagonal) {
  using namespace ascend::aclnn;
  const auto bytes = y.numel() * y.element_size();
  auto scratch = c.acquire_workspace(bytes);
  if (!scratch.data || scratch.size_in_bytes < bytes)
    throw std::runtime_error("Ascend triangular mask requires stream-ordered scratch");
  auto *base = static_cast<char *>(scratch.data.get());
  check(aclrtMemsetAsync(base, bytes, 0, bytes, static_cast<aclrtStream>(c.stream)),
        "zero Ascend triangular scratch");
  const auto rows = x.size(-2), cols = x.size(-1);
  for (std::size_t i = 0; i < x.numel(); i += cols) {
    const auto row = std::int64_t(i / cols % rows);
    // Clamp before adding row or the inclusive lower diagonal. Extreme
    // diagonals, including INT64_MIN and INT64_MAX, must not overflow.
    const std::size_t split = diagonal < -row ? 0 :
        diagonal >= std::int64_t(cols) - row ? cols : std::size_t(diagonal + row + !Upper);
    const auto first = Upper ? split : 0;
    const auto end = Upper ? cols : split;
    for (auto j = first; j < end;) {
      const std::size_t span = x.stride(-1) == 1 ? end - j : 1;
      copy_bytes(c, base + (i + j) * x.element_size(),
                 at_offset(x, view_offset(x, i + j)), span * x.element_size());
      j += span;
    }
  }
  transfer_view(c, y, base, true);
}

template <class Contract, bool Upper>
class TriangularPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    if (!args.out.numel()) return;
    if (!dense_matrix(args.input, args.out))
      return mask_views<Upper>(context, args.input, args.out, attrs.diagonal);
    ascend::aclnn::submit_triangular<Upper>(static_cast<aclrtStream>(context.stream),
                                          args.input, attrs.diagonal, args.out, poisoned_);
  }

private:
  bool poisoned_ = false;
};

template <class Contract, bool Upper>
void register_mask(sdk::Registry &registry, const char *provider_id) {
  const auto id = std::string(provider_id) + ":" + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const typename Contract::Args &args,
         const typename Contract::Attrs &) {
        if (!context.stream) return Support::No("Ascend triangular masking requires an explicit stream");
        if (!args.out.numel() || dense_matrix(args.input, args.out)) return Support::Yes();
        if (!context.acquire_workspace || args.out.numel() > 65536 ||
            args.out.numel() / args.out.size(-1) > 1024 ||
            ((args.input.stride(-1) != 1 || !args.out.IsContiguous()) && args.out.numel() > 1024))
          return Support::No("Ascend triangular views require bounded transfers and stream scratch");
        return Support::Yes();
      },
      [](const Context &, const typename Contract::Args &,
         const typename Contract::Attrs &) {
        return std::make_unique<TriangularPlan<Contract, Upper>>();
      },
      device});
#ifndef INFINIOPS_BUILDING_LIBRARY
  registry.set_default<Contract>(device, id);
#endif
}

struct ascend_aclnn_triangular final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_triangular::publish(sdk::Registry &registry) {
  register_mask<contracts::Tril, false>(registry, "pilot.ascend.tril.0");
  register_mask<contracts::Triu, true>(registry, "pilot.ascend.triu.0");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_triangular)

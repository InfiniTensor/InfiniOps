#include "kernel.h"
#include <infini/ops/contracts/bool_or.h>
#include <infini/ops/contracts/compare_int64_scalar.h>
#include <infini/ops/contracts/sub_int64_scalar.h>
#include <infini/ops/contracts/floor_divide_integer_scalar.h>
#include <infini/ops/contracts/equal_int64_scalar.h>
#include <infini/ops/contracts/bool_row_indices.h>
#include <infini/ops/contracts/sub_integer.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
namespace integer = cambricon::integer;
constexpr auto device = Device::Type::kCambricon;

template <class Contract>
Support supports(const Context &ctx, const typename Contract::Args &a,
                 const typename Contract::Attrs &) {
  if (ctx.device.type() != device || !ctx.stream)
    return Support::No("BANG integer pointwise requires a Cambricon queue");
  const auto dense = [&](const Tensor &t) { return t.device() == ctx.device && t.IsContiguous(); };
  if (!dense(a.input) || !dense(a.out))
    return Support::No("BANG integer pointwise expects contiguous tensors on the active device");
  if constexpr (std::is_same_v<Contract, contracts::BoolOr>) {
    if (!dense(a.other)) return Support::No("BoolOr requires a dense right operand on the same device");
  }
  if constexpr (std::is_same_v<Contract, contracts::SubInteger>) {
    if (!dense(a.other) || a.other.shape() != a.input.shape())
      return Support::No("SubInteger requires matching contiguous inputs");
  }
  if constexpr (std::is_same_v<Contract, contracts::BoolRowIndices>) {
    if (a.input.numel() > integer::mask_limit)
      return Support::No("BANG BoolRowIndices exceeds the on-chip mask capacity");
  }
  int ordinal = -1;
  if (cnrtGetDevice(&ordinal) != cnrtSuccess)
    throw std::runtime_error("BANG integer pointwise failed to query the current device");
  if (ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    return Support::No("BANG integer pointwise requires its owning current device");
  return Support::Yes();
}

template <class Contract> class Plan final : public sdk::Implementation<Contract> {
 public:
  void execute(const Context &ctx, const typename Contract::Args &a,
               const typename Contract::Attrs &attrs) override {
    const auto n = a.input.numel();
    if (!n) return;
    auto *out = const_cast<void *>(a.out.data());
    const auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    if constexpr (std::is_same_v<Contract, contracts::CompareInt64Scalar>)
      integer::compare(a.input.data(), out, n, attrs.threshold, attrs.less_than, queue);
    else if constexpr (std::is_same_v<Contract, contracts::SubInt64Scalar>)
      integer::subtract(a.input.data(), out, n, attrs.value, queue);
    else if constexpr (std::is_same_v<Contract, contracts::SubInteger>)
      integer::difference(a.input.data(), a.other.data(), out, n,
                          a.input.dtype() == DataType::kInt64, queue);
    else if constexpr (std::is_same_v<Contract, contracts::FloorDivideIntegerScalar>)
      integer::floor_divide(a.input.data(), out, n, a.input.dtype() == DataType::kInt64, attrs.divisor, queue);
    else if constexpr (std::is_same_v<Contract, contracts::EqualInt64Scalar>)
      integer::equal(a.input.data(), out, n, attrs.threshold, queue);
    else if constexpr (std::is_same_v<Contract, contracts::BoolRowIndices>)
      integer::row_indices(a.input.data(), out, n, attrs.scatter, queue);
    else
      integer::logical_or(a.input.data(), a.other.data(), out, n, queue);
    if (cnrtGetLastError() != cnrtSuccess)
      throw std::runtime_error("BANG integer pointwise launch failed");
  }
};

template <class Contract> void add(sdk::Registry &registry, const char *name) {
  const auto id = std::string("cambricon.bang.") + name + ":" + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports<Contract>,
      [](const Context &, const typename Contract::Args &, const typename Contract::Attrs &) {
        return std::make_unique<Plan<Contract>>();
      }, device});
  registry.set_default<Contract>(device, id);
}

struct cambricon_bang_integer_pointwise final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_integer_pointwise::publish(sdk::Registry &registry) {
  add<contracts::CompareInt64Scalar>(registry, "compare_int64_scalar");
  add<contracts::SubInt64Scalar>(registry, "sub_int64_scalar");
  add<contracts::SubInteger>(registry, "sub_integer");
  add<contracts::FloorDivideIntegerScalar>(registry, "floor_divide_integer_scalar");
  add<contracts::EqualInt64Scalar>(registry, "equal_int64_scalar");
  add<contracts::BoolRowIndices>(registry, "bool_row_indices");
  add<contracts::BoolOr>(registry, "bool_or");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_integer_pointwise)

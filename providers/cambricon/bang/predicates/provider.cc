#include "kernel.h"
#include <infini/ops/contracts/bool_and.h>
#include <infini/ops/contracts/less_equal_int64.h>
#include <infini/ops/contracts/where_tensor.h>
#include <climits>
#include <memory>
#include <string>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace contracts;
using cambricon::LineLayout;
using cambricon::Predicate;
constexpr auto device = Device::Type::kCambricon;
template <class C> constexpr bool choose = std::is_same_v<C, WhereTensor>;

template <class C> bool layout(const typename C::Args &a, LineLayout &m) {
  // Each tile computes int32 byte offsets. Preserve the two-word bound
  // for wide inputs and leave headroom for the task loop even for bool.
  // Broadcast and strided operand spans are checked independently below.
  const std::size_t max_elements = INT_MAX / (a.input.element_size() > 4 ? 8 : 4);
  if constexpr (std::is_same_v<C, BoolAnd>)
    if (!a.out.numel()) return a.out.ndim() <= LineLayout::max_rank;
  if (a.out.ndim() > LineLayout::max_rank || !a.out.IsContiguous() ||
      a.out.numel() > max_elements || !a.out.numel()) return false;
  if (!a.out.ndim()) {
    if constexpr (!std::is_same_v<C, LessEqualInt64>) return false;
    // The contract requires scalar operands too. Launch the existing
    // one-element row with every operand step left at zero.
    m.rank = m.width = m.rows = m.shape[0] = 1;
    m.bytes = int(a.input.element_size());
    return true;
  }
  m.rank = int(a.out.ndim());
  m.width = int(a.out.size(m.rank-1));
  m.rows = int(a.out.numel()/m.width);
  m.bytes = int(a.input.element_size());
  const Tensor *operands[3] = {&a.input, &a.other, nullptr};
  if constexpr (choose<C>) operands[2] = &a.mask;
  for (int j = 0; j < m.rank; ++j) m.shape[j] = int(a.out.size(j));
  for (int k = 0; k < (choose<C> ? 3 : 2); ++k) {
    const auto &t = *operands[k];
    std::size_t span = 0;
    if (!rules::unary_detail::byte_span(t,span) || span > INT_MAX) return false;
    for (int j = 0; j < m.rank; ++j) m.steps[k][j] = m.shape[j] == 1 ? 0 : int(t.stride(j));
    if (m.steps[k][m.rank-1] > 1) return false;
  }
  return true;
}
template<class C>
Support qualify(const Context &ctx, const typename C::Args &a, const typename C::Attrs &) {
  LineLayout l{};
  if (ctx.device.type() != device || !ctx.stream || !layout<C>(a,l))
    return Support::No("BANG predicates require rank 1-4 or an Int64 scalar comparison, dense or broadcast input lines, contiguous output, int32 spans");
  int active = -1;
  if (cnrtGetDevice(&active) != cnrtSuccess || active < 0 ||
      static_cast<std::size_t>(active) != ctx.device.index())
    return Support::No("BANG predicates require the owning device");
  return Support::Yes();
}
template<class C> class Plan final : public sdk::Implementation<C> {
  LineLayout layout_{};
public:
  explicit Plan(const typename C::Args &a) {
    if (!layout<C>(a,layout_)) throw std::invalid_argument("unsupported BANG predicate layout");
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const typename C::Args &a, const typename C::Attrs &) override {
    if constexpr (std::is_same_v<C, BoolAnd>)
      if (!layout_.rows) return;
    constexpr auto op = choose<C> ? Predicate::Where :
        (std::is_same_v<C,BoolAnd> ? Predicate::LogicalAnd : Predicate::LessEqual);
    const void *mask = nullptr;
    if constexpr (choose<C>) mask = a.mask.data();
    cambricon::predicates(op, a.input.data(), a.other.data(), mask, const_cast<void *>(a.out.data()),
                          layout_, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
template<class C> void add(sdk::Registry &r, const char *name) {
  const auto id = std::string("cambricon.bang.") + name + ":" + C::hash;
  r.add<C>({id, C::hash, qualify<C>,
      [](const Context &, const typename C::Args &a, const typename C::Attrs &) {
        return std::make_unique<Plan<C>>(a);
      }, device});
  r.set_default<C>(device, id);
}
struct cambricon_bang_predicates final {
  static void publish(sdk::Registry &r);
};

void cambricon_bang_predicates::publish(sdk::Registry &r) {
  add<BoolAnd>(r, "bool_and");
  add<LessEqualInt64>(r, "less_equal_int64");
  add<WhereTensor>(r, "where_tensor");
}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_predicates)

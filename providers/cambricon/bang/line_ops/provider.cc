#include "kernel.h"
#include <infini/ops/contracts/flip_axis.h>
#include <infini/ops/contracts/cumsum.h>
#include <infini/ops/contracts/is_nan.h>
#include <infini/ops/contracts/is_inf.h>
#include <infini/ops/contracts/clamp_scalar.h>
#include <climits>
#include <memory>
#include <type_traits>

namespace {
using namespace infini::ops;
using cambricon::Unary;
constexpr auto device = Device::Type::kCambricon;
template<class Op> constexpr bool flip = std::is_same_v<Op, contracts::FlipAxis>;
template<class Op> constexpr bool scan = std::is_same_v<Op, contracts::Cumsum>;
template<class Op>
Support supports(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &v) {
  int active = -1;
  if (ctx.device.type() != device || !ctx.stream || cnrtGetDevice(&active) != cnrtSuccess ||
      active < 0 || static_cast<std::size_t>(active) != ctx.device.index())
    return Support::No("BANG unary requires the owning current device and queue");
  // Scan and flip may move two words per element. The FP32 predicates
  // and clamp access one input word and at most one output word.
  constexpr std::size_t max_elements = INT_MAX / ((scan<Op> || flip<Op>) ? 8 : 4);
  if (!a.input.IsContiguous() || !a.out.IsContiguous() || a.input.numel() > max_elements)
    return Support::No("BANG unary requires contiguous tensors with int32 indexing");
  const auto t = a.input.dtype();
  if constexpr (flip<Op> || scan<Op>) {
    if (static_cast<std::size_t>(v.axis) + 1 != a.input.ndim() ||
        (t != DataType::kFloat32 && t != DataType::kInt32 && t != DataType::kInt64))
      return Support::No("BANG scan/flip requires final axis float32, int32 or int64");
  } else if (t != DataType::kFloat32) return Support::No("BANG classify/clamp requires float32 input");
  return Support::Yes();
}

template<class Op> class Plan final : public sdk::Implementation<Op> {
public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &v) override {
    if (!a.input.numel()) return;
    const int size = static_cast<int>(a.input.numel());
    cambricon::LineParams p{1, size, a.input.dtype() == DataType::kInt64 ? 2 : 1, 0, 0};
    Unary kind;
    if constexpr (flip<Op> || scan<Op>) {
      p.width = static_cast<int>(a.input.size(v.axis));
      p.rows = size / p.width;
      kind = flip<Op> ? Unary::Flip : a.input.dtype() == DataType::kFloat32 ? Unary::ScanFloat : Unary::ScanInt;
    } else if constexpr (std::is_same_v<Op, contracts::ClampScalar>) {
      kind = Unary::Clamp;
      p.lower = static_cast<float>(v.lower);
      p.upper = static_cast<float>(v.upper);
    } else kind = std::is_same_v<Op, contracts::IsInf> ? Unary::IsInf : Unary::IsNan;
    cambricon::line_transform(kind, a.input.data(), const_cast<void *>(a.out.data()), p,
                              static_cast<cnrtQueue_t>(ctx.stream));
  }
};
template<class Op>
void add(sdk::Registry &r, const char *id) {
  r.add<Op>({id, Op::hash, supports<Op>,
      [](const Context &, const typename Op::Args &, const typename Op::Attrs &) {
        return std::make_unique<Plan<Op>>();
      }, device});
  r.set_default<Op>(device,id);
}
struct cambricon_bang_line_ops final {
  static void publish(sdk::Registry &r);
};

void cambricon_bang_line_ops::publish(sdk::Registry &r) {
  add<contracts::FlipAxis>(r,"cambricon.bang.flip_axis");
  add<contracts::Cumsum>(r,"cambricon.bang.cumsum");
  add<contracts::IsNan>(r,"cambricon.bang.is_nan");
  add<contracts::IsInf>(r,"cambricon.bang.is_inf");
  add<contracts::ClampScalar>(r,"cambricon.bang.clamp_scalar");
}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_line_ops)

#include "kernel.h"
#include <infini/ops/contracts/vocab_cross_entropy.h>
#include <infini/ops/contracts/vocab_cross_entropy_backward.h>
#include <climits>
#include <memory>
#include <type_traits>
namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCambricon;
template<class Op> constexpr bool backward = std::is_same_v<Op, contracts::VocabCrossEntropyBackward>;
template<class Op>
Support supports(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) {
  int active = -1;
  if (ctx.device.type() != device || !ctx.stream || cnrtGetDevice(&active) != cnrtSuccess ||
      active < 0 || static_cast<std::size_t>(active) != ctx.device.index())
    return Support::No("BANG VocabCrossEntropy requires the owning device and queue");
  if (a.logits.dtype() != DataType::kFloat32 || a.logits.numel() > INT_MAX/8 ||
      a.logits.size(1) > INT_MAX/8 || !a.logits.IsContiguous() || !a.targets.IsContiguous() ||
      !a.row_max.IsContiguous() || !a.inverse_sum.IsContiguous())
    return Support::No("BANG VocabCrossEntropy requires contiguous FP32 and int32 indexing");
  if constexpr (backward<Op>) {
    if (!a.grad_loss.IsContiguous() || !a.grad_logits.IsContiguous())
      return Support::No("BANG VocabCrossEntropy requires contiguous gradients");
  } else if (!a.loss.IsContiguous())
    return Support::No("BANG VocabCrossEntropy requires contiguous loss");
  return Support::Yes();
}
float *write(const Tensor &v) { return static_cast<float *>(const_cast<void *>(v.data())); }
template<class Op, auto launch> class Plan final : public sdk::Implementation<Op> {
public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) override {
    cambricon::Vocab p{};
    p.rows = static_cast<int>(a.logits.size(0));
    p.width = static_cast<int>(a.logits.size(1));
    p.x = static_cast<const float *>(a.logits.data());
    p.targets = static_cast<const unsigned *>(a.targets.data());
    p.maxima = write(a.row_max);
    p.inverse = write(a.inverse_sum);
    if constexpr (backward<Op>) {
      p.grad = static_cast<const float *>(a.grad_loss.data());
      p.dx = write(a.grad_logits);
    } else p.loss = write(a.loss);
    const auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    launch(p, queue);
  }
};
template<class Op> void add(sdk::Registry &r, const std::string &name) {
  const auto scalar = name + ":" + Op::hash;
  const auto ordered = name + ".ordered:" + Op::hash;
  auto vector_support = [](const Context &ctx, const typename Op::Args &a,
                           const typename Op::Attrs &attrs) {
    auto support = supports<Op>(ctx, a, attrs);
    if (!support) return support;
    unsigned long long queue_id;
    if (cnrtQueueGetId(static_cast<cnrtQueue_t>(ctx.stream), &queue_id) != cnrtSuccess)
      return Support::No("BANG vector vocabulary loss requires a live queue");
    return Support::Yes();
  };
  r.add<Op>({scalar, Op::hash, supports<Op>,
      [](const Context &, const typename Op::Args &, const typename Op::Attrs &) {
        return std::make_unique<Plan<Op, cambricon::vocab>>();
      }, device});
  // The fast exponential and tree reduction remain explicit only.
  r.add<Op>({name + ".vector:" + Op::hash, Op::hash, vector_support,
      [](const Context &, const typename Op::Args &, const typename Op::Attrs &) {
        return std::make_unique<Plan<Op, cambricon::vocab_vector>>();
      }, device});
  r.add<Op>({ordered, Op::hash, vector_support,
      [](const Context &, const typename Op::Args &, const typename Op::Attrs &) {
        return std::make_unique<Plan<Op, cambricon::vocab_ordered>>();
      }, device});
  bool use_ordered = false;
#ifdef INFINIOPS_CAMBRICON_CE_ORDERED_FORWARD
  if constexpr (!backward<Op>) use_ordered = true;
#endif
#ifdef INFINIOPS_CAMBRICON_CE_ORDERED_BACKWARD
  if constexpr (backward<Op>) use_ordered = true;
#endif
  r.set_default<Op>(device, use_ordered ? ordered : scalar);
}
struct cambricon_bang_vocab_cross_entropy final {
  static void publish(sdk::Registry &r);
};

void cambricon_bang_vocab_cross_entropy::publish(sdk::Registry &r) {
  add<contracts::VocabCrossEntropy>(r,"cambricon.bang.vocab_cross_entropy");
  add<contracts::VocabCrossEntropyBackward>(r,"cambricon.bang.vocab_cross_entropy_backward");
}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_vocab_cross_entropy)

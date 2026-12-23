#pragma once

#include "../../../../providers/common/cuda_style/paged_attention/plan.h"

namespace infini::ops::compat {
// The old writer has one concrete, explicitly selectable slot. Keep its
// implementation for equal-width views and select the wider contract once,
// during construction. Never run a second writer after submission.
template<class Original, Device::Type Type>
class PagedWrite final : public OperatorBase {
  using Op = cuda_style::paged::Write;
  static bool options(const Tensor &k, const Tensor &ks, const Tensor &vs, const std::string &mode) {
    return mode == "auto" && k.ndim() == 3 && ks.device() == k.device() &&
           vs.device() == k.device() && ks.dtype() == DataType::kFloat32 &&
           vs.dtype() == DataType::kFloat32 && ks.shape() == vs.shape() &&
           (ks.numel() == 1 || ks.numel() == k.size(1));
  }
public:
  static bool supports(const Tensor &k, const Tensor &v, const Tensor &slots, const Tensor &ks,
                       const Tensor &vs, const std::string &mode, const Tensor &kc, const Tensor &vc) {
    for (const auto *view : {&k, &v, &slots, &kc, &vc, &ks, &vs})
      if (view->ndim() != view->strides().size()) return false;
    if (k.ndim() != 3 || v.ndim() != 3 || k.size(2) == v.size(2))
      return Original::supports(k, v, slots, ks, vs, mode, kc, vc);
    Context ctx(k.device());
    const Op::Args a{k, v, slots, kc, vc};
    return options(k, ks, vs, mode) && Op::validate(ctx, a, {}, false) &&
           cuda_style::paged::supports<Op, Type>(ctx, a, {});
  }
  PagedWrite(const Tensor &k, const Tensor &v, const Tensor &slots, const Tensor &ks,
             const Tensor &vs, const std::string &mode, const Tensor &kc, const Tensor &vc) {
    if (!supports(k, v, slots, ks, vs, mode, kc, vc))
      throw std::invalid_argument("unsupported paged write binding");
    const Op::Args a{k, v, slots, kc, vc};
    metadata_.emplace(Op::metadata(a));
    if (k.size(2) == v.size(2)) {
      original_.emplace(k, v, slots, ks, vs, mode, kc, vc);
    } else {
      plan_.emplace(Context(k.device()), a, Op::Attrs{});
    }
  }
  bool capture_safe() const override {
    return original_ ? original_->capture_safe() : plan_->capture_safe();
  }
  void operator()(Tensor k, Tensor v, Tensor slots, Tensor ks, Tensor vs,
                  std::string mode, Tensor kc, Tensor vc) const {
    const Op::Args a{k, v, slots, kc, vc};
    if (!Op::matches_metadata(a, *metadata_))
      throw std::invalid_argument("cache layout changed after preparation");
    if (original_) {
      if (!supports(k, v, slots, ks, vs, mode, kc, vc) || k.size(2) != v.size(2))
        throw std::invalid_argument("invalid legacy cache rebind");
      original_->set_stream(stream_);
      (*original_)(k, v, slots, ks, vs, mode, kc, vc);
      return;
    }
    auto ctx = execution_context(k.device());
    if (!options(k, ks, vs, mode) ||
        !Op::validate(ctx, a, {}, true))
      throw std::invalid_argument("invalid paged write rebind");
    plan_->execute(ctx, a, {});
  }
private:
  mutable std::optional<Original> original_;
  std::optional<Op::Metadata> metadata_;
  mutable std::optional<cuda_style::paged::Plan<Op, Type>> plan_;
};
} // namespace infini::ops::compat

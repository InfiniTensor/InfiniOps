#pragma once
#include "../../common/lazy_ascendc.h"
#include "../../common/stream_binding.h"
#include "aclrtlaunch_infini_foreach_quotient.h"
#include "foreach_quotient_pin.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <thread>
#include <infini/ops/provider_sdk.h>

namespace infini::ops::ascend::cann91 {
using ForeachLaunch = decltype(&aclrtlaunch_infini_foreach_quotient);

template <class Contract, int inputs, bool fused_product = false>
class ForeachPlan final : public sdk::Implementation<Contract> {
 public:
  static_assert(inputs >= 1 && inputs <= 3);
  static_assert(!fused_product || inputs == 3);
  explicit ForeachPlan(const Context &context)
      : binding_(Binding::require(context)), worker_(std::this_thread::get_id()),
        launch_(ascend::cann91::resolve<ForeachLaunch>("libinfiniops_ascend_foreach_quotient.so",
            INFINIOPS_FOREACH_QUOTIENT_SHA256, "aclrtlaunch_infini_foreach_quotient", binding_.stream)) {}

  bool capture_safe() const override { return false; }

  Support binding_support(const Context &ctx) const override {
    const auto active = Binding::current(ctx);
    if (worker_ != std::this_thread::get_id() || active.owner != binding_.owner ||
        active.stream != binding_.stream || active.stream_id != binding_.stream_id)
      return Support::No("Ascend foreach requires the original worker, context and stream");
    return Support::Yes();
  }
  void execute(const Context &, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    if (failed_) throw std::runtime_error("Cannot reuse a failed Ascend foreach arithmetic plan");
    for (std::size_t i = 0; i < args.self.size(); ++i) {
      const auto n = args.self[i].numel();
      if (!n) continue;
      auto *output = const_cast<void *>(args.self[i].data());
      void *lhs = output, *rhs = output;
      if constexpr (inputs >= 2)
        lhs = const_cast<void *>(args.other[i].data());
      if constexpr (inputs == 3)
        rhs = const_cast<void *>(args.third[i].data());
      const auto blocks = static_cast<std::uint32_t>(std::min<std::size_t>((n + 1023) / 1024, 32));
      const auto status = launch_(blocks, binding_.stream, output, lhs, rhs,
                                  static_cast<float>(attrs.alpha), static_cast<std::int64_t>(n), inputs,
                                  static_cast<std::int32_t>(fused_product));
      if (status != ACL_SUCCESS) {
        failed_ = true;
        throw std::runtime_error("Ascend foreach arithmetic launch failed: " + std::to_string(status));
      }
    }
  }

 private:
  Binding binding_;
  std::thread::id worker_;
  ForeachLaunch launch_;
  bool failed_ = false;
};

} // namespace infini::ops::ascend::cann91

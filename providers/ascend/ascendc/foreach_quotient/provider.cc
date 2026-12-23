#include <infini/ops/contracts/foreach_addcdiv_scalar.h>
#include <infini/ops/contracts/foreach_div_scalar.h>

#include "../../common/lazy_ascendc.h"
#include "../../common/stream_binding.h"
#include "aclrtlaunch_infini_foreach_quotient.h"
#include "foreach_quotient_pin.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <thread>
#include <type_traits>

namespace {
using namespace infini::ops;
using ascend::cann91::Binding;
using Launch = decltype(&aclrtlaunch_infini_foreach_quotient);
constexpr auto device = Device::Type::kAscend;

template <class Contract>
class Plan final : public sdk::Kernel<Contract> {
 public:
  explicit Plan(const Context &context)
      : binding_(Binding::require(context)), worker_(std::this_thread::get_id()),
        launch_(ascend::cann91::resolve<Launch>("libinfiniops_ascend_foreach_quotient.so",
            INFINIOPS_FOREACH_QUOTIENT_SHA256, "aclrtlaunch_infini_foreach_quotient", binding_.stream)) {}

  bool capture_safe() const override { return false; }

  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    binding_.validate(context);
    if (worker_ != std::this_thread::get_id())
      throw std::invalid_argument("Ascend foreach quotient requires the original worker");
    if (failed_) throw std::runtime_error("Cannot reuse a failed Ascend foreach quotient plan");
    constexpr bool accumulate = std::is_same_v<Contract, contracts::ForeachAddcdivScalar>;
    for (std::size_t i = 0; i < args.self.size(); ++i) {
      const auto n = args.self[i].numel();
      if (!n) continue;
      auto *output = const_cast<void *>(args.self[i].data());
      void *lhs = output, *rhs = output;
      if constexpr (accumulate) {
        lhs = const_cast<void *>(args.other[i].data());
        rhs = const_cast<void *>(args.third[i].data());
      }
      const auto blocks = static_cast<std::uint32_t>(std::min<std::size_t>((n + 1023) / 1024, 32));
      const auto status = launch_(blocks, binding_.stream, output, lhs, rhs,
                                  static_cast<float>(attrs.alpha), static_cast<std::int64_t>(n), accumulate);
      if (status != ACL_SUCCESS) {
        failed_ = true;
        throw std::runtime_error("Ascend foreach quotient launch failed: " + std::to_string(status));
      }
    }
  }

 private:
  Binding binding_;
  std::thread::id worker_;
  Launch launch_;
  bool failed_ = false;
};

template <class Contract>
void add(sdk::Registry &registry, const char *id) {
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const auto &args, const auto &) {
      for (const auto &tensor : args.self)
        if (tensor.numel() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
          return Support::No("Ascend foreach quotient supports at most INT32_MAX elements per entry");
      return Binding::current(ctx).owner ? Support::Yes()
          : Support::No("Ascend foreach quotient requires an active 910B2C context and stream");
    },
    [](const Context &ctx, const auto &, const auto &) { return std::make_unique<Plan<Contract>>(ctx); },
    device});
  registry.set_default<Contract>(device, id);
}

void register_quotients(sdk::Registry &registry) {
  add<contracts::ForeachDivScalar>(registry, "ascend.ascendc.foreach_div_scalar.f32");
  add<contracts::ForeachAddcdivScalar>(registry, "ascend.ascendc.foreach_addcdiv_scalar.f32");
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(ascend_ascendc_foreach_quotient, register_quotients)

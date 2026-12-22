#pragma once
#include <infini/ops/experimental/prepared_choice.h>
#include <infini/ops/experimental/tuning_artifact.h>

namespace infini::ops::selection {
namespace tuning = experimental::tuning;

// Shared by installed typed calls, compatibility projections and external packages.
// Mode and amortization are independent dimensions. Old IOT1 bytes are wire tags.
inline char tag(sdk::Use use, bool capture) {
  switch (use) {
  case sdk::Use::Cached: return capture ? 'C' : 'c';
  case sdk::Use::Retained: return capture ? 'M' : 'm';
  case sdk::Use::Immediate: return capture ? 'I' : 'i';
  }
  throw std::invalid_argument("unknown preparation lifetime");
}

INFINIOPS_INTERNAL bool enabled();
INFINIOPS_INTERNAL const std::string *lookup(const tuning::DeviceTarget &, const std::string &,
                                            tuning::Scope &);
INFINIOPS_INTERNAL bool recyclable(const std::string &);
INFINIOPS_INTERNAL void report(const char *, const std::string &, const std::string &);

template <class Contract, class Identify, class Encode>
void attach(sdk::Registry &registry, Device::Type device, bool capture_safe,
            Identify identify, Encode encode) {
  if (!enabled()) return;
  registry.install_selector<Contract>(device,
      [=](const sdk::Registry &reg, const Context &ctx, const typename Contract::Args &args,
          const typename Contract::Attrs &attrs, sdk::Use use, std::optional<bool> capture)
          -> std::optional<sdk::Plan<Contract>> {
        const auto target = identify(ctx.device);
        if (!target || target->device != ctx.device) return std::nullopt;
        const auto key = tag(use, capture.value_or(capture_safe)) +
                         encode(ctx.device, Contract::metadata(args), attrs);
        tuning::Scope scope;
        const auto *id = lookup(*target, key, scope);
        if (!id) return std::nullopt;
        using Choice = tuning::PreparedChoice<Contract>;
        auto choice = std::make_unique<Choice>();
        const auto result = choice->bind(reg, ctx, args, attrs, scope, *id, recyclable(*id));
        if (result == Choice::Result::Miss) {
          report("unsupported", key, *id);
          return std::nullopt;
        }
        auto plan = Choice::release(std::move(choice), ctx);
        if (result == Choice::Result::Reused) report("reused", key, *id);
        report("selected", key, *id);
        return plan;
      });
}
} // namespace infini::ops::selection

#pragma once
#include <infini/ops/experimental/prepared_choice.h>
#include <infini/ops/experimental/tuning_key.h>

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

inline bool valid_id(const std::string &name) {
  constexpr auto alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.:@-";
  return !name.empty() && name.size() <= 256 && name.find_first_not_of(alphabet) == std::string::npos;
}

INFINIOPS_INTERNAL bool enabled();
INFINIOPS_INTERNAL bool tracing();
INFINIOPS_INTERNAL bool qualified_id(const std::string &);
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
        const auto probe = &tuning::key_detail::AliasKey<Contract>::get;
        const auto aliases = probe(args);
        if (!aliases) return std::nullopt;
        // Both the deployment and the caller may require capture. Neither can
        // weaken the other's requirement or change the legacy object's flag.
        const auto intent = tag(use, capture_safe || capture.value_or(false));
        std::string key;
        try {
          key = intent + encode(ctx.device, Contract::metadata(args), attrs);
        } catch (const std::invalid_argument &) {
          // A valid call (e.g. a NaN fill value) need not be encodable.
          return std::nullopt;
        }
        key += *aliases;
        if (key.size() > 16384) return std::nullopt;
        tuning::Scope scope;
        const auto *id = lookup(*target, key, scope);
        // Enumeration only happens during offline discovery. A saved choice
        // still passes the baseline, binding, workspace and capture guards.
        const bool one_shot_or_guarded = use == sdk::Use::Immediate || capture.has_value();
        // Explicitly qualified packages retain their existing rebind policy.
        // An ordinary source variant may depend on an address alignment.
        const auto eligible = [&](const std::string &name) {
          return valid_id(name) && (qualified_id(name) ||
                 (one_shot_or_guarded && reg.is_tuning_variant<Contract>(name)));
        };
        if (tracing() && !id) {
          for (const auto &candidate : reg.provider_ids<Contract>(ctx.device.type()))
            if (eligible(candidate) &&
                reg.can_replace<Contract>(ctx, args, attrs, Policy{candidate}, one_shot_or_guarded))
              report("candidate", key, candidate);
        }
        if (!id || !eligible(*id)) return std::nullopt;
        using Choice = tuning::PreparedChoice<Contract>;
        auto choice = std::make_unique<Choice>();
        // Projected objects pass their original capture flag and retain
        // their baseline. Standalone retained plans have no such fallback.
        const auto result = choice->bind(reg, ctx, args, attrs, scope, *id, recyclable(*id),
                                         intent, *aliases, one_shot_or_guarded);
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

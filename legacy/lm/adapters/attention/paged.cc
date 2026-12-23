#include <infini/ops/compat/generated.h>
#include "../../../../providers/common/cuda_style/paged_attention/plan.h"

namespace infini::ops::sdk {
namespace {
namespace paged = cuda_style::paged;
constexpr auto device = Device::Type::INFINIOPS_PAGED_DEVICE;
constexpr auto slot = INFINIOPS_PAGED_SLOT;

// The frozen signatures include switches and auxiliary outputs outside the
// paged kernel's inference contract. Reject them before preparing a plan.
struct Prefill {
  using Invocation = compat::FlashAttnVarlenFuncOverload1;
  using Op = paged::Prefill;
  template<class Fn>
  static bool project(const Config &config, const Invocation::Args &args, Fn fn) {
    if (config.requires_config_aware_provider()) return false;
    const auto &[q, k, v, cq, ck, alibi, table, mq, mk, dropout, scale, causal, window,
                 cap, deterministic, probabilities, out, lse, mask] = args;
    if (!table || alibi || dropout != 0 || !causal || cap != 0 || deterministic ||
        probabilities || lse || mask || window.size() != 2 || window[0] != -1 || window[1] != -1 ||
        k.ndim() != 4 || v.ndim() != 4 || k.size(3) == v.size(3)) return false;
    return fn(typename Op::Args{q, k, v, cq, ck, *table, out}, typename Op::Attrs{mq, mk, scale});
  }
};

struct Decode {
  using Invocation = compat::FlashAttnWithKvcacheOverload2;
  using Op = paged::Decode;
  template<class Fn>
  static bool project(const Config &config, const Invocation::Args &args, Fn fn) {
    if (config.requires_config_aware_provider()) return false;
    const auto &[q, kc, vc, k, v, cos, sin, lengths, rows, pad, table, alibi, scale,
                 causal, window, cap, interleaved, splits, return_lse, out, lse] = args;
    (void)interleaved;
    if (!lengths || !table || k || v || cos || sin || rows || pad || alibi ||
        !causal || cap != 0 || splits != 0 || return_lse || lse ||
        window.size() != 2 || window[0] != -1 || window[1] != -1 ||
        kc.ndim() != 4 || vc.ndim() != 4 || kc.size(3) == vc.size(3)) return false;
    return fn(typename Op::Args{q, kc, vc, *lengths, *table, out},
              typename Op::Attrs{FlashAttnWithKvcacheConfig::BoundFrom(config), scale});
  }
};

template<class Projection, class Values = typename Projection::Invocation::Values>
class Adapter;
template<class Projection, class... T>
class Adapter<Projection, std::tuple<T...>> final : public OperatorBase {
  using Op = typename Projection::Op;
  using Args = typename Op::Args;
  using Attrs = typename Op::Attrs;
public:
  static bool supports(const Config &config, const T &...values) {
    return Projection::project(config, {values...}, [](const Args &a, const Attrs &at) {
      Context ctx(a.q.device());
      return Op::validate(ctx, a, at, false) && paged::supports<Op, device>(ctx, a, at);
    });
  }
  Adapter(const Config &config, const T &...values) {
    if (!Projection::project(config, {values...}, [&](const Args &a, const Attrs &at) {
          Context ctx(a.q.device());
          if (!Op::validate(ctx, a, at, false) || !paged::supports<Op, device>(ctx, a, at))
            return false;
          metadata_.emplace(Op::metadata(a));
          attrs_ = at;
          plan_.emplace(ctx, a, at);
          return true;
        })) throw std::invalid_argument("unsupported paged attention projection");
  }
  bool capture_safe() const override { return plan_->capture_safe(); }

  void operator()(T... values) const {
    if (!config_ptr_ || !Projection::project(*config_ptr_, {values...},
        [&](const Args &a, const Attrs &at) {
          auto ctx = execution_context(a.q.device());
          if (!(attrs_ == at) || !Op::matches_metadata(a, *metadata_) ||
              !Op::validate(ctx, a, at, true)) return false;
          plan_->execute(ctx, a, at);
          return true;
        })) throw std::invalid_argument("invalid paged attention rebind");
  }
private:
  std::optional<typename Op::Metadata> metadata_;
  Attrs attrs_{};
  mutable std::optional<paged::Plan<Op, device>> plan_;
};
// Dispatch the exact reviewed signature but use the general configuration
// cache key. Unknown configuration subclasses must not hit a plain Config
// entry, even after the ordinary route has been warmed.
template<class Key, class Projection>
void add_projection(Registry &r, const char *name, const char *provider) {
  using Contract = typename Projection::Invocation;
  using Concrete = Adapter<Projection>;
  const auto id = std::string(provider) + ":" + Contract::hash;
  r.add<Contract>(compat::make_imported_provider<Key, Concrete, Contract, true>(
      id, device, slot, compat::pinned_import_qualification<Concrete, Contract>()));
  compat::LegacyRegistry::add_route(r, name, Contract::key, device, slot, id);
}
} // namespace

INFINIOPS_INTERNAL void register_paged_attention(Registry &r) {
  add_projection<FlashAttnVarlenFunc, Prefill>(r, "FlashAttnVarlenFunc", "legacy.paged_prefill");
  add_projection<FlashAttnWithKvcache, Decode>(r, "FlashAttnWithKvcache", "legacy.paged_decode");
}
} // namespace infini::ops::sdk

#include <infini/ops/compat/generated.h>

#include "submission.h"

namespace {
using namespace infini::ops;
namespace native = metax::mrope;
using Contract = native::Contract;

Support qualify(const Context &context, const Contract::Args &args,
                const Contract::Attrs &attrs, bool storage) {
  if (context.device.type() != native::device)
    return Support::No("MRoPE requires a MetaX device");
  const auto valid = Contract::validate(context, args, attrs, storage);
  return valid ? native::supported_layout(args) : valid;
}

Tensor checked_query(const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto supported = qualify(Context(args.q.device()), args, attrs, true);
  if (!supported)
    throw std::invalid_argument(supported.reason);
  return args.q;
}

class NativeMrope final : public Mrope {
public:
  NativeMrope(Tensor q, Tensor k, Tensor cos, Tensor sin, Tensor p, int head,
              int rot, int st, int sh, int sw, bool interleaved, Tensor qo, Tensor ko)
      : Mrope(checked_query({q, k, cos, sin, p, qo, ko}, {head, rot, st, sh, sw, interleaved}),
              k, cos, sin, p, head, rot, st, sh, sw, interleaved, qo, ko),
        prepared_(Contract::metadata({q, k, cos, sin, p, qo, ko})),
        attrs_{head, rot, st, sh, sw, interleaved} {
    if (q.size(0)) {
      const auto supported = native::owning_context(Context(q.device()), owner_);
      if (!supported)
        throw std::invalid_argument(supported.reason);
    }
  }

  static bool supports(const Tensor &q, const Tensor &k, const Tensor &cos,
                       const Tensor &sin, const Tensor &p, int head, int rot,
                       int st, int sh, int sw, bool interleaved, const Tensor &qo,
                       const Tensor &ko) {
    return static_cast<bool>(qualify(Context(q.device()), {q, k, cos, sin, p, qo, ko},
                                     {head, rot, st, sh, sw, interleaved}, false));
  }

  bool capture_safe() const override { return false; }

  void operator()(Tensor q, Tensor k, Tensor cos, Tensor sin, Tensor p, int head,
                  int rot, int st, int sh, int sw, bool interleaved,
                  Tensor qo, Tensor ko) const override {
    const Contract::Args args{q, k, cos, sin, p, qo, ko};
    const Contract::Attrs attrs{head, rot, st, sh, sw, interleaved};
    Context context(q.device());
    context.stream = stream_;
    const auto supported = qualify(context, args, attrs, true);
    if (!supported)
      throw std::invalid_argument(supported.reason);
    if (!(attrs == attrs_) || !Contract::matches_metadata(args, prepared_))
      throw std::invalid_argument("MRoPE metadata changed after preparation");
    if (!q.size(0))
      return;
    mcCtx_t current{};
    const auto active = native::owning_context(context, current);
    if (!active)
      throw std::invalid_argument(active.reason);
    if (current != owner_)
      throw std::invalid_argument("MRoPE requires its preparing MACA context");
    native::submit(context, args, attrs_);
  }

private:
  Contract::Metadata prepared_;
  Contract::Attrs attrs_;
  mcCtx_t owner_{};
};

void register_mrope(sdk::Registry &registry) {
  using Invocation = compat::MropeCanonicalMapping::Invocation;
  compat::add_overload<Mrope, NativeMrope, Invocation>(
      registry, "Mrope", native::provider_family, native::device, 0);
}
} // namespace

struct metax_mrope final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_mrope(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_mrope)

#include <infini/ops/compat/generated.h>
#include <infini/ops/contracts/recurrent_gated_delta_rule.h>

#include "gated_delta.h"
#include "metax_recurrent_helpers.cuh"
#include "recurrent_delta_device.inl"

namespace {
using namespace infini::ops;
using namespace infini::ops::metax_state;
using Contract = contracts::RecurrentGatedDeltaRule;
using Key = RecurrentGatedDeltaRule;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.recurrent_gated_delta_rule.0";
constexpr unsigned threads = 256;
constexpr unsigned values_per_block = 8;

constexpr std::size_t shared_bytes(std::size_t dimension) {
  return (dimension * 3 + threads + 1) * sizeof(float);
}

Support qualify_storage(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto support = Contract::validate(context, args, attrs, true);
  if (!support)
    return support;
  if (args.q.size(1) != 1)
    return Support::No("MetaX recurrent delta requires one token per request");
  return qualify_delta_layout(context, args, args.q.size(0));
}

template <bool PreserveInvalid>
class NativeRecurrent final : public Key {
public:
  NativeRecurrent(const Tensor q, const Tensor k, const Tensor v, const Tensor g, const Tensor beta,
                  Tensor state, const std::optional<Tensor> initial, const std::optional<Tensor> final,
                  Tensor out, std::optional<Tensor> final_state, bool normalize)
      : Key(q, k, v, g, beta, state, initial, final, out, final_state, normalize) {
    if (!supports(q, k, v, g, beta, state, initial, final, out, final_state, normalize))
      throw std::invalid_argument("invalid MetaX recurrent delta preparation");
    check_submission(device_, nullptr);
    check_launch_limits(device_, B_, Hv_, D_ / values_per_block, threads, shared_bytes(D_), true);
    layout_.pool = pool_;
    layout_.Hk = Hk_;
    layout_.ratio = Hv_ / Hk_;
    layout_.norm = norm_;
    layout_.indexed = initial.has_value() || final.has_value();
    layout_.initial_i64 = int64_index(initial);
    layout_.final_i64 = int64_index(final);
    copy_strides(metadata_, layout_.s);
  }

  static bool supports(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta,
                       const Tensor &state, const std::optional<Tensor> &initial, const std::optional<Tensor> &final,
                       const Tensor &out, const std::optional<Tensor> &final_state, bool normalize) {
    return bool(qualify_storage(Context(q.device()), {q, k, v, g, beta, state, initial, final, out, final_state},
                                {normalize}));
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v, const Tensor g, const Tensor beta,
                  Tensor state, const std::optional<Tensor> initial, const std::optional<Tensor> final,
                  Tensor out, std::optional<Tensor> final_state, bool normalize) const override {
    const Views live{q, k, v, g, beta, state, initial, final, out, final_state};
    CheckInvocation(live, normalize);
    if (!B_)
      return;
    check_submission(device_, stream_);
    dispatch_float(data_type_, [&](auto data) {
      dispatch_float(gate_type_, [&](auto gate) {
        if (D_ == 64)
          launch<decltype(data), decltype(gate), 64>(live);
        else
          launch<decltype(data), decltype(gate), 128>(live);
      });
    });
    check_delta_error();
  }

private:
  template <class Data, class Gate, std::size_t D>
  void launch(const Views &views) const {
    const dim3 grid(static_cast<unsigned>(B_), static_cast<unsigned>(Hv_), D / values_per_block);
    const auto stream = static_cast<mcStream_t>(stream_);
    recurrent_native_detail::kernel<Data, Gate, D, PreserveInvalid>
        <<<grid, threads, shared_bytes(D), stream>>>(
            static_cast<const Data *>(storage(views[0])), static_cast<const Data *>(storage(views[1])),
            static_cast<const Data *>(storage(views[2])), static_cast<const Gate *>(storage(views[3])),
            static_cast<const Gate *>(storage(views[4])), static_cast<Data *>(storage(views[5])),
            storage(views[6]), storage(views[7]), static_cast<Data *>(storage(views[8])),
            static_cast<Data *>(storage(views[9])), layout_);
  }

  recurrent_native_detail::Layout layout_{};
};

struct Mapping : compat::RecurrentGatedDeltaRuleCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
    const auto valid = qualify_storage(context, args, attrs);
    return valid ? qualify_context(context) : valid;
  }
};

struct metax_state_recurrent_delta final {
  static void publish(sdk::Registry &registry);
};

void metax_state_recurrent_delta::publish(sdk::Registry &registry) {
  compat::add_overload<Key, NativeRecurrent<false>, Mapping::Invocation>(
      registry, "RecurrentGatedDeltaRule", provider_id, device, 0);
  compat::add_canonical_native_view<Key, NativeRecurrent<true>, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_state_recurrent_delta)

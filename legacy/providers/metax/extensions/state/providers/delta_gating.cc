#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>

#include <infini/ops/compat/generated.h>
#include <infini/ops/contracts/fused_gated_delta_net_gating.h>

#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>

#include "context.h"

namespace {
using namespace infini::ops;
using Contract = contracts::FusedGatedDeltaNetGating;
using Key = FusedGatedDeltaNetGating;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.fused_gated_delta_net_gating.0";
constexpr unsigned threads = 256;

#include "delta_gating_device.inl"

std::size_t launch_blocks(std::size_t items) {
  return items / threads + (items % threads != 0);
}

Support qualifies(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto valid = Contract::validate(context, args, attrs, true);
  if (!valid)
    return valid;
  if (launch_blocks(args.a.numel()) > std::numeric_limits<int>::max())
    return Support::No("MetaX delta gating launch exceeds its grid limit");
  return Support::Yes();
}

class NativeGating final : public Key {
public:
  NativeGating(Tensor a_log, Tensor a, Tensor b, Tensor dt_bias, float beta, float threshold,
               Tensor g, Tensor beta_output)
      : Key(a_log, a, b, dt_bias, beta, threshold, g, beta_output) {
    const auto valid = qualifies(Context(device_), {a_log, a, b, dt_bias, g, beta_output}, {beta, threshold});
    if (!valid)
      throw std::invalid_argument(valid.reason);
    layout_.total = total_;
    layout_.seq = seq_;
    layout_.hidden = hidden_;
    layout_.beta = beta;
    layout_.threshold = threshold;
    for (std::size_t i = 0; i < metadata_.size(); ++i)
      for (std::size_t d = 0; d < metadata_[i].ndim(); ++d)
        layout_.strides[i][d] = metadata_[i].stride(d);
  }

  static bool supports(const Tensor &a_log, const Tensor &a, const Tensor &b, const Tensor &dt_bias,
                       float beta, float threshold, const Tensor &g, const Tensor &beta_output) {
    return bool(qualifies(Context(a.device()), {a_log, a, b, dt_bias, g, beta_output}, {beta, threshold}));
  }

  void operator()(Tensor a_log, Tensor a, Tensor b, Tensor dt_bias, float beta, float threshold,
                  Tensor g, Tensor beta_output) const override {
    std::array<Tensor, 6> live{a_log, a, b, dt_bias, g, beta_output};
    for (std::size_t i = 0; i < live.size(); ++i)
      if (!std::equal_to<Tensor>{}(live[i], metadata_[i]) ||
          (live[i].numel() && !live[i].data()))
        throw std::invalid_argument("MetaX delta gating metadata changed or nonempty storage is null");
    if (std::memcmp(&beta, &beta_, sizeof(beta)) ||
        std::memcmp(&threshold, &threshold_, sizeof(threshold)))
      throw std::invalid_argument("MetaX delta gating attributes changed after preparation");
    if (!total_)
      return;

    Context context(a.device());
    context.stream = stream_;
    const auto ownership = metax_state::qualify_context(context);
    if (!ownership)
      throw std::invalid_argument(ownership.reason);
    const auto stream = static_cast<mcStream_t>(stream_);
    const auto grid = static_cast<unsigned>(launch_blocks(total_));
    switch (a.dtype()) {
      case DataType::kFloat32: launch<float>(live, grid, stream); break;
      case DataType::kFloat16: launch<__half>(live, grid, stream); break;
      case DataType::kBFloat16: launch<__maca_bfloat16>(live, grid, stream); break;
      default: throw std::logic_error("invalid prepared MetaX delta gating dtype");
    }
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess)
      throw std::runtime_error(mcGetErrorString(status));
  }

private:
  template <class T>
  void launch(std::array<Tensor, 6> &tensors, unsigned grid, mcStream_t stream) const {
    gating_detail::kernel<T><<<grid, threads, 0, stream>>>(
        static_cast<const T *>(tensors[0].data()), static_cast<const T *>(tensors[1].data()),
        static_cast<const T *>(tensors[2].data()), static_cast<const T *>(tensors[3].data()),
        static_cast<float *>(tensors[4].data()), static_cast<float *>(tensors[5].data()), layout_);
  }

  gating_detail::Layout layout_{};
};

struct Mapping : compat::FusedGatedDeltaNetGatingCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
    const auto valid = qualifies(context, args, attrs);
    return valid ? metax_state::qualify_context(context) : valid;
  }
};

struct metax_state_delta_gating final {
  static void publish(sdk::Registry &registry);
};

void metax_state_delta_gating::publish(sdk::Registry &registry) {
  compat::add_overload<Key, NativeGating, Mapping::Invocation>(
      registry, "FusedGatedDeltaNetGating", provider_id, device, 0);
  compat::add_canonical_native_view<Key, NativeGating, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_state_delta_gating)

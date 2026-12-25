#include <infini/ops/compat/generated.h>
#include <infini/ops/contracts/chunk_gated_delta_rule.h>

#include "gated_delta.h"
#include "metax_chunk_helpers.cuh"
#include "chunk_delta_device.inl"

namespace {
using namespace infini::ops;
using namespace infini::ops::metax_state;
using Contract = contracts::ChunkGatedDeltaRule;
using Key = ChunkGatedDeltaRule;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.chunk_gated_delta_rule.0";

Support qualify_storage(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  auto support = Contract::validate(context, args, attrs, true);
  if (!support)
    return support;
  const auto requests = args.cu_seqlens ? args.cu_seqlens->size(0) - 1 : args.q.size(0);
  support = qualify_delta_layout(context, args, requests);
  if (!support)
    return support;
  const auto dimension = args.q.size(3), heads = args.v.size(2);
  const auto cells = dimension * dimension;
  const auto max = std::numeric_limits<std::size_t>::max();
  if (!contiguous_index(args.cu_seqlens) || requests > max / heads ||
      requests * heads > max / (cells * sizeof(float)) ||
      requests * heads * cells > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()))
    return Support::No("MetaX chunk delta requires contiguous boundaries and bounded FP32 workspace");
  return Support::Yes();
}

class NativeChunk final : public Key {
public:
  NativeChunk(const Tensor q, const Tensor k, const Tensor v, const Tensor g, const Tensor beta,
              Tensor state, const std::optional<Tensor> cu, const std::optional<Tensor> initial,
              const std::optional<Tensor> final, Tensor out, std::optional<Tensor> final_state,
              bool normalize, std::size_t chunk)
      : Key(q, k, v, g, beta, state, cu, initial, final, out, final_state, normalize, chunk) {
    if (!supports(q, k, v, g, beta, state, cu, initial, final, out, final_state, normalize, chunk))
      throw std::invalid_argument("invalid MetaX chunk delta preparation");
    check_submission(device_, nullptr);
    check_launch_limits(device_, B_, Hv_, 1, D_, 0, false);
    workspace_bytes_ = B_ * Hv_ * D_ * D_ * sizeof(float);
    layout_.pool = pool_;
    layout_.Hk = Hk_;
    layout_.ratio = Hv_ / Hk_;
    layout_.norm = norm_;
    layout_.T = T_;
    layout_.packed = cu.has_value();
    layout_.indexed = initial.has_value() || final.has_value();
    layout_.cu_i64 = int64_index(cu);
    layout_.initial_i64 = int64_index(initial);
    layout_.final_i64 = int64_index(final);
    copy_strides(metadata_, layout_.s);
  }

  static bool supports(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &g, const Tensor &beta,
                       const Tensor &state, const std::optional<Tensor> &cu, const std::optional<Tensor> &initial,
                       const std::optional<Tensor> &final, const Tensor &out, const std::optional<Tensor> &final_state,
                       bool normalize, std::size_t chunk) {
    return chunk <= static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) &&
           bool(qualify_storage(Context(q.device()), {q, k, v, g, beta, state, cu, initial, final, out, final_state},
                                {normalize, static_cast<std::int64_t>(chunk)}));
  }

  std::size_t workspace_size_in_bytes() const override { return workspace_bytes_; }

  void operator()(const Tensor q, const Tensor k, const Tensor v, const Tensor g, const Tensor beta,
                  Tensor state, const std::optional<Tensor> cu, const std::optional<Tensor> initial,
                  const std::optional<Tensor> final, Tensor out, std::optional<Tensor> final_state,
                  bool normalize, std::size_t chunk) const override {
    const Views live{q, k, v, g, beta, state, cu, initial, final, out, final_state};
    CheckInvocation(live, normalize, chunk);
    if (!B_)
      return;
    check_submission(device_, stream_);
    check_chunk_workspace(workspace_, workspace_size_in_bytes_, workspace_bytes_, live);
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
    const dim3 grid(static_cast<unsigned>(B_), static_cast<unsigned>(Hv_));
    const auto stream = static_cast<mcStream_t>(stream_);
    chunk_native_detail::kernel<Data, Gate, D><<<grid, D, 0, stream>>>(
        static_cast<float *>(workspace_), static_cast<const Data *>(storage(views[0])),
        static_cast<const Data *>(storage(views[1])), static_cast<const Data *>(storage(views[2])),
        static_cast<const Gate *>(storage(views[3])), static_cast<const Gate *>(storage(views[4])),
        static_cast<Data *>(storage(views[5])), storage(views[6]), storage(views[7]), storage(views[8]),
        static_cast<Data *>(storage(views[9])), static_cast<Data *>(storage(views[10])), layout_);
  }

  std::size_t workspace_bytes_{};
  chunk_native_detail::Layout layout_{};
};

struct Mapping : compat::ChunkGatedDeltaRuleCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
    const auto valid = qualify_storage(context, args, attrs);
    return valid ? qualify_context(context) : valid;
  }
};

struct metax_state_chunk_delta final {
  static void publish(sdk::Registry &registry);
};

void metax_state_chunk_delta::publish(sdk::Registry &registry) {
  compat::add_overload<Key, NativeChunk, Mapping::Invocation>(
      registry, "ChunkGatedDeltaRule", provider_id, device, 0);
  compat::add_canonical_native_view<Key, NativeChunk, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_state_chunk_delta)

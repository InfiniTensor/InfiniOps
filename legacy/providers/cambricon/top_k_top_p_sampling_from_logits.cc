#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/bang/sampling/submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCambricon;
constexpr char provider_id[] = "pilot.cambricon.top_k_top_p_sampling_from_logits.0";
using Operation = TopKTopPSamplingFromLogits;
class LegacySampling final : public Operation {
public:
  LegacySampling(Tensor logits, Tensor top_k, Tensor top_p, std::optional<Tensor> indices,
                 std::string order, bool deterministic, bool check_nan,
                 std::optional<std::int64_t> seed, std::optional<std::int64_t> offset, Tensor out)
      : Operation(logits, top_k, top_p, indices, order, deterministic, check_nan, seed, offset, out),
        submission_(logits, out) {
    validate(logits, top_k, top_p, indices, order, deterministic, check_nan, out);
  }

  void operator()(Tensor logits, Tensor top_k, Tensor top_p, std::optional<Tensor> indices,
                  std::string order, bool deterministic, bool check_nan,
                  std::optional<std::int64_t> seed, std::optional<std::int64_t> offset,
                  Tensor out) const override {
    validate(logits, top_k, top_p, indices, order, deterministic, check_nan, out);
    submission_.run(static_cast<cnrtQueue_t>(stream_), logits, top_k, top_p, indices,
                    order == "joint", seed, offset, out);
  }

private:
  // Keep the assertions of the fixed slot in debug builds.
  static void validate([[maybe_unused]] const Tensor &logits,
                       [[maybe_unused]] const Tensor &top_k,
                       [[maybe_unused]] const Tensor &top_p,
                       [[maybe_unused]] const std::optional<Tensor> &indices,
                       [[maybe_unused]] const std::string &order,
                       [[maybe_unused]] bool deterministic, [[maybe_unused]] bool check_nan,
                       [[maybe_unused]] const Tensor &out) {
    assert((logits.dtype() == DataType::kFloat16 || logits.dtype() == DataType::kBFloat16 ||
            logits.dtype() == DataType::kFloat32) &&
           "The Cambricon `TopKTopPSamplingFromLogits` provider requires float16, bfloat16, or float32 logits.");
    assert(logits.IsContiguous() && out.IsContiguous() &&
           "The Cambricon `TopKTopPSamplingFromLogits` provider requires contiguous logits and output.");
    assert(logits.device().type() == device && out.device().type() == device &&
           logits.device().index() == out.device().index() &&
           "The Cambricon `TopKTopPSamplingFromLogits` provider requires logits and output on the same Cambricon device.");
    assert(top_k.device().type() == Device::Type::kCpu && top_p.device().type() == Device::Type::kCpu &&
           top_k.IsContiguous() && top_p.IsContiguous() &&
           "The Cambricon `TopKTopPSamplingFromLogits` provider requires contiguous host-side top_k and top_p tensors.");
    assert((order == "top_k_first" || order == "joint") &&
           "The Cambricon `TopKTopPSamplingFromLogits` provider supports top_k_first and joint filtering.");
    assert(deterministic && "The Cambricon `TopKTopPSamplingFromLogits` provider supports only deterministic sampling.");
    assert(!check_nan && "The Cambricon `TopKTopPSamplingFromLogits` provider does not support check_nan.");
    assert((!indices || (indices->IsContiguous() &&
             (indices->device().type() == Device::Type::kCpu ||
              (indices->device().type() == device && indices->device().index() == logits.device().index())))) &&
           "The Cambricon `TopKTopPSamplingFromLogits` provider requires contiguous host or same-device indices.");
  }

  cambricon::SamplingSubmission<false> submission_;
};

void register_sampling(sdk::Registry &registry) {
  compat::add_overload<Operation, LegacySampling, compat::TopKTopPSamplingFromLogitsOverload0>(
      registry, "TopKTopPSamplingFromLogits", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_cambricon_sampling final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_sampling(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_sampling)

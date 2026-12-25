#include <infini/ops/compat/generated.h>
#include "../../../../providers/cpu/native/top_k_top_p_sampling_from_logits/submission.h"
#include <cassert>
#include <optional>
#include <string>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCpu;
constexpr char provider_id[] = "pilot.cambricon_host.top_k_top_p_sampling_from_logits.0";
using Operation = TopKTopPSamplingFromLogits;
class FrozenCpuSampling final : public Operation {
public:
  FrozenCpuSampling(const Tensor logits, const Tensor top_k, const Tensor top_p,
           const std::optional<Tensor> indices,
           const std::string filter_apply_order, const bool deterministic,
           const bool check_nan, const std::optional<int64_t> seed,
           const std::optional<int64_t> offset, Tensor out)
      : TopKTopPSamplingFromLogits(logits, top_k, top_p, indices,
                                   filter_apply_order, deterministic, check_nan,
                                   seed, offset, out),
        layout_{batch_size_, vocab_size_} {
    ValidateSupportedOptions(indices, filter_apply_order, deterministic,
                             check_nan);
  }

  void operator()(const Tensor logits, const Tensor top_k, const Tensor top_p,
                  const std::optional<Tensor> indices,
                  const std::string filter_apply_order,
                  const bool deterministic, const bool check_nan,
                  const std::optional<int64_t> seed,
                  const std::optional<int64_t> offset,
                  Tensor out) const override {
    ValidateSupportedOptions(indices, filter_apply_order, deterministic,
                             check_nan);
    cpu::submit_frozen_sampling(layout_, logits, top_k, top_p, seed, offset, out);
  }
private:
  static void ValidateSupportedOptions(const std::optional<Tensor> indices,
                                       const std::string& filter_apply_order,
                                       const bool deterministic,
                                       const bool check_nan) {
    assert(!indices.has_value() &&
           "The CPU `TopKTopPSamplingFromLogits` provider does not support "
           "`indices`.");
    assert(filter_apply_order == "top_k_first" &&
           "The CPU `TopKTopPSamplingFromLogits` provider supports only "
           "`top_k_first`.");
    assert(deterministic &&
           "The CPU `TopKTopPSamplingFromLogits` provider supports only the "
           "deterministic path.");
    assert(!check_nan &&
           "The CPU `TopKTopPSamplingFromLogits` provider does not support "
           "`check_nan`.");
  }

  cpu::SamplingLayout layout_;
};
void register_host_sampling(sdk::Registry &registry) {
  if constexpr (DeviceEnabled<device>::value) {
    compat::add_overload<Operation, FrozenCpuSampling, compat::TopKTopPSamplingFromLogitsOverload0>(
        registry, "TopKTopPSamplingFromLogits", provider_id, device, 0, compat::legacy_interface_only);
  }
}
} // namespace
struct pilot_cambricon_host_sampling final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_host_sampling(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_host_sampling)

#include <infini/ops/compat/generated.h>

#include "../../../providers/ascend/aclnn/embedding/execution.h"

namespace infini::ops {

template <>
class Operator<Embedding, Device::Type::kAscend> : public Embedding {
public:
  Operator(const Tensor input, const Tensor weight, const std::optional<int64_t> padding_idx,
           const std::optional<double> max_norm, const double norm_type,
           const bool scale_grad_by_freq, const bool sparse, Tensor out)
      : Embedding(input, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse, out),
        execution_(input, weight, out) {
    assert((weight_dtype_ == DataType::kFloat16 || weight_dtype_ == DataType::kBFloat16 ||
            weight_dtype_ == DataType::kFloat32) &&
           "`Embedding`: Ascend path supports `float16`, `bfloat16`, and `float32` weights");
  }

  Operator(const Tensor input, const Tensor weight, Tensor out)
      : Operator(input, weight, std::nullopt, std::nullopt, 2.0, false, false, out) {}

  [[deprecated("Use the PyTorch-compatible overload instead.")]]
  Operator(const Tensor input, const Tensor weight, const int64_t padding_idx,
           const bool scale_grad_by_freq, const bool sparse, Tensor out)
      : Operator(input, weight, padding_idx, std::nullopt, 2.0, scale_grad_by_freq, sparse, out) {}

  void operator()(const Tensor input, const Tensor weight, const std::optional<int64_t>,
                  const std::optional<double> max_norm, const double norm_type,
                  const bool, const bool, Tensor out) const override {
    execution_.run(static_cast<aclrtStream>(stream_), input, weight, out, max_norm, norm_type);
  }

private:
  ascend::aclnn::EmbeddingExecution<false> execution_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;
constexpr char provider_id[] = "pilot.ascend.embedding.0";
using Native = Operator<Embedding, device>;

void register_embedding(sdk::Registry &registry) {
  compat::add_overload<Embedding, Native, compat::EmbeddingOverload0>(
      registry, "Embedding", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Embedding, Native, compat::EmbeddingOverload1>(
      registry, "Embedding", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Embedding, Native, compat::EmbeddingOverload2>(
      registry, "Embedding", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_embedding final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_embedding(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_embedding)

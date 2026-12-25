#include <infini/ops/compat/generated.h>

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../providers/common/cuda_style/embedding/submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;
constexpr char provider_id[] = "pilot.hygon.embedding.0";
using Backend = Runtime<device>;

class HygonEmbedding final : public Embedding {
public:
  HygonEmbedding(Tensor input, Tensor weight, std::optional<std::int64_t> padding,
                 std::optional<double> max_norm, double norm_type, bool scale, bool sparse,
                 Tensor out)
      : Embedding(input, weight, padding, max_norm, norm_type, scale, sparse, out),
        submission_(input, weight, out, max_norm.has_value()) {}

  HygonEmbedding(Tensor input, Tensor weight, Tensor out)
      : HygonEmbedding(input, weight, std::nullopt, std::nullopt, 2., false, false, out) {}

  HygonEmbedding(Tensor input, Tensor weight, std::int64_t padding, bool scale, bool sparse,
                 Tensor out)
      : HygonEmbedding(input, weight, padding, std::nullopt, 2., scale, sparse, out) {}

  using Embedding::operator();

  void operator()(Tensor input, Tensor weight, std::optional<std::int64_t>,
                  std::optional<double> max_norm, double norm_type, bool, bool,
                  Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input, weight, max_norm, norm_type, out);
  }

private:
  cuda_style::EmbeddingSubmission<Backend> submission_;
};

void register_embedding(sdk::Registry &registry) {
  compat::add_overload<Embedding, HygonEmbedding, compat::EmbeddingOverload0>(
      registry, "Embedding", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Embedding, HygonEmbedding, compat::EmbeddingOverload1>(
      registry, "Embedding", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Embedding, HygonEmbedding, compat::EmbeddingOverload2>(
      registry, "Embedding", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct hygon_pilot_embedding final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_embedding(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_pilot_embedding)

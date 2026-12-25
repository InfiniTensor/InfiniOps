#include <infini/ops/compat/generated.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../../../providers/common/cuda_style/embedding/submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.embedding.0";
using Backend = Runtime<device>;

class MetaXEmbedding final : public Embedding {
public:
  MetaXEmbedding(Tensor input, Tensor weight, std::optional<std::int64_t> padding,
                 std::optional<double> max_norm, double norm, bool scale, bool sparse, Tensor out)
      : Embedding{input, weight, padding, max_norm, norm, scale, sparse, out},
        submission_(input, weight, out, max_norm.has_value()) {}

  MetaXEmbedding(Tensor input, Tensor weight, Tensor out)
      : MetaXEmbedding(input, weight, std::nullopt, std::nullopt, 2.0, false, false, out) {}

  MetaXEmbedding(Tensor input, Tensor weight, std::int64_t padding, bool scale, bool sparse, Tensor out)
      : MetaXEmbedding(input, weight, padding, std::nullopt, 2.0, scale, sparse, out) {}

  using Embedding::operator();

  void operator()(Tensor input, Tensor weight, std::optional<std::int64_t>,
                  std::optional<double> max_norm, double norm, bool, bool, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input, weight, max_norm, norm, out);
  }

private:
  cuda_style::EmbeddingSubmission<Backend> submission_;
};

void register_embedding(sdk::Registry &registry) {
  compat::add_overload<Embedding, MetaXEmbedding, compat::EmbeddingOverload0>(
      registry, "Embedding", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Embedding, MetaXEmbedding, compat::EmbeddingOverload1>(
      registry, "Embedding", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Embedding, MetaXEmbedding, compat::EmbeddingOverload2>(
      registry, "Embedding", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct metax_pilot_embedding final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_embedding(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_embedding)

#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/cnnl/embedding/submission.h"

namespace infini::ops {
template <>
class Operator<Embedding, Device::Type::kCambricon> : public Embedding {
public:
  Operator(Tensor input, Tensor weight, std::optional<std::int64_t> padding,
           std::optional<double> max_norm, double norm, bool scale, bool sparse, Tensor out)
      : Embedding(input, weight, padding, max_norm, norm, scale, sparse, out),
        submission_(input, weight, out, layout(), num_indices_, max_norm.has_value()) {}

  Operator(Tensor input, Tensor weight, Tensor out)
      : Operator(input, weight, std::nullopt, std::nullopt, 2.0, false, false, out) {}

  [[deprecated("Use the PyTorch-compatible overload instead.")]]
  Operator(Tensor input, Tensor weight, std::int64_t padding, bool scale, bool sparse, Tensor out)
      : Operator(input, weight, padding, std::nullopt, 2.0, scale, sparse, out) {}

  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

  void operator()(Tensor input, Tensor weight, std::optional<std::int64_t>,
                  std::optional<double> max_norm, double norm, bool, bool, Tensor out) const override {
    if (num_indices_ && embedding_dim_)
      assert(max_norm.has_value() == max_norm_.has_value() &&
             "`CambriconEmbedding` max_norm presence changed after creation");
    submission_.run(stream_, workspace_, workspace_size_in_bytes_, layout(),
                    input, weight, max_norm, norm, out.data());
  }

private:
  cambricon::embedding::Layout layout() const {
    return {input_shape_, weight_shape_, out_shape_, input_strides_, weight_strides_, out_strides_};
  }

  cambricon::embedding::Submission<false> submission_;
};
} // namespace infini::ops

namespace {
using namespace infini::ops;
void register_embedding(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kCambricon;
  constexpr char id[] = "pilot.cambricon.embedding.0";
  using Native = Operator<Embedding, device>;
  compat::add_overload<Embedding, Native, compat::EmbeddingOverload0>(
      registry, "Embedding", id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Embedding, Native, compat::EmbeddingOverload1>(
      registry, "Embedding", id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Embedding, Native, compat::EmbeddingOverload2>(
      registry, "Embedding", id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_cambricon_embedding final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_embedding(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_embedding)

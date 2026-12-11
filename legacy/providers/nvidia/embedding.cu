#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../providers/common/cuda_style/embedding/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class NvidiaEmbedding final : public Embedding {
public:
  NvidiaEmbedding(const Tensor input, const Tensor weight, std::optional<std::int64_t> padding,
                  std::optional<double> max_norm, double norm, bool scale, bool sparse, Tensor out)
      : Embedding{input, weight, padding, max_norm, norm, scale, sparse, out},
        submission_(input, weight, out, max_norm.has_value()) {}

  NvidiaEmbedding(const Tensor input, const Tensor weight, Tensor out)
      : NvidiaEmbedding(input, weight, std::nullopt, std::nullopt, 2.0, false, false, out) {}

  NvidiaEmbedding(const Tensor input, const Tensor weight, std::int64_t padding,
                  bool scale, bool sparse, Tensor out)
      : NvidiaEmbedding(input, weight, padding, std::nullopt, 2.0, scale, sparse, out) {}

  using Embedding::operator();
  bool capture_safe() const override { return !max_norm_.has_value(); }

  void operator()(const Tensor input, const Tensor weight, std::optional<std::int64_t>,
                  std::optional<double> max_norm, double norm, bool, bool, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), input, weight, max_norm, norm, out);
  }

private:
  cuda_style::EmbeddingSubmission<Backend> submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_embedding_0(Registry &registry) {
#if INFINIOPS_NVIDIA_EMBEDDING_FUSED_GRAPH
  constexpr auto qualification = compat::legacy_fused_object;
#else
  constexpr auto qualification = compat::legacy_interface_only;
#endif
  constexpr auto id = "lm.native.nvidia.embedding.0";
  compat::add_overload<Embedding, NvidiaEmbedding, compat::EmbeddingOverload0>(
      registry, "Embedding", id, device, 0, qualification);
  compat::add_overload<Embedding, NvidiaEmbedding, compat::EmbeddingOverload1>(
      registry, "Embedding", id, device, 0, qualification);
  compat::add_overload<Embedding, NvidiaEmbedding, compat::EmbeddingOverload2>(
      registry, "Embedding", id, device, 0, qualification);
}
} // namespace sdk
} // namespace infini::ops

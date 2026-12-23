#include "../../common/direct_registration.h"

#include "../../../providers/cpu/native/embedding/submission.h"

namespace infini::ops {
namespace {
class CpuEmbedding final : public Embedding {
 public:
  CpuEmbedding(Tensor input, Tensor weight, std::optional<std::int64_t> padding,
               std::optional<double> max_norm, double norm, bool scale, bool sparse, Tensor out)
      : Embedding(input, weight, padding, max_norm, norm, scale, sparse, out) {
    validate(input, weight, out, max_norm.has_value());
  }

  CpuEmbedding(Tensor input, Tensor weight, Tensor out)
      : CpuEmbedding(input, weight, std::nullopt, std::nullopt, 2.0, false, false, out) {}

  CpuEmbedding(Tensor input, Tensor weight, std::int64_t padding, bool scale, bool sparse, Tensor out)
      : CpuEmbedding(input, weight, padding, std::nullopt, 2.0, scale, sparse, out) {}

  using Embedding::operator();

  void operator()(Tensor input, Tensor weight, std::optional<std::int64_t>, std::optional<double> max_norm,
                  double, bool, bool, Tensor out) const override {
    if (input.shape() != input_shape_ || input.dtype() != input_dtype_ ||
        weight.shape() != weight_shape_ || weight.dtype() != weight_dtype_ ||
        out.shape() != out_shape_ || out.dtype() != out_dtype_)
      throw std::invalid_argument("CPU Embedding call metadata differs from Make");
    validate(input, weight, out, max_norm.has_value());
    cpu::submit_embedding(input, weight, out, num_indices_, vocab_size_, embedding_dim_);
  }

 private:
  static void validate(const Tensor &input, const Tensor &weight, const Tensor &out, bool max_norm) {
    if (const auto *reason = cpu::embedding_layout_error(input, weight, out, max_norm))
      throw std::invalid_argument(reason);
  }
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(cpu_embedding_0, CpuEmbedding, compat::EmbeddingOverload1, compat::EmbeddingOverload2)

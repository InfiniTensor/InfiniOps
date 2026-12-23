#include "../../common/direct_registration.h"

#include "../../../providers/nvidia/flashinfer/top_k_top_p_sampling_from_logits/submission.h"

namespace infini::ops {
namespace {
class FlashInferSampling final : public TopKTopPSamplingFromLogits {
public:
  FlashInferSampling(Tensor logits, Tensor top_k, Tensor top_p, std::optional<Tensor> indices,
                      std::string order, bool deterministic, bool check_nan,
                      std::optional<std::int64_t> seed, std::optional<std::int64_t> offset, Tensor out)
      : TopKTopPSamplingFromLogits(logits, top_k, top_p, indices, order, deterministic, check_nan, seed, offset, out),
        submission_(logits, top_k, top_p, indices, order, deterministic, check_nan, out) {}

  std::size_t workspace_size_in_bytes() const override { return submission_.workspace_size_in_bytes(); }

  void operator()(Tensor logits, Tensor top_k, Tensor top_p, std::optional<Tensor> indices,
                  std::string order, bool deterministic, bool check_nan,
                  std::optional<std::int64_t> seed, std::optional<std::int64_t> offset,
                  Tensor out) const override {
    submission_.run(static_cast<cudaStream_t>(stream_), workspace_, workspace_size_in_bytes_,
                    logits, top_k, top_p, indices, order, deterministic, check_nan, seed, offset, out,
                    nvidia_flashinfer::RngEncoding::LegacyUnsigned);
  }

private:
  nvidia_flashinfer::Submission submission_;
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_top_k_top_p_sampling_from_logits_16, FlashInferSampling)

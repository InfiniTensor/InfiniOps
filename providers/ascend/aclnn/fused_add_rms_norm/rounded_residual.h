#pragma once

#include "../common/launch.h"
#include "aclnnop/aclnn_add.h"
#include "aclnnop/aclnn_cast.h"
#include "aclnnop/aclnn_rms_norm.h"

#include <algorithm>
#include <array>
#include <memory>
#include <utility>

namespace infini::ops::ascend::aclnn {

// A half-precision fused ACLNN kernel does not always match the contract's
// rounded-residual result. Round the sum in residual storage, normalize in
// FP32, and round the normalized output once.
class RoundedResidualRms {
public:
  explicit RoundedResidualRms(const Tensor &input)
      : residual_fp32_(dimensions(input), ACL_FLOAT, nullptr),
        weight_fp32_({static_cast<int64_t>(input.size(-1))}, ACL_FLOAT, nullptr),
        normalized_fp32_(dimensions(input), ACL_FLOAT, nullptr),
        rstd_(outer_dimensions(input), ACL_FLOAT, nullptr),
        elements_(input.numel()), width_(input.size(-1)),
        output_type_(ToAclDtype(input.dtype())) {
    alpha_ = aclCreateScalar(&one_, ACL_FLOAT);
    if (!alpha_)
      throw std::runtime_error("Ascend fused RMSNorm could not create its add scalar");
  }

  ~RoundedResidualRms() {
    if (alpha_)
      release(IsAclRuntimeAlive());
  }

  void release(bool runtime_alive) {
    for (auto *descriptor : {&residual_fp32_, &weight_fp32_, &normalized_fp32_, &rstd_}) {
      if (runtime_alive)
        descriptor->destroy();
      else
        descriptor->release();
    }
    if (runtime_alive && alpha_)
      aclDestroyScalar(alpha_);
    alpha_ = nullptr;
  }

  void run(aclrtStream stream, aclTensor *input, aclTensor *residual,
           aclTensor *weight, float epsilon) const {
    auto *r32 = temporary(residual_fp32_, stream, elements_, "fused_rms_residual_fp32");
    auto *w32 = temporary(weight_fp32_, stream, width_, "fused_rms_weight_fp32");
    auto *y32 = temporary(normalized_fp32_, stream, elements_, "fused_rms_output_fp32");
    auto *rstd = temporary(rstd_, stream, elements_ / width_, "fused_rms_separate_rstd");
    std::array<CannCall, 5> calls{{
        {aclnnInplaceAdd, "add rounded fused RMSNorm residual"},
        {aclnnCast, "promote fused RMSNorm residual"},
        {aclnnCast, "promote fused RMSNorm weight"},
        {aclnnRmsNorm, "normalize rounded residual"},
        {aclnnCast, "store rounded fused RMSNorm output"},
    }};
    // Resolve every query and reserve workspace before the first write.
    calls[0].accept(aclnnInplaceAddGetWorkspaceSize(
        residual, input, alpha_, &calls[0].bytes, &calls[0].executor));
    calls[1].accept(aclnnCastGetWorkspaceSize(residual, ACL_FLOAT, r32,
                                              &calls[1].bytes, &calls[1].executor));
    calls[2].accept(aclnnCastGetWorkspaceSize(weight, ACL_FLOAT, w32,
                                              &calls[2].bytes, &calls[2].executor));
    calls[3].accept(aclnnRmsNormGetWorkspaceSize(r32, w32, static_cast<double>(epsilon),
                                                y32, rstd, &calls[3].bytes, &calls[3].executor));
    calls[4].accept(aclnnCastGetWorkspaceSize(y32, output_type_, input,
                                              &calls[4].bytes, &calls[4].executor));
    submit_sequence(stream, calls);
  }

  // The legacy composition uses native RMSNorm on the stored sum, just
  // as separate Add and RMSNorm calls do. Do not promote its weight or
  // normalized result: that would change the original rounding boundaries.
  static void run_native(aclrtStream stream, aclTensor *input, aclTensor *residual,
                         aclTensor *weight, aclTensor *rstd, float epsilon) {
    float one = 1.f;
    std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> alpha(
        aclCreateScalar(&one, ACL_FLOAT), aclDestroyScalar);
    if (!alpha || !input || !residual || !weight || !rstd)
      throw std::runtime_error("Ascend rounded RMSNorm could not bind its operands");
    std::array<CannCall, 2> calls{{
        {aclnnInplaceAdd, "add rounded RMSNorm residual"},
        {aclnnRmsNorm, "normalize stored residual"},
    }};
    calls[0].accept(aclnnInplaceAddGetWorkspaceSize(
        residual, input, alpha.get(), &calls[0].bytes, &calls[0].executor));
    calls[1].accept(aclnnRmsNormGetWorkspaceSize(
        residual, weight, static_cast<double>(epsilon), input, rstd,
        &calls[1].bytes, &calls[1].executor));
    submit_sequence(stream, calls);
  }

private:
  template <class Calls>
  static void submit_sequence(aclrtStream stream, Calls &calls) {
    std::uint64_t bytes = 0;
    for (const auto &call : calls)
      bytes = std::max(bytes, call.bytes);
    auto &workspace = GetWorkspacePool().Ensure(stream, bytes);
    if (bytes && !workspace.buf)
      throw std::runtime_error("Ascend fused RMSNorm could not allocate workspace");
    for (auto &call : calls)
      call.submit(workspace.buf, stream);
  }

  struct CannCall {
    decltype(&aclnnCast) run;
    const char *operation;
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;

    ~CannCall() {
      if (executor)
        aclDestroyAclOpExecutor(executor);
    }
    void accept(int status) const {
      check(status, operation);
      if (!executor)
        throw std::runtime_error(std::string(operation) + " returned no executor");
    }
    void submit(void *workspace, aclrtStream stream) {
      // Successful submission consumes a non-repeatable executor.
      auto *submitted = std::exchange(executor, nullptr);
      check(run(workspace, bytes, submitted, stream), operation);
    }
  };

  static std::vector<int64_t> dimensions(const Tensor &tensor) {
    return {tensor.shape().begin(), tensor.shape().end()};
  }
  static std::vector<int64_t> outer_dimensions(const Tensor &tensor) {
    return {tensor.shape().begin(), tensor.shape().end() - 1};
  }
  static aclTensor *temporary(AclTensorCache &cache, aclrtStream stream,
                              std::size_t elements, const char *slot) {
    auto &arena = GetWorkspacePool().Ensure(stream, elements * sizeof(float), slot);
    if (!arena.buf)
      throw std::runtime_error(std::string("Ascend fused RMSNorm could not allocate ") + slot);
    auto *tensor = cache.get(arena.buf);
    if (!tensor)
      throw std::runtime_error(std::string("Ascend fused RMSNorm could not bind ") + slot);
    return tensor;
  }

  mutable AclTensorCache residual_fp32_, weight_fp32_, normalized_fp32_, rstd_;
  std::size_t elements_, width_;
  aclDataType output_type_;
  float one_ = 1.0f;
  aclScalar *alpha_ = nullptr;
};

} // namespace infini::ops::ascend::aclnn

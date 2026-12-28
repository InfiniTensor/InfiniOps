#pragma once

#include "../common/launch.h"
#include "aclnnop/aclnn_embedding.h"
#include "aclnnop/aclnn_embedding_renorm.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>

namespace infini::ops::ascend::aclnn {

// The renormalization and gather share a stream-ordered arena. Repeatable
// executors retain their descriptors and must be rebound to each live address.
template <bool Checked>
class EmbeddingExecution {
  mutable EagerWorkspace eager_;
public:
  EmbeddingExecution(const Tensor &input, const Tensor &weight, const Tensor &out)
      : input_(input), weight_(weight), out_(out) {}

  ~EmbeddingExecution() {
    if (IsAclRuntimeAlive()) {
      input_.release();
      weight_.release();
      out_.release();
    }
  }

  void run(aclrtStream stream, const Tensor &input, const Tensor &weight,
           const Tensor &out, std::optional<double> max_norm, double norm_type, const Context *ctx = nullptr) const {
    auto *weight_data = const_cast<void *>(weight.data());
    auto *input_data = const_cast<void *>(input.data());
    auto *out_data = const_cast<void *>(out.data());
    auto *table = descriptor(weight_, weight, weight_data);
    auto *indices = descriptor(input_, input, input_data);
    auto *output = descriptor(out_, out, out_data);

    if (max_norm) {
      if (!renorm_) {
        const auto status = aclnnEmbeddingRenormGetWorkspaceSize(
            table, indices, *max_norm, norm_type, &renorm_bytes_, &renorm_);
        validate(status, "`aclnnEmbeddingRenormGetWorkspaceSize` failed");
        enable_reuse(renorm_);
      } else {
        aclSetInputTensorAddr(renorm_, 0, table, weight_data);
        aclSetInputTensorAddr(renorm_, 1, indices, input_data);
      }
    }
    if (!gather_) {
      const auto status = aclnnEmbeddingGetWorkspaceSize(table, indices, output,
                                                          &gather_bytes_, &gather_);
      validate(status, "`aclnnEmbeddingGetWorkspaceSize` failed");
      enable_reuse(gather_);
    } else {
      aclSetInputTensorAddr(gather_, 0, table, weight_data);
      aclSetInputTensorAddr(gather_, 1, indices, input_data);
      aclSetOutputTensorAddr(gather_, 0, output, out_data);
    }

    auto *arena = eager_.get(ctx, stream, std::max(renorm_bytes_, gather_bytes_));
    if (max_norm)
      validate(aclnnEmbeddingRenorm(arena, renorm_bytes_, renorm_, stream),
               "`aclnnEmbeddingRenorm` failed");
    validate(aclnnEmbedding(arena, gather_bytes_, gather_, stream),
             "`aclnnEmbedding` failed");
  }

private:
  static aclTensor *descriptor(AclTensorCache &cache, const Tensor &tensor, void *data) {
    if constexpr (Checked)
      return bind(cache, tensor);
    return cache.get(data);
  }

  static void validate([[maybe_unused]] int status, [[maybe_unused]] const char *operation) {
    if constexpr (Checked)
      check(status, operation);
    else
      assert(status == ACL_SUCCESS && operation);
  }

  static void enable_reuse(aclOpExecutor *executor) {
    if constexpr (Checked) {
      if (!executor)
        throw std::runtime_error("Ascend Embedding returned no executor");
      check(aclSetAclOpExecutorRepeatable(executor), "aclSetAclOpExecutorRepeatable");
    } else {
      aclSetAclOpExecutorRepeatable(executor);
    }
  }

  mutable AclTensorCache input_, weight_, out_;
  mutable aclOpExecutor *renorm_ = nullptr;
  mutable aclOpExecutor *gather_ = nullptr;
  mutable std::uint64_t renorm_bytes_ = 0;
  mutable std::uint64_t gather_bytes_ = 0;
};

} // namespace infini::ops::ascend::aclnn

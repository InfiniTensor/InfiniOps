#pragma once

#include "aclnn_fill_scalar.h"
#include "aclnn_fill_tensor.h"
#include "../common/launch.h"

#include <cstdint>
#include <cstring>

namespace infini::ops::ascend::aclnn {

class FillScalar {
public:
  FillScalar() = default;
  FillScalar(const FillScalar &) = delete;
  FillScalar &operator=(const FillScalar &) = delete;
  ~FillScalar() {
    if (scalar_ && IsAclRuntimeAlive())
      aclDestroyScalar(scalar_);
  }

  void initialize(double value, bool int64_output = false) {
    if (int64_output) {
      // The Fill contract validates representability after truncation.
      integer_ = static_cast<std::int64_t>(value);
      scalar_ = aclCreateScalar(&integer_, ACL_INT64);
      return;
    }
    value_ = value;
    scalar_ = aclCreateScalar(&value_, ACL_DOUBLE);
  }
  void initialize_bits(double value) {
    static_assert(sizeof(integer_) == sizeof(value));
    std::memcpy(&integer_, &value, sizeof(value));
    scalar_ = aclCreateScalar(&integer_, ACL_INT64);
  }
  aclScalar *get() const { return scalar_; }

private:
  double value_{};
  std::int64_t integer_{};
  aclScalar *scalar_ = nullptr;
};

// Both registrations submit through the same lowering. The caller supplies
// its validation policy so the legacy launch keeps its existing assertions.
template <typename Validation>
class FillOutput {
  mutable EagerWorkspace eager_;
public:
  explicit FillOutput(const Tensor &out) : out_(out) {}

  void scalar(aclrtStream stream, aclScalar *value, const Tensor &out, const Context *ctx = nullptr) const {
    if (!out.numel())
      return;
    submit<aclnnInplaceFillScalarGetWorkspaceSize, aclnnInplaceFillScalar>(
        ctx, stream, value, out, "aclnnInplaceFillScalarGetWorkspaceSize",
        "aclnnInplaceFillScalar");
  }

  void tensor(aclrtStream stream, AclTensorCache &value_cache,
              const Tensor &value, const Tensor &out, const Context *ctx = nullptr) const {
    if (!out.numel())
      return;
    auto *input = value_cache.get(const_cast<void *>(value.data()));
    Validation::descriptor(input);
    submit<aclnnInplaceFillTensorGetWorkspaceSize, aclnnInplaceFillTensor>(
        ctx, stream, input, out, "aclnnInplaceFillTensorGetWorkspaceSize",
        "aclnnInplaceFillTensor");
  }

private:
  template <auto Query, auto Execute, typename Value>
  void submit(const Context *ctx, aclrtStream stream, Value *value, const Tensor &out,
              const char *query_name, const char *execute_name) const {
    auto *output = out_.get(const_cast<void *>(out.data()));
    Validation::descriptor(output);
    aclOpExecutor *executor = nullptr;
    std::uint64_t bytes = 0;
    const auto status = Query(output, value, &bytes, &executor);
    Validation::status(status, query_name);
    Validation::executor(executor);
    auto *workspace = eager_.get(ctx, stream, bytes);
    Validation::status(Execute(workspace, bytes, executor, stream), execute_name);
  }

  mutable AclTensorCache out_;
};

} // namespace infini::ops::ascend::aclnn

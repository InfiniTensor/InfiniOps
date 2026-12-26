#pragma once

#include "../../aclnn/common/first_query_guard.h"
#include "../../aclnn/common/status.h"
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_gelu_v2.h>
#include <aclnnop/aclnn_mul.h>
#include <memory>

namespace infini::ops::ascend::gate {
using Forward = contracts::GatedActivation;
using Handle = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

// GeGluV3 rounds the final product only. Store the BF16 activation in
// the disjoint output, then consume that exact storage on the same stream.
class StagedGelu {
  struct Descriptors {
    Handle gate, up, y;
    void release() noexcept {
      gate.release();
      up.release();
      y.release();
    }
  };
  inline static aclnn::FirstQueryGuard guard_;
  Descriptors tensors_;

  static Handle describe(const Tensor &t) {
    std::int64_t shape[] = {std::int64_t(t.size(0)), std::int64_t(t.size(1))};
    std::int64_t strides[] = {shape[1], 1};
    Handle h(aclCreateTensor(shape, 2, ACL_BF16, strides, 0, ACL_FORMAT_ND, shape, 2,
                             const_cast<void *>(t.data())), aclDestroyTensor);
    if (!h) throw std::runtime_error("ACLNN staged GELU descriptor creation failed");
    return h;
  }

  // CANN can reject repeatable GELU executors. Keep descriptors only.
  template<auto Query, auto Submit, class... Args>
  void submit(aclrtStream stream, const char *op, Args... args) {
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    auto lock = guard_.enter();
    const auto status = Query(args..., &bytes, &executor);
    if (status != ACL_SUCCESS && executor) guard_.retire(op, status, tensors_);
    aclnn::check(status, op);
    if (!executor) throw std::runtime_error("ACLNN staged GELU missing executor");
    if (bytes) guard_.retire_prepared("ACLNN staged GELU expected zero workspace", tensors_);
    const auto rc = Submit(nullptr, 0, executor, stream);
    if (rc != ACL_SUCCESS) guard_.retire_submission(op, rc, tensors_);
  }

public:
  static bool eligible(const Forward::Args &a, const Forward::Attrs &v) {
    guard_.check();
    return v.act == 1 && a.gate.IsContiguous() && a.up.IsContiguous() && a.y.IsContiguous() &&
           a.gate.size(0) <= 4096 && a.gate.size(1) <= 16384;
  }

  explicit StagedGelu(const Forward::Args &a)
      : tensors_{describe(a.gate), describe(a.up), describe(a.y)} {}

  void run(aclrtStream stream, const Forward::Args &a) {
    auto bind = [](const Handle &h, const Tensor &t) {
      aclnn::check(aclSetRawTensorAddr(h.get(), const_cast<void *>(t.data())), "bind staged GELU");
    };
    bind(tensors_.gate, a.gate);
    bind(tensors_.up, a.up);
    bind(tensors_.y, a.y);
    submit<aclnnGeluV2GetWorkspaceSize, aclnnGeluV2>(
        stream, "aclnnGeluV2", tensors_.gate.get(), std::int64_t{1}, tensors_.y.get());
    submit<aclnnInplaceMulGetWorkspaceSize, aclnnInplaceMul>(
        stream, "aclnnInplaceMul", tensors_.y.get(), tensors_.up.get());
  }
};
} // namespace infini::ops::ascend::gate

#ifndef INFINI_OPS_ASCEND_DIV_KERNEL_H_
#define INFINI_OPS_ASCEND_DIV_KERNEL_H_

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_div.h"
#include "base/div.h"
#include "native/ascend/common.h"
#include "native/ascend/staging_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Div, Device::Type::kAscend> : public Div {
 public:
  Operator(const Tensor input, const Tensor other, Tensor out)
      : Div(input, other, out),
        in_cache_(input),
        other_cache_(other),
        out_cache_(out),
        staged_in_cache_(ascend::MakeContiguousCache(input)),
        staged_other_cache_(ascend::MakeContiguousCache(other)) {}

  Operator(const Tensor input, const Tensor other,
           const std::optional<std::string> rounding_mode, Tensor out)
      : Div(input, other, rounding_mode, out),
        in_cache_(input),
        other_cache_(other),
        out_cache_(out),
        staged_in_cache_(ascend::MakeContiguousCache(input)),
        staged_other_cache_(ascend::MakeContiguousCache(other)) {}

  Operator(const Tensor input, const double other, Tensor out)
      : Div(input, other, out),
        in_cache_(input),
        out_cache_(out),
        staged_in_cache_(ascend::MakeContiguousCache(input)) {
    scalar_storage_ = static_cast<float>(other);
    scalar_ = aclCreateScalar(&scalar_storage_, ACL_FLOAT);
    assert(scalar_ != nullptr && "`AscendDiv` failed to create scalar.");
  }

  Operator(const Tensor input, const double other,
           const std::optional<std::string> rounding_mode, Tensor out)
      : Div(input, other, rounding_mode, out),
        in_cache_(input),
        out_cache_(out),
        staged_in_cache_(ascend::MakeContiguousCache(input)) {
    scalar_storage_ = static_cast<float>(other);
    scalar_ = aclCreateScalar(&scalar_storage_, ACL_FLOAT);
    assert(scalar_ != nullptr && "`AscendDiv` failed to create scalar.");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    in_cache_.release();
    other_cache_.release();
    out_cache_.release();
    staged_in_cache_.release();
    staged_other_cache_.release();
    if (scalar_) aclDestroyScalar(scalar_);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor other,
                  Tensor out) const override {
    RunTensor(input, other, out, std::nullopt);
  }

  void operator()(const Tensor input, const Tensor other,
                  const std::optional<std::string> rounding_mode,
                  Tensor out) const override {
    RunTensor(input, other, out, rounding_mode);
  }

  void operator()(Tensor input, const Tensor other) const override {
    (void)input;
    (void)other;
    std::fprintf(
        stderr,
        "%s:%d (%s): Ascend `Div` requires an explicit output tensor.\n",
        __FILE__, __LINE__, __func__);
    assert(false && "Ascend `Div` requires an explicit output tensor");
    std::abort();
  }

  void operator()(
      Tensor input, const Tensor other,
      const std::optional<std::string> rounding_mode) const override {
    (void)input;
    (void)other;
    (void)rounding_mode;
    std::fprintf(
        stderr,
        "%s:%d (%s): Ascend `Div` requires an explicit output tensor.\n",
        __FILE__, __LINE__, __func__);
    assert(false && "Ascend `Div` requires an explicit output tensor");
    std::abort();
  }

  void operator()(const Tensor input, const double other,
                  Tensor out) const override {
    RunScalar(input, other, out, std::nullopt);
  }

  void operator()(const Tensor input, const double other,
                  const std::optional<std::string> rounding_mode,
                  Tensor out) const override {
    RunScalar(input, other, out, rounding_mode);
  }

 private:
  static void RequirePlainDivision(const std::optional<std::string>& mode) {
    if (mode.has_value() && !mode->empty()) {
      std::fprintf(
          stderr,
          "%s:%d (%s): Ascend `Div` only supports `rounding_mode=null`.\n",
          __FILE__, __LINE__, __func__);
      assert(false && "Ascend `Div` only supports `rounding_mode=null`");
      std::abort();
    }
  }

  void RunTensor(const Tensor input, const Tensor other, Tensor out,
                 const std::optional<std::string>& rounding_mode) const {
    RequirePlainDivision(rounding_mode);
    if (out.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    void* input_data = const_cast<void*>(input.data());
    void* other_data = const_cast<void*>(other.data());
    void* staged_data = nullptr;
    aclTensor* t_in;
    aclTensor* t_other;
    if (input.data() == out.data()) {
      t_in = ascend::StageTensor(input, in_cache_, staged_in_cache_,
                                 "ascend_div_stage_in", stream, staged_data);
      input_data = staged_data;
    } else {
      t_in = in_cache_.get(input_data);
    }
    if (other.data() == out.data()) {
      t_other =
          ascend::StageTensor(other, other_cache_, staged_other_cache_,
                              "ascend_div_stage_other", stream, staged_data);
      other_data = staged_data;
    } else {
      t_other = other_cache_.get(other_data);
    }
    auto t_out = out_cache_.get(out.data());

    if (!tensor_executor_) {
      ascend::CheckAcl(
          aclnnDivGetWorkspaceSize(t_in, t_other, t_out, &tensor_ws_size_,
                                   &tensor_executor_),
          "Div workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(tensor_executor_),
                       "Div repeatable executor");
    } else {
      ascend::CheckAcl(
          aclSetInputTensorAddr(tensor_executor_, 0, t_in, input_data),
          "Div input address");
      ascend::CheckAcl(
          aclSetInputTensorAddr(tensor_executor_, 1, t_other, other_data),
          "Div other address");
      ascend::CheckAcl(
          aclSetOutputTensorAddr(tensor_executor_, 0, t_out, out.data()),
          "Div output address");
    }
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, tensor_ws_size_);
    ascend::CheckAcl(
        aclnnDiv(arena.buf, tensor_ws_size_, tensor_executor_, stream),
        "Div execution");
  }

  void RunScalar(const Tensor input, const double /*other*/, Tensor out,
                 const std::optional<std::string>& rounding_mode) const {
    RequirePlainDivision(rounding_mode);
    if (out.numel() == 0) return;
    auto stream = static_cast<aclrtStream>(stream_);
    void* input_data = const_cast<void*>(input.data());
    void* staged_data = nullptr;
    aclTensor* t_in;
    if (input.data() == out.data()) {
      t_in = ascend::StageTensor(input, in_cache_, staged_in_cache_,
                                 "ascend_div_stage_in", stream, staged_data);
      input_data = staged_data;
    } else {
      t_in = in_cache_.get(input_data);
    }
    auto t_out = out_cache_.get(out.data());

    if (!scalar_executor_) {
      ascend::CheckAcl(
          aclnnDivsGetWorkspaceSize(t_in, scalar_, t_out, &scalar_ws_size_,
                                    &scalar_executor_),
          "Divs workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(scalar_executor_),
                       "Divs repeatable executor");
    } else {
      ascend::CheckAcl(
          aclSetInputTensorAddr(scalar_executor_, 0, t_in, input_data),
          "Divs input address");
      ascend::CheckAcl(
          aclSetOutputTensorAddr(scalar_executor_, 0, t_out, out.data()),
          "Divs output address");
    }
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, scalar_ws_size_);
    ascend::CheckAcl(
        aclnnDivs(arena.buf, scalar_ws_size_, scalar_executor_, stream),
        "Divs execution");
  }

  mutable ascend::AclTensorCache in_cache_;
  mutable ascend::AclTensorCache other_cache_;
  mutable ascend::AclTensorCache out_cache_;
  mutable ascend::AclTensorCache staged_in_cache_;
  mutable ascend::AclTensorCache staged_other_cache_;
  mutable aclOpExecutor* tensor_executor_ = nullptr;
  mutable uint64_t tensor_ws_size_ = 0;
  mutable aclOpExecutor* scalar_executor_ = nullptr;
  mutable uint64_t scalar_ws_size_ = 0;
  float scalar_storage_ = 1.0f;
  aclScalar* scalar_ = nullptr;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_DIV_KERNEL_H_

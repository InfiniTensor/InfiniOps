#pragma once

#include "submission.h"

#include <algorithm>
#include <cassert>

namespace infini::ops::ascend::aclnn {

// Frozen slot 0 retains repeatable executors and its own BF16 buffer.
// Keep this policy separate from the one-shot CANN executor used by Plan.
class RepeatableArgmaxSubmission {
public:
  RepeatableArgmaxSubmission(const Tensor &input, const Tensor &out)
      : submission_(input, out) {}

  void prepare(std::int64_t count) {
    if (!submission_.promote)
      return;
    auto ret = aclrtMalloc(&cast_data_, submission_.bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    assert(ret == ACL_SUCCESS && "Ascend `Argmax` failed to allocate BF16 promotion buffer");
    submission_.prepare_promotion(count, cast_data_);
  }

  ~RepeatableArgmaxSubmission() {
    if (!IsAclRuntimeAlive())
      return;
    submission_.input.release();
    submission_.out.release();
    if (submission_.promote) {
      submission_.promoted.release();
      aclrtFree(cast_data_);
    }
  }

  void run(aclrtStream stream, const Tensor &input, Tensor out) const {
    auto *input_address = const_cast<void *>(input.data());
    auto *t_input = submission_.input.get(input_address);
    auto *t_out = submission_.out.get(out.data());
    auto *t_arg_input = t_input;
    if (submission_.promote) {
      auto *t_cast = submission_.promoted.get(cast_data_);
      t_arg_input = t_cast;
      if (!cast_executor_) {
        auto ret = submission_.query_cast(t_input, t_cast, &cast_ws_size_, &cast_executor_);
        assert(ret == ACL_SUCCESS && "Ascend `Argmax` BF16 cast workspace query failed");
        aclSetAclOpExecutorRepeatable(cast_executor_);
      } else {
        aclSetInputTensorAddr(cast_executor_, 0, t_input, input_address);
        aclSetOutputTensorAddr(cast_executor_, 0, t_cast, cast_data_);
      }
    }
    if (!argmax_executor_) {
      auto ret = submission_.query_argmax(t_arg_input, t_out, &argmax_ws_size_, &argmax_executor_);
      assert(ret == ACL_SUCCESS && "Ascend `Argmax` workspace query failed");
      aclSetAclOpExecutorRepeatable(argmax_executor_);
    } else {
      aclSetInputTensorAddr(argmax_executor_, 0, t_arg_input,
                            submission_.promote ? cast_data_ : input_address);
      aclSetOutputTensorAddr(argmax_executor_, 0, t_out, out.data());
    }
    auto &arena = GetWorkspacePool().Ensure(stream, std::max(cast_ws_size_, argmax_ws_size_));
    if (submission_.promote) {
      auto ret = aclnnCast(arena.buf, cast_ws_size_, cast_executor_, stream);
      assert(ret == ACL_SUCCESS && "Ascend `Argmax` BF16 cast failed");
    }
    auto ret = aclnnArgMax(arena.buf, argmax_ws_size_, argmax_executor_, stream);
    assert(ret == ACL_SUCCESS && "Ascend `Argmax` execution failed");
  }

private:
  ArgmaxSubmission submission_;
  void *cast_data_ = nullptr;
  mutable aclOpExecutor *cast_executor_ = nullptr;
  mutable std::uint64_t cast_ws_size_ = 0;
  mutable aclOpExecutor *argmax_executor_ = nullptr;
  mutable std::uint64_t argmax_ws_size_ = 0;
};

} // namespace infini::ops::ascend::aclnn

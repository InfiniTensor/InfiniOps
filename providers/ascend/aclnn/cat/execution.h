#pragma once

#include <infini/ops/runtime.h>
#include "../common/status.h"
#include "../common/descriptor_binding.h"
#include "aclnn/aclnn_base.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_cat.h"

#include <cstdint>
#include <vector>

namespace infini::ops::ascend::aclnn {

struct NativeBackend;

// Some frozen executors retain descriptors even if list construction failed.
// Keep that cleanup policy separate from the shared prepare/rebind flow.
template <bool Checked, class Backend = NativeBackend, bool FrozenLifetime = false>
class CatExecution {
  using TensorCache = typename Backend::TensorCache;
public:
  CatExecution(const std::vector<Tensor> &inputs, int64_t dim, const Tensor &out)
      : out_(out), dim_(dim) {
    inputs_.reserve(inputs.size());
    for (const auto &tensor : inputs)
      inputs_.emplace_back(tensor);
  }

  ~CatExecution() {
    if (!Backend::runtime_alive())
      return;
    // The list owns its inputs. The repeatable executor retains the output
    // descriptor, so its cache cannot destroy that descriptor separately.
    if (list_ || FrozenLifetime) {
      for (auto &input : inputs_)
        input.release();
    }
    if constexpr (FrozenLifetime)
      out_.release();
    if (list_) {
      aclDestroyTensorList(list_);
    }
    if constexpr (!FrozenLifetime) {
      if (!Checked || executor_)
        out_.release();
    }
  }

  void run(aclrtStream stream, const std::vector<Tensor> &inputs, const Tensor &out) const {
    run_with_workspace(stream, [stream](std::uint64_t bytes) {
      return Backend::workspace(stream, bytes).buf;
    }, inputs, out);
  }

  template <class Workspace>
  void run_with_workspace(aclrtStream stream, Workspace workspace,
                          const std::vector<Tensor> &inputs, const Tensor &out) const {
    if constexpr (Checked) {
      if (list_ && !repeatable_)
        throw std::runtime_error("Ascend Cat plan failed to prepare its executor");
    }
    auto *address = const_cast<void *>(out.data());
    auto *output = descriptor(out_, out);
    if (!executor_) {
      std::vector<const aclTensor *> tensors(inputs_.size());
      for (std::size_t i = 0; i < tensors.size(); ++i)
        tensors[i] = descriptor(inputs_[i], inputs[i]);
      list_ = aclCreateTensorList(tensors.data(), static_cast<uint64_t>(tensors.size()));
      if constexpr (Checked) {
        if (!list_)
          throw std::runtime_error("Ascend Cat returned no tensor list");
      }
      [[maybe_unused]] const auto status =
          aclnnCatGetWorkspaceSize(list_, dim_, output, &bytes_, &executor_);
      if constexpr (Checked) {
        check(status, "aclnnCatGetWorkspaceSize");
        if (!executor_)
          throw std::runtime_error("Ascend Cat returned no executor");
        check(aclSetAclOpExecutorRepeatable(executor_), "aclSetAclOpExecutorRepeatable");
        repeatable_ = true;
      } else {
        aclSetAclOpExecutorRepeatable(executor_);
      }
    } else {
      // The executor sees the same list and descriptors at each rebind.
      for (std::size_t i = 0; i < inputs_.size(); ++i)
        descriptor(inputs_[i], inputs[i]);
      [[maybe_unused]] const auto status = aclSetOutputTensorAddr(executor_, 0, output, address);
      if constexpr (Checked)
        check(status, "aclSetOutputTensorAddr");
    }
    [[maybe_unused]] const auto status = aclnnCat(workspace(bytes_), bytes_, executor_, stream);
    if constexpr (Checked)
      check(status, "aclnnCat");
  }

private:
  static aclTensor *descriptor(TensorCache &cache, const Tensor &tensor) {
    return bind_descriptor<Checked>(cache, tensor);
  }

  mutable std::vector<TensorCache> inputs_;
  mutable TensorCache out_;
  int64_t dim_;
  mutable aclTensorList *list_ = nullptr;
  mutable aclOpExecutor *executor_ = nullptr;
  mutable uint64_t bytes_ = 0;
  mutable bool repeatable_ = false;
};

} // namespace infini::ops::ascend::aclnn

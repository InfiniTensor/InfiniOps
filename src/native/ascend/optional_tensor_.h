#ifndef INFINI_OPS_ASCEND_OPTIONAL_TENSOR__H_
#define INFINI_OPS_ASCEND_OPTIONAL_TENSOR__H_

#include <optional>

#include "native/ascend/common.h"
#include "native/ascend/error_.h"

namespace infini::ops::ascend {

class OptionalTensor {
 public:
  explicit OptionalTensor(const std::optional<Tensor>& tensor) {
    if (tensor && tensor->numel()) {
      cache_ = AclTensorCache(*tensor);
      desc_ = cache_.get(const_cast<void*>(tensor->data()));
    }
  }

  aclTensor* get() const { return desc_; }

  void release() { cache_.release(); }

  void BindInput(aclOpExecutor* executor, int index,
                 const std::optional<Tensor>& tensor) const {
    if (desc_) {
      CheckAcl(AclSetInputTensorAddr(executor, index, desc_,
                                     const_cast<void*>(tensor.value().data())),
               "Optional input address");
    }
  }

  void BindOutput(aclOpExecutor* executor, int index,
                  std::optional<Tensor> tensor) const {
    if (desc_) {
      CheckAcl(
          AclSetOutputTensorAddr(executor, index, desc_, tensor.value().data()),
          "Optional output address");
    }
  }

 private:
  AclTensorCache cache_;

  aclTensor* desc_{nullptr};
};

}  // namespace infini::ops::ascend

#endif

#pragma once

#include <infini/ops/runtime.h>

#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "status.h"

#include <stdexcept>
#include <string>

namespace infini::ops::ascend::aclnn {

inline aclTensor *bind(AclTensorCache &descriptor, const Tensor &view) {
  auto *tensor = descriptor.get(const_cast<void *>(view.data()));
  if (!tensor)
    throw std::runtime_error("Ascend ACLNN could not bind a tensor descriptor");
  return tensor;
}

} // namespace infini::ops::ascend::aclnn

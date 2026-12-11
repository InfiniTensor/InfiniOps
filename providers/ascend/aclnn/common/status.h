#pragma once

#include "acl/acl.h"

#include <stdexcept>
#include <string>

namespace infini::ops::ascend::aclnn {
inline void check(int status, const char *operation) {
  if (status != ACL_SUCCESS)
    throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
}
} // namespace infini::ops::ascend::aclnn

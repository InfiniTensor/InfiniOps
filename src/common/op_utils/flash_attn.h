#ifndef INFINI_OPS_COMMON_OP_UTILS_FLASH_ATTN_H_
#define INFINI_OPS_COMMON_OP_UTILS_FLASH_ATTN_H_

#include "device.h"
#include "tensor.h"

namespace infini::ops::flash_attn_detail {

inline bool SupportsDenseHeadSize(const Tensor& q, bool paged) {
  const auto head_size = q.size(-1);
  return head_size <= 256 || (!paged && head_size == 512 &&
                              q.device().type() == Device::Type::kMetax);
}

}  // namespace infini::ops::flash_attn_detail

#endif  // INFINI_OPS_COMMON_OP_UTILS_FLASH_ATTN_H_

#pragma once
#include "api.h"

inline int aclnnMatmulGetWorkspaceSize(const aclTensor *input, const aclTensor *other,
                                       const aclTensor *out, std::int8_t cube_math_type,
                                       std::uint64_t *bytes, aclOpExecutor **executor) {
  attribute = cube_math_type;
  addresses = {input->address, other->address, out->address};
  return query_common(bytes, executor);
}

inline constexpr auto aclnnMatmul = execute_common;

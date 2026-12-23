#pragma once
#include <cstdint>
inline int query_common(std::uint64_t *bytes, aclOpExecutor **out) {
  if (*bytes != 0 || *out != nullptr) record("nonempty_query_state");
  int status = result("query"); *bytes = 8; *out = failure == "null" ? nullptr : &executor; return status;
}
inline int aclnnCastGetWorkspaceSize(aclTensor *a, int type, aclTensor *y, std::uint64_t *b, aclOpExecutor **e) {
  addresses = {a->address,y->address}; attribute=type; return query_common(b,e);
}
inline int aclnnMulGetWorkspaceSize(aclTensor *a, aclTensor *x, aclTensor *y, std::uint64_t *b, aclOpExecutor **e) {
  addresses = {a->address,x->address,y->address}; return query_common(b,e);
}
inline int aclnnSoftmaxGetWorkspaceSize(aclTensor *a, int64_t axis, aclTensor *y, std::uint64_t *b, aclOpExecutor **e) {
  addresses = {a->address,y->address}; attribute=(int)axis; return query_common(b,e);
}
inline int execute_common(void *, std::uint64_t, aclOpExecutor *, aclrtStream) { return result("execute"); }
inline constexpr auto aclnnCast = execute_common;
inline constexpr auto aclnnMul = execute_common;
inline constexpr auto aclnnSoftmax = execute_common;


inline int aclnnCatGetWorkspaceSize(aclTensorList *, int64_t dim, aclTensor *out, std::uint64_t *bytes, aclOpExecutor **e) {
  attribute=(int)dim; addresses={out->address}; return query_common(bytes,e);
}
inline auto constexpr aclnnCat = execute_common;

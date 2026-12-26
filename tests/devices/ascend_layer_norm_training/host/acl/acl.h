#pragma once
#include "acl_rt.h"
#include <cstdint>
using aclrtContext = void *;
using aclmdlRI = void *;
using aclmdlRICaptureStatus = int;
constexpr int ACL_MODEL_RI_CAPTURE_STATUS_NONE = 0;
namespace mock_acl {
inline int device_context;
inline void *current = &device_context;
inline void *foreign_stream = nullptr;
inline bool capturing = false;
inline int patch = 0;
inline float elapsed = 0;
inline int launches = 0;
}
inline int aclrtGetCurrentContext(void **p) { *p = mock_acl::current; return 0; }
inline int aclrtStreamGetId(void *, int32_t *p) { *p = 1; return 0; }
inline int aclrtGetVersion(int32_t *a, int32_t *b, int32_t *c) {
  *a = 1; *b = 17; *c = mock_acl::patch;
  return 0;
}
inline int aclrtGetStreamOverflowSwitch(void *stream, uint32_t *) {
  return stream == mock_acl::foreign_stream ? 107003 : 0;
}
inline int aclmdlRICaptureGetInfo(void *, int *status, void **) {
  *status = mock_acl::capturing;
  return 0;
}

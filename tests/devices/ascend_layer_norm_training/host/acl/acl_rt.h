#pragma once
using aclrtStream = void *;
constexpr int ACL_SUCCESS = 0;
inline int aclrtGetDevice(int *id) { *id = 0; return ACL_SUCCESS; }
inline const char *aclrtGetSocName() { return "Ascend910B2C"; }

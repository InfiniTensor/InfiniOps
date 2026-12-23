#pragma once

#include <cstddef>

using aclError = int;
using aclrtContext = void *;
using aclrtStream = void *;
inline constexpr int ACL_SUCCESS = 0;
inline constexpr int ACL_MEM_MALLOC_NORMAL_ONLY = 0;
aclError aclrtGetCurrentContext(aclrtContext *);
aclError aclrtMalloc(void **, std::size_t, int);
aclError aclrtSynchronizeStream(aclrtStream);
aclError aclrtSynchronizeDevice();
aclError aclrtFree(void *);

#pragma once

#include <cassert>
#include <cstdio>
#include <cstdlib>

// These checks guard memory accesses and arithmetic even under NDEBUG.
// A failed constructor must never publish a partially initialized operator.
#define INFINI_OPS_INVALID(message)                                       \
  do {                                                                    \
    std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, __func__, \
                 message);                                                \
    assert(false && message);                                             \
    std::abort();                                                         \
  } while (false)

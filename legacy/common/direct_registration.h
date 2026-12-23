#pragma once

#include "lm_direct_routes.h"

// Define the same one external registration function as the replaced unit.
// The private generated alias supplies the device, physical ID, slot and first
// overload. Additional overloads are explicit, in their original order.
#define INFINIOPS_LEGACY_DIRECT(Route, ...)                                     \
  namespace infini::ops::sdk {                                                  \
  INFINIOPS_INTERNAL void register_lm_native_##Route(Registry &registry) {       \
    compat::direct::Route<__VA_ARGS__>::add(registry);                          \
  }                                                                            \
  }

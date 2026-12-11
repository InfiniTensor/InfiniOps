#pragma once

#include "launch.h"
#include "native/cambricon/data_type_.h"
#include <infini/rt.h>

#define NRAM_MAX_SIZE (1024 * 240)

namespace infini::ops {
using infini::rt::BFloat16;
using infini::rt::Float16;
} // namespace infini::ops

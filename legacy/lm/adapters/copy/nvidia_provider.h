#pragma once
#include "native/cuda/nvidia/ops/copy/kernel.h"
#include "../../../providers/nvidia/copy_guard.h"

namespace infini::ops::lm_copy {
using Nvidia = nvidia::copy_metadata::GuardedCopy<Operator<Copy, Device::Type::kNvidia>,
#if INFINIOPS_NVIDIA_COPY_SHARED_METADATA
    nvidia::copy_metadata::Upload::AlreadyPublished>;
#else
    nvidia::copy_metadata::Upload::Strided>;
#endif
} // namespace infini::ops::lm_copy

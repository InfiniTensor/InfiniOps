#pragma once

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"

#include "../../../common/cuda_style/silu_and_mul/submission.h"

namespace infini::ops::hygon {
using SiluAndMulRuntime = Runtime<Device::Type::kHygon>;
using SiluAndMulSubmission = cuda_style::SiluAndMulSubmission<SiluAndMulRuntime>;
}

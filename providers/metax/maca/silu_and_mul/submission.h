#pragma once

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"

#include "../../../common/cuda_style/silu_and_mul/submission.h"

namespace infini::ops::metax {
using SiluAndMulSubmission = cuda_style::SiluAndMulSubmission<Runtime<Device::Type::kMetax>>;
}

#include <infini/ops/contracts/mul.h>
#include <cuda_runtime.h>
#include "../../../../../common/gpu/packed_math.h"

namespace {
using Packed = PackedMath<contracts::Mul, true>;
}
INFINIOPS_IMPLEMENTATION(CANDIDATE, Packed)

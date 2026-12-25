#include <infini/ops/contracts/silu.h>
#include <cuda_runtime.h>
#include "../../../../../common/gpu/packed_math.h"

namespace {
using Packed = PackedMath<contracts::Silu, false>;
}
INFINIOPS_IMPLEMENTATION(CANDIDATE, Packed)

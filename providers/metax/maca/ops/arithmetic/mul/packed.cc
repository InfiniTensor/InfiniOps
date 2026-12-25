#include <infini/ops/contracts/mul.h>
#include <mcr/mc_runtime.h>
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/packed_math.h"

namespace {
using Packed = PackedMath<contracts::Mul, true>;
}
INFINIOPS_IMPLEMENTATION(CANDIDATE, Packed)

#include <infini/ops/contracts/silu.h>
#include <mcr/mc_runtime.h>
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/packed_math.h"

namespace {
using Packed = PackedMath<contracts::Silu, false>;
}
INFINIOPS_IMPLEMENTATION(CANDIDATE, Packed)

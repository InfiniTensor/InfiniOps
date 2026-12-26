#include <infini/ops/contracts/mul.h>
#include <mcr/mc_runtime.h>
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/packed_math.h"
#include "../../../mul/context.h"

namespace {
using PackedMul = metax::CheckedMul<PackedMath<contracts::Mul, true>>;
} // namespace

INFINIOPS_IMPLEMENTATION(CANDIDATE, PackedMul)

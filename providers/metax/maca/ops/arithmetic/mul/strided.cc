#include <mcr/mc_runtime.h>
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/mul.h"
#include "../../../mul/context.h"

namespace {
using StridedMul = metax::CheckedMul<Native>;
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, StridedMul)

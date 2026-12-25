#include <cuda_runtime.h>
#include <infini/ops/contracts/index_pairs.h>
#include "../../../../../common/gpu/paired.h"

namespace {
using Native = Pairs<contracts::IndexPairs, false>;
}
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)

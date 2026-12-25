#include <cuda_runtime.h>
#include <infini/ops/contracts/index_put_pairs.h>
#include "../../../../../common/gpu/paired.h"

namespace {
using Native = Pairs<contracts::IndexPutPairs, true>;
}
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)

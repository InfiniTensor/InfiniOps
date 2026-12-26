#include <infini/ops/contracts/gelu.h>
#include "../gelu_dense.h"

namespace {
using Impl = DenseGelu<contracts::Gelu, false>;
}
INFINIOPS_IMPLEMENTATION(VARIANT, Impl)

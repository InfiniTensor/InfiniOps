#include <infini/ops/contracts/gelu_backward.h>
#include "../gelu_dense.h"

namespace {
using Impl = DenseGelu<contracts::GeluBackward, true>;
}
INFINIOPS_IMPLEMENTATION(VARIANT, Impl)

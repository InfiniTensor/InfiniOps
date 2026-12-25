#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/conv2d.h>
#include "../direct_convolution.h"

namespace {
using Native = infini::ops::ascend::spatial::DirectConvolution<infini::ops::contracts::Conv2d>;
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)

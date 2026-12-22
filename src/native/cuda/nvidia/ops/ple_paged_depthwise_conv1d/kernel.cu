#include "native/cuda/nvidia/ops/ple_paged_depthwise_conv1d/kernel.h"
namespace infini::ops {
template class Operator<PlePagedDepthwiseConv1d, Device::Type::kNvidia>;
}  // namespace infini::ops

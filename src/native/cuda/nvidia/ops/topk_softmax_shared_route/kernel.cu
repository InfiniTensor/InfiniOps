#include "native/cuda/nvidia/ops/topk_softmax_shared_route/kernel.h"
namespace infini::ops {
template class Operator<TopkSoftmaxSharedRoute, Device::Type::kNvidia>;
}  // namespace infini::ops

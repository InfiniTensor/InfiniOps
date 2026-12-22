#include "native/cuda/nvidia/ops/moe_append_shared_route/kernel.h"
namespace infini::ops {
template class Operator<MoeAppendSharedRoute, Device::Type::kNvidia>;
}  // namespace infini::ops

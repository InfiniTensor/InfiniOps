#include "native/cuda/nvidia/ops/hc_combine_weighted/kernel.h"
namespace infini::ops {
template class Operator<HcCombineWeighted, Device::Type::kNvidia>;
}  // namespace infini::ops

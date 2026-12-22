#include "native/cuda/nvidia/ops/hc_combine_weighted_rms_norm/kernel.h"
namespace infini::ops {
template class Operator<HcCombineWeightedRmsNorm, Device::Type::kNvidia>;
}  // namespace infini::ops

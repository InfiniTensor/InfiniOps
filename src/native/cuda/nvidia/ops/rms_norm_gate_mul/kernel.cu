#include "native/cuda/nvidia/ops/rms_norm_gate_mul/kernel.h"
namespace infini::ops {
template class Operator<RmsNormGateMul, Device::Type::kNvidia>;
}  // namespace infini::ops

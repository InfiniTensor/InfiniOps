#include "native/cuda/nvidia/ops/hc_up_gate/kernel.h"
namespace infini::ops {
template class Operator<HcUpGate, Device::Type::kNvidia>;
}  // namespace infini::ops

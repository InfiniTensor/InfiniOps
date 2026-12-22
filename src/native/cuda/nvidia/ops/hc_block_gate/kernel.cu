#include "native/cuda/nvidia/ops/hc_block_gate/kernel.h"
namespace infini::ops {
template class Operator<HcBlockGate, Device::Type::kNvidia>;
}  // namespace infini::ops

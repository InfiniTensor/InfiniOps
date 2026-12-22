#include "native/cuda/nvidia/ops/moe_decode_dense/kernel.h"
namespace infini::ops {
template class Operator<MoeDecodeDense, Device::Type::kNvidia>;
}  // namespace infini::ops

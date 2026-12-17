#include "native/cuda/nvidia/ops/grouped_rms_norm/kernel.h"
// Explicit instantiation for NVIDIA backend.
// The CMake glob picks up this .cu file automatically.
namespace infini::ops {

template class Operator<GroupedRmsNorm, Device::Type::kNvidia>;

}  // namespace infini::ops

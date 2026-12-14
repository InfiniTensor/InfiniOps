#include "native/cuda/nvidia/ops/ple_history_update/kernel.h"
namespace infini::ops {
template class Operator<PleHistoryUpdate, Device::Type::kNvidia>;
}  // namespace infini::ops

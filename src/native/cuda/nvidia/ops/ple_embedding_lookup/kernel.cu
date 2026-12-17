#include "native/cuda/nvidia/ops/ple_embedding_lookup/kernel.h"
namespace infini::ops {
template class Operator<PleEmbeddingLookup, Device::Type::kNvidia>;
}  // namespace infini::ops

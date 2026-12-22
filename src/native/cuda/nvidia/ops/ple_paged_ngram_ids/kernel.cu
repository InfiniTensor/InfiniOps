#include "native/cuda/nvidia/ops/ple_paged_ngram_ids/kernel.h"
namespace infini::ops {
template class Operator<PlePagedNgramIds, Device::Type::kNvidia>;
}  // namespace infini::ops

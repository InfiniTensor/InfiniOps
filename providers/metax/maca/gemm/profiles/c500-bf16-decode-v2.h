#pragma once
#include "c500-bf16-decode-v1.h"

// Reuse the same projections and library gates. V2 adds qualified decode rows.
namespace infini::ops::metax::gemm_graph {
inline constexpr std::size_t max_decode_rows = 4;
}

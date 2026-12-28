#pragma once
#include <cstdint>

namespace infini::ops::cuda_sampling {

// Contiguous FP32 logits with row maxima subtracted before temperature scaling.
// One partial sum per tile, then one block per row selects a tile and token.
constexpr int kDrawTile = 1024;
const char* draw_unfiltered(void* stream, const float* logits,
                            const float* params, int batch, int vocab,
                            float* sums, int64_t* ids, float* report);

// Compute pre-filter scores and behavior logprobs without materializing a
// vocabulary-sized probability matrix.
const char* score_filtered(void* stream, const float* logits,
                           const float* sorted, const int64_t* order,
                           const int64_t* ids, const float* total,
                           const int64_t* count, int batch, int vocab,
                           int candidates, float* sums, float* report,
                           int32_t* top);
}  // namespace infini::ops::cuda_sampling

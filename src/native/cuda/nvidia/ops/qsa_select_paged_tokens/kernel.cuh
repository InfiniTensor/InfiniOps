#pragma once

#include <cuda_bf16.h>

#include "native/cuda/ops/qsa_select_paged_tokens/kernel.cuh"

namespace infini::ops::qsa_index {

using B = __nv_bfloat16;

__global__ void prepare(const B* proj, const B* weight, const int64_t* pos,
                        int pitch, const int64_t* slots, B* cache, int n,
                        float eps, float theta);

__global__ void score_keys(const B* proj, const B* weight, const int64_t* pos,
                           int pitch, Pages pages, const B* cache,
                           float* scores, int width, float eps, float theta);

__global__ void choose(Pages pages, const float* scores, int width, int* ids);

__global__ void select_logical(const B* q, const B* cache, const int* table,
                               const int* req, const int* positions,
                               const int* lengths, int batch, int stride,
                               int pages, int page, int width, int warps,
                               int* out);

}  // namespace infini::ops::qsa_index

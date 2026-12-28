#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// HCU shifted mHC, 4 streams of width 5120. Functions return null on success
// or a thread-local error. One plan per immutable weight pair and rank stream.
// Both weights are FP32 [24, 20480] and must outlive the plan.
const char* infiniops_hcu_mhc_create(void** plan, int device, void* stream,
                                     const void* attention, const void* ffn);
void infiniops_hcu_mhc_destroy(void* plan);

// BF16 streams [M,4,5120]. Scale [3] and bias [24] are FP32. The intermediate
// is planar FP32: [M,4] pre followed by [M,4] post and [M,4,4] comb.
const char* infiniops_hcu_mhc_project(void* plan, int rows, const void* streams,
                                      const void* scale, const void* bias,
                                      float rms_eps, float hc_eps, int iters,
                                      void* intermediate);

// Consume the planar intermediate, BF16 branch [M,5120] and norm [5120].
// Write updated BF16 streams, interleaved FP32 [M,24] coefficients for the
// next sublayer, and BF16 normalized [M,5120] using the preceding pre gates.
const char* infiniops_hcu_mhc_boundary(void* plan, int rows,
                                       const void* streams, const void* branch,
                                       const void* intermediate,
                                       const void* scale, const void* bias,
                                       const void* norm, float rms_eps,
                                       float hc_eps, int iters, void* updated,
                                       void* next, void* normalized);

#ifdef __cplusplus
}
#endif

// Adapted from InfiniTensor/InfiniOps 4d32ac426fa190d467584be3139753c43ff393dd.
#ifndef INFINI_OPS_CUDA_OPS_CLOVER_COMMON_CUH_
#define INFINI_OPS_CUDA_OPS_CLOVER_COMMON_CUH_

#include <cmath>

namespace infini::ops {

// The Clover kernels' exponential, shared by the coreset, the local-memory
// and both tensor-core implementations.
//
// The Triton reference lowers `tl.exp()` to the `ex2.approx.f32` instruction
// of the GPU, and `exp2f()` compiles to that same instruction. This is
// therefore the same operation as the reference's, which keeps the softmax
// weights and the gate within an ulp of it; a correctly rounded `expf()`
// would be a different function. Keep the expression and the constant as
// they are.
__device__ __forceinline__ float FastExp(float x) {
  return exp2f(x * 1.4426950408889634f);
}

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_OPS_CLOVER_COMMON_CUH_

#pragma once
#include <mcr/mc_runtime.h>
#include <cmath>
template<bool IsLog> __global__ void unary_math_kernel(const float *input,float *out,std::size_t n){
 for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x)
  out[i]=IsLog?logf(input[i]):expf(input[i]);
}

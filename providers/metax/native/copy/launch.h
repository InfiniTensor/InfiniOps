#pragma once
#include "execution.h"
#include "native/cuda/ops/copy/kernel.cuh"

namespace infini::ops::metax {
template<class Storage,int Block,class Stream>
void launch_copy(const CopyGeometry &g,dim3 grid,dim3 block,Stream stream,
                 const Tensor &input,const Tensor &out) {
  CopyKernel<Storage,Block><<<grid,block,0,stream>>>(
      static_cast<Storage *>(const_cast<void *>(out.data())),
      static_cast<const Storage *>(input.data()),g.out_shape,g.input_shape,
      g.out_strides,g.input_strides,g.elements,g.rank,g.out_contiguous,g.input_contiguous);
}
} // namespace infini::ops::metax

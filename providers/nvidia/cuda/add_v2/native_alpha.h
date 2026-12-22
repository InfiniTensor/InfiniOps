#pragma once

#include "../../../common/cuda_style/add/submission.h"
#include <type_traits>

namespace infini::ops::nvidia {
struct NativeAlphaAddPolicy;
template<Device::Type device,class Storage>
__global__ void native_alpha_add(Storage *out,const Storage *input,const Storage *other,
    const std::size_t *shape,const std::size_t *input_shape,const std::size_t *other_shape,
    const std::ptrdiff_t *out_strides,const std::ptrdiff_t *input_strides,
    const std::ptrdiff_t *other_strides,std::size_t count,std::size_t rank,
    bool out_contiguous,bool input_contiguous,bool other_contiguous,double alpha);

// A separate provider: the frozen AddOp and its checksums remain unchanged.
struct NativeAlphaAddPolicy : cuda_style::AddKernelPolicy {
  template<Device::Type device,class Storage>
  __device__ static Storage apply(Storage input,Storage other,double alpha) {
    if constexpr (std::is_same_v<Storage,float>)
      return __fmaf_rn(static_cast<float>(alpha),other,input);
    else
      return AddOp<device>{alpha}(input,other);
  }
  template<Device::Type device,class Storage,int BlockSize,class Stream,class... Args>
  static void launch(dim3 grid,dim3 block,Stream stream,Storage *out,
                     const Storage *input,const Storage *other,Args... args) {
    // No restrict: the public AddV2 contract admits exact nonbroadcast aliases.
    native_alpha_add<device,Storage><<<grid,block,0,stream>>>(out,input,other,args...);
  }
};
template<Device::Type device,class Storage>
__global__ void native_alpha_add(Storage *out,const Storage *input,const Storage *other,
    const std::size_t *shape,const std::size_t *input_shape,const std::size_t *other_shape,
    const std::ptrdiff_t *out_strides,const std::ptrdiff_t *input_strides,
    const std::ptrdiff_t *other_strides,std::size_t count,std::size_t rank,
    bool out_contiguous,bool input_contiguous,bool other_contiguous,double alpha) {
  const auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=count) return;
  const auto o=out_contiguous?i:IndexToOffset(i,rank,shape,out_strides);
  const auto a=input_contiguous?i:IndexToOffset(i,rank,input_shape,input_strides);
  const auto b=other_contiguous?i:IndexToOffset(i,rank,other_shape,other_strides);
  out[o]=NativeAlphaAddPolicy::template apply<device>(input[a],other[b],alpha);
}
} // namespace infini::ops::nvidia

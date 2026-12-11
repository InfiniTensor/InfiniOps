#pragma once
#include "dispatcher.h"
#include "common/generic_utils.h"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/runtime_utils.h"
#include "launch.h"
#include <algorithm>

namespace infini::ops::metax {
class FrozenCopySubmission {
  using Backend=Runtime<Device::Type::kMetax>;
public:
  FrozenCopySubmission(const Tensor &out,const Tensor::Strides &input_strides,bool contiguous)
      : execution_(out,input_strides,contiguous,"CudaCopy metadata copy failed") {}
  void run(Backend::Stream stream,const Tensor &input,const Tensor &out) const {
    const auto &g=execution_.geometry();
    if(!g.elements || (input.data()==out.data() && input.shape()==out.shape() && input.strides()==out.strides()))return;
    const dim3 block(std::min(static_cast<Tensor::Size>(block_size_),g.elements));
    const dim3 grid(utils::CeilDiv(g.elements,block.x));
    DispatchFunc<AllTypes,List<128,256,512,1024>>(
        {static_cast<int64_t>(g.dtype),block_size_},[&](auto tag){
          using Storage=TypeMapType<Device::Type::kMetax,ListGet<0>(tag)>;
          constexpr int size=ListGet<1>(tag);
          launch_copy<Storage,size>(g,grid,block,stream,input,out);
        },"CudaCopy::operator()");
  }
private:
  const int block_size_=std::min(RuntimeUtils<Device::Type::kMetax>::GetOptimalBlockSize(),1024);
  CopyExecution<Backend,true> execution_;
};
} // namespace infini::ops::metax

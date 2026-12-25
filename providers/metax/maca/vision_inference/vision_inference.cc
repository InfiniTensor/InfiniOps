#include <infini/ops/contracts/batch_norm_inference.h>
#include <infini/ops/contracts/max_pool2d.h>
#include <infini/ops/contracts/avg_pool2d.h>
#include <mcr/mc_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
constexpr auto device=Device::Type::kMetax;
template<class T> const T* read(const Tensor &t){return static_cast<const T*>(t.data());}
template<class T> T* write(const Tensor &t){return static_cast<T*>(const_cast<void*>(t.data()));}
template<class T> const T* optional_read(const std::optional<Tensor> &t){return t?read<T>(*t):nullptr;}

__global__ void batch_norm(const float*x,const float*mean,const float*var,const float*scale,const float*bias,
                           float*y,std::size_t count,int channels,int spatial,float eps){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=std::size_t(gridDim.x)*blockDim.x){
    const int c=(i/spatial)%channels;
    float v=(x[i]-mean[c])/sqrtf(var[c]+eps);
    if(scale)v*=scale[c];if(bias)v+=bias[c];y[i]=v;
  }
}
__global__ void max_pool(const float*x,float*y,int64_t*indices,int n,int channels,int h,int w,int oh,int ow,
                         int kh,int kw,int sh,int sw,int ph,int pw,int dh,int dw){
  const std::size_t count=std::size_t(n)*channels*oh*ow;
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=std::size_t(gridDim.x)*blockDim.x){
    const int col=i%ow,row=(i/ow)%oh;const std::size_t plane=i/(std::size_t(oh)*ow);
    float best=-INFINITY;int64_t best_index=-1;
    for(int a=0;a<kh;a++)for(int b=0;b<kw;b++){
      int64_t iy=int64_t(row)*sh-ph+int64_t(a)*dh,ix=int64_t(col)*sw-pw+int64_t(b)*dw;
      if(iy>=0&&iy<h&&ix>=0&&ix<w){float v=x[plane*std::size_t(h)*w+iy*w+ix];
        if(isnan(v)||(!isnan(best)&&v>best)||best_index<0){best=v;best_index=int64_t(iy)*w+ix;}}
    }
    y[i]=best;if(indices)indices[i]=best_index;
  }
}
__global__ void global_avg(const float*x,float*y,int channels,int spatial){
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<channels;i+=blockDim.x*gridDim.x){
    float sum=0;for(int j=0;j<spatial;j++)sum+=x[std::size_t(i)*spatial+j];y[i]=sum/spatial;
  }
}
bool eligible(const Context &c,std::initializer_list<const Tensor*> tensors){
  int ordinal=-1;if(!c.stream||c.device.type()!=device||mcGetDevice(&ordinal)!=mcSuccess||ordinal!=c.device.index())return false;
  for(const auto*t:tensors)if(t->device()!=c.device||t->dtype()!=DataType::kFloat32||!t->IsContiguous()||t->numel()>std::numeric_limits<int>::max())return false;
  return true;
}
unsigned blocks(std::size_t n){return static_cast<unsigned>(std::min<std::size_t>(65535,1+(n-1)/256));}
void check(){auto s=mcPeekAtLastError();if(s!=mcSuccess)throw std::runtime_error(mcGetErrorString(s));}
class BatchNorm final:public sdk::Implementation<contracts::BatchNormInference>{
  void execute(const Context&c,const contracts::BatchNormInference::Args&a,const contracts::BatchNormInference::Attrs&v) override {
    if(!a.out.numel())return;int channels=a.input.size(1),spatial=a.input.size(2)*a.input.size(3);
    batch_norm<<<blocks(a.out.numel()),256,0,static_cast<mcStream_t>(c.stream)>>>(read<float>(a.input),read<float>(a.mean),read<float>(a.variance),optional_read<float>(a.scale),optional_read<float>(a.bias),write<float>(a.out),a.out.numel(),channels,spatial,float(v.epsilon));check();
  }
};
class MaxPool final:public sdk::Implementation<contracts::MaxPool2d>{
  void execute(const Context&c,const contracts::MaxPool2d::Args&a,const contracts::MaxPool2d::Attrs&v) override {
    if(!a.out.numel())return;int sh=v.stride.empty()?v.kernel[0]:v.stride[0],sw=v.stride.empty()?v.kernel[1]:v.stride[1];
    max_pool<<<blocks(a.out.numel()),256,0,static_cast<mcStream_t>(c.stream)>>>(read<float>(a.input),write<float>(a.out),a.indices?write<int64_t>(*a.indices):nullptr,a.input.size(0),a.input.size(1),a.input.size(2),a.input.size(3),a.out.size(2),a.out.size(3),v.kernel[0],v.kernel[1],sh,sw,v.padding[0],v.padding[1],v.dilation[0],v.dilation[1]);check();
  }
};
class AvgPool final:public sdk::Implementation<contracts::AvgPool2d>{
  void execute(const Context&c,const contracts::AvgPool2d::Args&a,const contracts::AvgPool2d::Attrs&) override {
    int count=a.input.size(0)*a.input.size(1),spatial=a.input.size(2)*a.input.size(3);if(!count)return;
    global_avg<<<blocks(count),256,0,static_cast<mcStream_t>(c.stream)>>>(read<float>(a.input),write<float>(a.out),count,spatial);check();
  }
};
template<class C,class E,class P>void add(sdk::Registry&r,const char*name,E eligible_fn,P prepare){auto id=std::string(name)+':'+C::hash;r.add<C>({id,C::hash,eligible_fn,prepare,device});r.set_default<C>(device,id);}
struct metax_maca_vision_inference final {
  static void publish(sdk::Registry&r);
};

void metax_maca_vision_inference::publish(sdk::Registry&r) {
 auto no=[](){return Support::No("MetaX vision requires supported contiguous FP32 NCHW tensors on the active stream");};
 add<contracts::BatchNormInference>(r,"metax.maca.batch_norm_inference",[=](const Context&c,const auto&a,const auto&){
   return a.input.ndim()==4&&eligible(c,{&a.input,&a.mean,&a.variance,&a.out})&&(!a.scale||eligible(c,{&*a.scale}))&&(!a.bias||eligible(c,{&*a.bias}))?Support::Yes():no();},
   [](const Context&,const auto&,const auto&){return std::make_unique<BatchNorm>();});
 add<contracts::MaxPool2d>(r,"metax.maca.max_pool2d",[=](const Context&c,const auto&a,const auto&){
   bool index_ok=!a.indices||(a.indices->device()==c.device&&a.indices->dtype()==DataType::kInt64&&a.indices->IsContiguous());
   return a.input.ndim()==4&&eligible(c,{&a.input,&a.out})&&index_ok?Support::Yes():no();},
   [](const Context&,const auto&,const auto&){return std::make_unique<MaxPool>();});
 add<contracts::AvgPool2d>(r,"metax.maca.global_avg_pool2d",[=](const Context&c,const auto&a,const auto&v){
   return a.input.ndim()==4&&eligible(c,{&a.input,&a.out})&&a.input.size(2)>0&&a.input.size(3)>0&&a.out.size(2)==1&&a.out.size(3)==1&&v.kernel.size()==2&&v.kernel[0]==a.input.size(2)&&v.kernel[1]==a.input.size(3)&&v.padding.size()==2&&v.padding[0]==0&&v.padding[1]==0&&!v.ceil_mode&&!v.divisor_override?Support::Yes():no();},
   [](const Context&,const auto&,const auto&){return std::make_unique<AvgPool>();});
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_vision_inference)

#include <infini/ops/contracts/batch_norm_inference.h>
#include <infini/ops/contracts/max_pool2d.h>
#include <infini/ops/contracts/avg_pool2d.h>
#include <cuda_runtime.h>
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
constexpr auto device=Device::Type::kHygon;
template<class T> const T* read(const Tensor &t){return static_cast<const T*>(t.data());}
template<class T> T* write(const Tensor &t){return static_cast<T*>(const_cast<void*>(t.data()));}
template<class T> const T* optional_read(const std::optional<Tensor> &t){return t?read<T>(*t):nullptr;}

// Each block stays in one NCHW plane. Reuse running statistics across
// four adjacent pixels without folding the divide into the affine map.
struct alignas(16) Pixels { float value[4]; };

__global__ void batch_norm_planes(const float *x, const float *mean, const float *var,
                                  const float *scale, const float *bias, float *y, float eps) {
  // The scalar path rounds the optional scale before adding the bias.
#pragma clang fp contract(off)
  const unsigned c = blockIdx.y;
  const unsigned plane = blockIdx.z * gridDim.y + c;
  const unsigned i = ((plane * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  Pixels p;
  __builtin_memcpy(&p, __builtin_assume_aligned(x + i, alignof(Pixels)), sizeof(p));
  const float mu = mean[c], weight = scale[c], shift = bias[c];
  float denom = sqrtf(var[c] + eps);
  if (denom == 0.0f) denom = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    // The vector form can reverse NaN priority for a uniform mean.
    // Quiet signaling inputs while retaining their sign and payload.
    const float xj = p.value[j];
    const float centered = isnan(xj) ? __uint_as_float(__float_as_uint(xj) | 0x00400000u)
                                     : xj - mu;
    const float v = centered / denom;
    // Keep a NaN from the normalized input when the affine operand
    // is also a NaN, matching the scalar path's payload precedence.
    const float scaled = isnan(v) ? v : v * weight;
    p.value[j] = isnan(scaled) ? scaled : scaled + shift;
  }
  __builtin_memcpy(__builtin_assume_aligned(y + i, alignof(Pixels)), &p, sizeof(p));
}

__global__ void batch_norm(const float*x,const float*mean,const float*var,const float*scale,const float*bias,
                           float*y,std::size_t count,int channels,int spatial,float eps){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=std::size_t(gridDim.x)*blockDim.x){
    const int c=(i/spatial)%channels;
    float denom=sqrtf(var[c]+eps);
    if(denom==0.0f)denom=0.0f;
    float v=(x[i]-mean[c])/denom;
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
      if(iy>=0&&iy<h&&ix>=0&&ix<w){float v=x[plane*std::size_t(h)*w+std::size_t(iy)*w+std::size_t(ix)];
        if(isnan(v)||(!isnan(best)&&v>best)||best_index<0){best=v;best_index=int64_t(iy)*w+ix;}}
    }
    y[i]=best;if(indices)indices[i]=best_index;
  }
}
__global__ void global_avg(const float*x,float*y,int channels,int spatial){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<std::size_t(channels);i+=std::size_t(blockDim.x)*gridDim.x){
    float sum=0;for(std::size_t j=0;j<std::size_t(spatial);j++)sum+=x[i*spatial+j];y[i]=sum/spatial;
  }
}
bool eligible(const Context &c,std::initializer_list<const Tensor*> tensors){
  int ordinal=-1;if(!c.stream||c.device.type()!=device||cudaGetDevice(&ordinal)!=cudaSuccess||ordinal!=c.device.index())return false;
  for(const auto*t:tensors)if(t->device()!=c.device||t->dtype()!=DataType::kFloat32||!t->IsContiguous()||t->numel()>std::numeric_limits<int>::max())return false;
  return true;
}
bool shape4(const Tensor&t){
  if(t.ndim()!=4)return false;
  std::size_t p=1;
  for(int i=0;i<4;i++){
    auto d=t.size(i); if(d<0||d>16384||(i>0&&d==0))return false;
    if(d&&p>std::size_t(std::numeric_limits<int>::max())/std::size_t(d))return false;
    p*=std::size_t(d);
  }
  // Even when N is zero, products narrowed to int in execute must be safe.
  return std::size_t(t.size(2))*std::size_t(t.size(3))<=std::size_t(std::numeric_limits<int>::max()) && p==t.numel();
}
bool same(const Tensor&a,const Tensor&b){if(a.ndim()!=b.ndim())return false;for(int i=0;i<a.ndim();i++)if(a.size(i)!=b.size(i))return false;return true;}
bool channel_vector(const Tensor&t,int64_t n){return t.ndim()==1&&t.size(0)==n;}
unsigned blocks(std::size_t n){return static_cast<unsigned>(std::min<std::size_t>(65535,1+(n-1)/256));}
void check(){auto s=cudaPeekAtLastError();if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
class BatchNorm final:public sdk::Implementation<contracts::BatchNormInference>{
  void execute(const Context&c,const contracts::BatchNormInference::Args&a,const contracts::BatchNormInference::Attrs&v) override {
    if(!a.out.numel())return;int channels=a.input.size(1),spatial=a.input.size(2)*a.input.size(3);
    // shape4 bounds the element count by INT_MAX. Recheck storage on every
    // run because prepared plans permit new addresses and a different stream.
    constexpr unsigned threads = 256, tile = threads * 4;
    const auto addresses = reinterpret_cast<std::uintptr_t>(a.input.data()) |
                           reinterpret_cast<std::uintptr_t>(a.out.data());
    if (a.scale && a.bias && spatial % tile == 0 && addresses % alignof(Pixels) == 0) {
      const dim3 grid(spatial / tile, channels, a.input.size(0));
      batch_norm_planes<<<grid, threads, 0, static_cast<cudaStream_t>(c.stream)>>>(
          read<float>(a.input), read<float>(a.mean), read<float>(a.variance),
          read<float>(*a.scale), read<float>(*a.bias), write<float>(a.out), float(v.epsilon));
      check();
      return;
    }
    batch_norm<<<blocks(a.out.numel()),256,0,static_cast<cudaStream_t>(c.stream)>>>(read<float>(a.input),read<float>(a.mean),read<float>(a.variance),optional_read<float>(a.scale),optional_read<float>(a.bias),write<float>(a.out),a.out.numel(),channels,spatial,float(v.epsilon));check();
  }
};
class MaxPool final:public sdk::Implementation<contracts::MaxPool2d>{
  void execute(const Context&c,const contracts::MaxPool2d::Args&a,const contracts::MaxPool2d::Attrs&v) override {
    if(!a.out.numel())return;int sh=v.stride.empty()?v.kernel[0]:v.stride[0],sw=v.stride.empty()?v.kernel[1]:v.stride[1];
    max_pool<<<blocks(a.out.numel()),256,0,static_cast<cudaStream_t>(c.stream)>>>(read<float>(a.input),write<float>(a.out),a.indices?write<int64_t>(*a.indices):nullptr,a.input.size(0),a.input.size(1),a.input.size(2),a.input.size(3),a.out.size(2),a.out.size(3),v.kernel[0],v.kernel[1],sh,sw,v.padding[0],v.padding[1],v.dilation[0],v.dilation[1]);check();
  }
};
class AvgPool final:public sdk::Implementation<contracts::AvgPool2d>{
  void execute(const Context&c,const contracts::AvgPool2d::Args&a,const contracts::AvgPool2d::Attrs&) override {
    int count=a.input.size(0)*a.input.size(1),spatial=a.input.size(2)*a.input.size(3);if(!count)return;
    global_avg<<<blocks(count),256,0,static_cast<cudaStream_t>(c.stream)>>>(read<float>(a.input),write<float>(a.out),count,spatial);check();
  }
};
template<class C,class E,class P>void add(sdk::Registry&r,const char*name,E eligible_fn,P prepare){auto id=std::string(name)+':'+C::hash;r.add<C>({id,C::hash,eligible_fn,prepare,device});r.set_default<C>(device,id);}
struct hygon_dtk_vision_inference final {
  static void publish(sdk::Registry&r);
};

void hygon_dtk_vision_inference::publish(sdk::Registry&r) {
 auto no=[](){return Support::No("Hygon vision requires supported contiguous FP32 NCHW tensors on the active stream");};
 add<contracts::BatchNormInference>(r,"hygon.dtk.batch_norm_inference",[=](const Context&c,const auto&a,const auto&v){
   float e=float(v.epsilon);
   bool ok=shape4(a.input)&&shape4(a.out)&&same(a.input,a.out)&&eligible(c,{&a.input,&a.mean,&a.variance,&a.out})&&std::isfinite(v.epsilon)&&std::isfinite(e)&&(v.epsilon==0||e!=0);
   if(ok){auto n=a.input.size(1);ok=channel_vector(a.mean,n)&&channel_vector(a.variance,n)&&(!a.scale||(eligible(c,{&*a.scale})&&channel_vector(*a.scale,n)))&&(!a.bias||(eligible(c,{&*a.bias})&&channel_vector(*a.bias,n)));}
   return ok?Support::Yes():no();},
   [](const Context&,const auto&,const auto&){return std::make_unique<BatchNorm>();});
 add<contracts::MaxPool2d>(r,"hygon.dtk.max_pool2d",[=](const Context&c,const auto&a,const auto&v){
   bool ok=shape4(a.input)&&shape4(a.out)&&eligible(c,{&a.input,&a.out})&&v.kernel.size()==2&&v.stride.size()==2&&v.padding.size()==2&&v.dilation.size()==2;
   if(ok)ok=v.kernel[0]==3&&v.kernel[1]==3&&v.stride[0]==2&&v.stride[1]==2&&v.padding[0]==1&&v.padding[1]==1&&v.dilation[0]==1&&v.dilation[1]==1&&!v.ceil_mode&&a.out.size(0)==a.input.size(0)&&a.out.size(1)==a.input.size(1)&&a.out.size(2)==(a.input.size(2)+1)/2&&a.out.size(3)==(a.input.size(3)+1)/2;
   if(ok&&a.indices)ok=a.indices->device()==c.device&&a.indices->dtype()==DataType::kInt64&&a.indices->IsContiguous()&&same(*a.indices,a.out);
   return ok?Support::Yes():no();},
   [](const Context&,const auto&,const auto&){return std::make_unique<MaxPool>();});
 add<contracts::AvgPool2d>(r,"hygon.dtk.global_avg_pool2d",[=](const Context&c,const auto&a,const auto&v){
   bool ok=shape4(a.input)&&shape4(a.out)&&eligible(c,{&a.input,&a.out})&&v.kernel.size()==2&&v.padding.size()==2&&(v.stride.empty()||v.stride.size()==2);
   if(ok)ok=a.out.size(0)==a.input.size(0)&&a.out.size(1)==a.input.size(1)&&a.out.size(2)==1&&a.out.size(3)==1&&v.kernel[0]==a.input.size(2)&&v.kernel[1]==a.input.size(3)&&v.padding[0]==0&&v.padding[1]==0&&!v.ceil_mode&&!v.divisor_override&&(v.stride.empty()||(v.stride[0]>0&&v.stride[1]>0));
   return ok?Support::Yes():no();},
   [](const Context&,const auto&,const auto&){return std::make_unique<AvgPool>();});
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_vision_inference)

#include <infini/ops/contracts/ordered_rms_norm.h>
#include <infini/ops/contracts/ordered_rms_norm_backward.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdexcept>
#include <type_traits>
#include <string>
extern "C" int hipStreamGetDevice(void*, int*);
namespace {
using namespace infini::ops;
using F=contracts::OrderedRmsNorm;
using B=contracts::OrderedRmsNormBackward;
using BF=__nv_bfloat16;
constexpr auto device=Device::Type::kHygon;
__device__ float fp(BF x) { return __bfloat162float(x); }
// All elements of a row are staged cooperatively. One lane scans them
// in the exact increasing-index order of hygon.dtk.sum_axis.
template<int C,bool Grad>
__global__ void row_rms(const BF *x,const BF *w,const BF *g,BF *y,float *r,float eps) {
  __shared__ float terms[C];
  __shared__ float scale;
  const unsigned base=blockIdx.x*C;
  for (int k=threadIdx.x;k<C;k+=blockDim.x) {
    float a=fp(x[base+k]);
    if constexpr(Grad) terms[k]=(fp(g[base+k])*(1.0f+fp(w[k])))*a;
    else terms[k]=a*a;
  }
  __syncthreads();
  if (threadIdx.x==0) {
    float sum=0.f;
#pragma unroll 8
    for (int i=0;i<C;++i) sum+=terms[i];
    if constexpr(Grad) {
      float inv=r[blockIdx.x];
      scale=((sum*(-0.5f))*((inv*inv)*inv))/float(C);
    } else {
      scale=1.0f/sqrtf(sum*(1.0f/float(C))+eps);
      r[blockIdx.x]=scale;
    }
  }
  __syncthreads();
  for (int k=threadIdx.x;k<C;k+=blockDim.x) {
    float a=fp(x[base+k]), weight=1.0f+fp(w[k]);
    float z;
    if constexpr(Grad) z=(fp(g[base+k])*weight)*r[blockIdx.x]+scale*(a*2.f);
    else z=(a*scale)*weight;
    y[base+k]=__float2bfloat16_rn(z);
  }
}
template<int C>
__global__ void weight_grad(const BF* x,const BF* dy,const float* r,BF* dw,int n) {
  const int k=blockIdx.x*blockDim.x+threadIdx.x;
  if(k>=C)return;
  float sum=0.f;
#pragma unroll 8
  for(int i=0;i<n;++i)sum+=fp(dy[i*C+k])*(fp(x[i*C+k])*r[i]);
  dw[k]=__float2bfloat16_rn(sum);
}
inline BF* ptr(const Tensor &x){return static_cast<BF*>(const_cast<void*>(x.data()));}
inline void check(){auto e=cudaGetLastError(); if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class Op> struct Ordered final: sdk::Implementation<Op>{
 using A=typename Op::Args;using V=typename Op::Attrs;
 static Support accepts(const Context& c,const A&a,const V&){
   int dev=-1,owner=-1;
   if(c.device.type()!=device || cudaGetDevice(&dev)!=cudaSuccess || dev<0 ||
      unsigned(dev)!=c.device.index() || (c.stream && (hipStreamGetDevice(c.stream,&owner)||owner!=dev)))
      return Support::No("ordered RMS device/stream");
   if(a.x.size(0)>8192 || (a.x.size(1)!=2560 && a.x.size(1)!=256 && a.x.size(1)!=1152))
      return Support::No("ordered RMS dimensions");
   if constexpr(std::is_same_v<Op,F>) {
     if(a.skip || a.sum)return Support::No("non-residual only");
   } else if(a.dskip || a.dsum)return Support::No("non-residual only");
   bool dense=true;
   Op::visit_tensors(a,[&](const char*,const Tensor&t,const char*){dense=dense&&t.IsContiguous();});
   return dense ? Support::Yes() : Support::No("ordered RMS compact only");
 }
 bool capture_safe() const override {return false;}
 template<int C> void submit(const Context& c,const A&a,const V&v){
   auto stream=static_cast<cudaStream_t>(c.stream);
   auto r=static_cast<float*>(const_cast<void*>(a.r.data())); int n=a.x.size(0);
   if constexpr(std::is_same_v<Op,F>) {
     row_rms<C,false><<<n,256,0,stream>>>(ptr(a.x),ptr(a.w),nullptr,ptr(a.y),r,v.eps);check();
   } else {
     row_rms<C,true><<<n,256,0,stream>>>(ptr(a.x),ptr(a.w),ptr(a.dy),ptr(a.dx),r,0.f);check();
     if(a.dw) {weight_grad<C><<<(C+63)/64,64,0,stream>>>(ptr(a.x),ptr(a.dy),r,ptr(*a.dw),n);check();}
   }
 }
 void execute(const Context& c,const A&a,const V&v) override {
   switch(a.x.size(1)){
     case 256:submit<256>(c,a,v);break;
     case 1152:submit<1152>(c,a,v);break;
     case 2560:submit<2560>(c,a,v);break;
     default:throw std::invalid_argument("unsupported RMS width");
   }
 }
};
template<class C>void add(sdk::Registry&r){
 auto id=std::string("hygon.dtk.ordered.")+C::key;
 r.add<C>({id,C::hash,Ordered<C>::accepts,
  [](const Context&,const typename C::Args&,const typename C::Attrs&){return std::make_unique<Ordered<C>>();},device});
 r.set_default<C>(device,id);
}
struct HygonOrderedRms final{static void publish(sdk::Registry&);};
void HygonOrderedRms::publish(sdk::Registry&r){
 add<contracts::OrderedRmsNorm>(r);
 add<contracts::OrderedRmsNormBackward>(r);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, HygonOrderedRms)

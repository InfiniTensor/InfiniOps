
#include <infini/ops/contracts/softmax_backward.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
namespace {
using namespace infini::ops;
using Contract=contracts::SoftmaxBackward;
constexpr auto device=Device::Type::kHygon;
template<class T> __device__ float f32(T x) { return static_cast<float>(x); }
template<> __device__ float f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
template<class T> __device__ T cv(float x) { return static_cast<T>(x); }
template<> __device__ __nv_bfloat16 cv<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }
template<class T>
__global__ void row_kernel(const T* grad,const T* y,T* out,std::size_t width,std::size_t first,std::size_t rows){
 __shared__ float sums[256];
 auto row=first+blockIdx.x;
 if(row>=rows)return;
 auto base=row*width;
 float sum=0;
 for(std::size_t j=threadIdx.x;j<width;j+=blockDim.x)sum+=f32(grad[base+j])*f32(y[base+j]);
 sums[threadIdx.x]=sum;__syncthreads();
 for(unsigned step=128;step;step>>=1){if(threadIdx.x<step)sums[threadIdx.x]+=sums[threadIdx.x+step];__syncthreads();}
 for(std::size_t j=threadIdx.x;j<width;j+=blockDim.x)out[base+j]=cv<T>(f32(y[base+j])*(f32(grad[base+j])-sums[0]));
}
Support supports(const Context& c,const Contract::Args& a,const Contract::Attrs& v){
 auto &x=a.output;auto rank=static_cast<std::int64_t>(x.ndim());auto axis=v.dim<0?v.dim+rank:v.dim;
 auto t=x.dtype();
 if(c.device.type()!=device||!c.stream||rank<=0||axis!=rank-1||(t!=DataType::kFloat32&&t!=DataType::kBFloat16))
  return Support::No("DTK softmax backward requires FP32/BF16 contiguous last axis and active stream");
 for(auto *z:{&a.grad_output,&a.output,&a.grad_input})
  if(z->device()!=c.device||z->dtype()!=t||z->shape()!=x.shape()||!z->IsContiguous())
   return Support::No("DTK softmax backward tensor mismatch");
 std::size_t n=x.numel(),unit=t==DataType::kFloat32?4:2;
 if(n>std::numeric_limits<std::size_t>::max()/unit)return Support::No("DTK softmax backward size overflow");
 auto bytes=n*unit;
 auto valid=[&](const Tensor &z){auto p=reinterpret_cast<std::uintptr_t>(z.data());return !bytes||(p&&p<=std::numeric_limits<std::uintptr_t>::max()-bytes);};
 if(!valid(a.grad_output)||!valid(a.output)||!valid(a.grad_input))return Support::No("DTK softmax backward invalid storage span");
 auto o=reinterpret_cast<std::uintptr_t>(a.grad_input.data());
 for(auto *z:{&a.grad_output,&a.output}){auto p=reinterpret_cast<std::uintptr_t>(z->data());if(bytes&&o<p+bytes&&p<o+bytes)return Support::No("DTK softmax backward overlapping output");}
 int current=-1;if(cudaGetDevice(&current)!=cudaSuccess||current!=c.device.index())return Support::No("DTK softmax backward wrong device");
 return Support::Yes();
}
class Plan final:public sdk::Implementation<Contract>{
 public:explicit Plan(const Contract::Args&a):width_(a.output.size(a.output.ndim()-1)),rows_(width_?a.output.numel()/width_:0),dtype_(a.output.dtype()){}
 void execute(const Context& c,const Contract::Args&a,const Contract::Attrs&) override{
  constexpr std::size_t cap=65535;
  for(std::size_t first=0;first<rows_;){auto blocks=static_cast<unsigned>(rows_-first<cap?rows_-first:cap);auto s=static_cast<cudaStream_t>(c.stream);
   if(dtype_==DataType::kFloat32)row_kernel<<<blocks,256,0,s>>>(static_cast<const float*>(a.grad_output.data()),static_cast<const float*>(a.output.data()),static_cast<float*>(const_cast<void*>(a.grad_input.data())),width_,first,rows_);
   else row_kernel<<<blocks,256,0,s>>>(static_cast<const __nv_bfloat16*>(a.grad_output.data()),static_cast<const __nv_bfloat16*>(a.output.data()),static_cast<__nv_bfloat16*>(const_cast<void*>(a.grad_input.data())),width_,first,rows_);
   auto error=cudaGetLastError();if(error!=cudaSuccess)throw std::runtime_error(std::string("DTK softmax backward launch: ")+cudaGetErrorString(error));first+=blocks;
  }
 }
 private:std::size_t width_,rows_;DataType dtype_;
};
struct hygon_dtk_softmax_backward final {
  static void publish(sdk::Registry&r);
};

void hygon_dtk_softmax_backward::publish(sdk::Registry&r) {const auto id=std::string("hygon.dtk.softmax_backward:")+Contract::hash;
 r.add<Contract>({id,Contract::hash,supports,[](const Context&,const Contract::Args&a,const Contract::Attrs&){return std::make_unique<Plan>(a);},device});r.set_default<Contract>(device,id);}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_softmax_backward)

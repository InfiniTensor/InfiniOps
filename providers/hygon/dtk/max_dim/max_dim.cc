#include <infini/ops/contracts/max_dim.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
namespace {
using namespace infini::ops;
using Contract=contracts::MaxDim;
constexpr auto device=Device::Type::kHygon;
// First NaN wins, otherwise first maximal value, including negative infinity.
__global__ void reduce_rows(const float *input,float *values,std::int64_t *indices,
                            std::int64_t rows,std::int64_t width) {
 __shared__ float best_values[256]; __shared__ std::int64_t best_indices[256];
 for(std::int64_t row=blockIdx.x;row<rows;row+=gridDim.x) {
  const int tid=threadIdx.x; float best=-INFINITY; std::int64_t pos=INT64_MAX;
  for(std::int64_t col=tid;col<width;col+=blockDim.x) {
   const float v=input[row*width+col];
   if((isnan(v)&&(!isnan(best)||col<pos))||(!isnan(best)&&(v>best||(v==best&&col<pos)))){best=v;pos=col;}
  }
  best_values[tid]=best;best_indices[tid]=pos;__syncthreads();
  for(int stride=128;stride;stride/=2) {
   if(tid<stride){const float v=best_values[tid+stride];const auto j=best_indices[tid+stride];
    if((isnan(v)&&(!isnan(best_values[tid])||j<best_indices[tid]))||
       (!isnan(best_values[tid])&&(v>best_values[tid]||(v==best_values[tid]&&j<best_indices[tid])))){
      best_values[tid]=v;best_indices[tid]=j;}}
   __syncthreads();
  }
  if(!tid){indices[row]=best_indices[0];values[row]=input[row*width+best_indices[0]];}
  __syncthreads();
 }
}
class Plan final:public sdk::Implementation<Contract>{
 public:void execute(const Context &ctx,const Contract::Args &a,const Contract::Attrs &) override {
  const auto width=a.input.size(-1),rows=a.input.numel()/width;if(!rows)return;
  const auto blocks=static_cast<unsigned>(std::min<std::size_t>(rows,65535));
  reduce_rows<<<blocks,256,0,static_cast<cudaStream_t>(ctx.stream)>>>(
      static_cast<const float*>(a.input.data()),static_cast<float*>(const_cast<void*>(a.values.data())),
      static_cast<std::int64_t*>(const_cast<void*>(a.indices.data())),rows,width);
  auto status=cudaPeekAtLastError();if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
 }
};
struct hygon_dtk_max_dim final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_max_dim::publish(sdk::Registry &registry) {
 const auto id=std::string("hygon.dtk.max_dim:")+Contract::hash;
 registry.add<Contract>({id,Contract::hash,
 [](const Context &ctx,const Contract::Args &a,const Contract::Attrs &attrs){
  int current=-1;const auto rank=static_cast<std::int64_t>(a.input.ndim());
  if(ctx.device.type()!=device||a.input.device()!=ctx.device||a.values.device()!=ctx.device||
     a.indices.device()!=ctx.device||a.input.dtype()!=DataType::kFloat32||!rank||
     (attrs.dim!=-1&&attrs.dim!=rank-1)||!a.input.IsContiguous()||!a.values.IsContiguous()||
     !a.indices.IsContiguous()||!ctx.stream||cudaGetDevice(&current)!=cudaSuccess||
     current!=ctx.device.index()||!a.input.size(-1)||
     a.input.size(-1)>std::numeric_limits<int>::max()||
     a.input.numel()/a.input.size(-1)>std::numeric_limits<int>::max())
   return Support::No("Hygon MaxDim requires contiguous FP32 last-axis reduction on an active device and stream");
  return Support::Yes();},
 [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},device});
 registry.set_default<Contract>(device,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_max_dim)

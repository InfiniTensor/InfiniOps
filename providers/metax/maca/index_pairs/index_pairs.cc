#include <infini/ops/contracts/index_pairs.h>
#include "index_bounds.h"
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <algorithm>
#include <cstdint>
#include <limits>
namespace {
using namespace infini::ops;using Contract=contracts::IndexPairs;constexpr auto device=Device::Type::kMetax;
void check(mcError_t s){if(s!=mcSuccess)throw std::runtime_error(mcGetErrorString(s));}
__global__ void kernel(const std::uint32_t *src,const std::int64_t *rows,const std::int64_t *cols,std::uint32_t *out,std::size_t n,std::int64_t height,std::int64_t width,int *bad){
 for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){auto r=rows[i],c=cols[i];
  if(!normalize_index_pair(r,c,height,width)){atomicExch(bad,1);continue;}
  out[i]=src[std::size_t(r)*std::size_t(width)+std::size_t(c)];}
}
class Plan final:public sdk::Implementation<Contract>{public:bool capture_safe()const override{return false;}
 void execute(const Context &ctx,const Contract::Args &a,const Contract::Attrs &)override{
  const auto n=a.out.numel();if(!n)return;auto stream=static_cast<mcStream_t>(ctx.stream);int *status=nullptr;int host=0;check(mcMalloc(reinterpret_cast<void**>(&status),sizeof(int)));
  try{check(mcMemsetAsync(status,0,sizeof(int),stream));auto blocks=unsigned(std::min<std::size_t>(1+(n-1)/256,65535));
   kernel<<<blocks,256,0,stream>>>(static_cast<const std::uint32_t*>(a.input.data()),static_cast<const std::int64_t*>(a.rows.data()),static_cast<const std::int64_t*>(a.columns.data()),static_cast<std::uint32_t*>(const_cast<void*>(a.out.data())),n,a.input.size(0),a.input.size(1),status);
   check(mcPeekAtLastError());check(mcMemcpyAsync(&host,status,sizeof(int),mcMemcpyDeviceToHost,stream));check(mcStreamSynchronize(stream));
  }catch(...){if(mcStreamSynchronize(stream)==mcSuccess)mcFree(status);throw;}
  check(mcFree(status));if(host)throw std::out_of_range("IndexPairs index is out of bounds");
 }};
struct metax_maca_index_pairs final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_index_pairs::publish(sdk::Registry &registry) {const auto id=std::string("metax.maca.index_pairs:")+Contract::hash;
 registry.add<Contract>({id,Contract::hash,[](const Context &ctx,const Contract::Args &a,const Contract::Attrs &){int current=-1;mcCtx_t active{};
 if(ctx.device.type()!=device || !a.input.IsContiguous() || !a.rows.IsContiguous() || !a.columns.IsContiguous() || !a.out.IsContiguous() || a.input.size(0)>std::numeric_limits<std::int64_t>::max() || a.input.size(1)>std::numeric_limits<std::int64_t>::max() || mcGetDevice(&current)!=mcSuccess || current!=ctx.device.index() || mcCtxGetCurrent(&active)!=mcSuccess || !active)return Support::No("MetaX IndexPairs requires contiguous tensors on the active context");
 if(ctx.stream){mcCtx_t owner{};if(mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream),&owner)!=mcSuccess || owner!=active)return Support::No("MetaX IndexPairs requires a stream on the active context");}return Support::Yes();},
 [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},device});registry.set_default<Contract>(device,id);}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_index_pairs)

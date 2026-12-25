#include <infini/ops/contracts/arange.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <algorithm>
#include <cstdint>
namespace {
using namespace infini::ops;using Contract=contracts::Arange;constexpr auto device=Device::Type::kMetax;
template<class T> __global__ void kernel(T *out,std::size_t n,std::uint64_t start,std::uint64_t step){
 for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x)out[i]=T(start+std::uint64_t(i)*step);
}
class Plan final:public sdk::Implementation<Contract>{public:void execute(const Context &ctx,const Contract::Args &a,const Contract::Attrs &attrs)override{
 auto n=a.out.numel();if(!n)return;auto grid=unsigned(std::min<std::size_t>(1+(n-1)/256,65535));auto stream=static_cast<mcStream_t>(ctx.stream);
 if(a.out.dtype()==DataType::kInt64)kernel<<<grid,256,0,stream>>>(static_cast<std::uint64_t*>(const_cast<void*>(a.out.data())),n,std::uint64_t(attrs.start),std::uint64_t(attrs.step));
 else kernel<<<grid,256,0,stream>>>(static_cast<std::uint32_t*>(const_cast<void*>(a.out.data())),n,std::uint64_t(attrs.start),std::uint64_t(attrs.step));
 auto status=mcPeekAtLastError();if(status!=mcSuccess)throw std::runtime_error(mcGetErrorString(status));}};
struct metax_maca_arange final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_arange::publish(sdk::Registry &registry) {const auto id=std::string("metax.maca.arange:")+Contract::hash;
 registry.add<Contract>({id,Contract::hash,[](const Context &ctx,const Contract::Args &a,const Contract::Attrs &){int current=-1;mcCtx_t active{};
 if(ctx.device.type()!=device || !a.out.IsContiguous() || mcGetDevice(&current)!=mcSuccess || current!=ctx.device.index() || mcCtxGetCurrent(&active)!=mcSuccess || !active)return Support::No("MetaX Arange requires a contiguous vector on its active device");
 if(ctx.stream){mcCtx_t owner{};if(mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream),&owner)!=mcSuccess || owner!=active)return Support::No("MetaX Arange requires a stream on the active context");}return Support::Yes();},
 [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},device});
#ifndef INFINIOPS_BUILDING_LIBRARY
 registry.set_default<Contract>(device,id);
#endif
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_arange)

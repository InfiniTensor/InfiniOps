#include <infini/ops/contracts/masked_fill_prefix_tensor.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <algorithm>
#include <cstdint>
#include <limits>
namespace {
using namespace infini::ops;using Contract=contracts::MaskedFillPrefixTensor;constexpr auto device=Device::Type::kMetax;
template<class T> __global__ void kernel(const T *input,const bool *mask,const T *value,T *out,std::size_t n,std::size_t inner){
 for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x)out[i]=mask[i/inner]?value[0]:input[i];
}
template<class T> void launch(const Context &ctx,const Contract::Args &a,std::size_t n,std::size_t inner,unsigned grid){
 kernel<<<grid,256,0,static_cast<mcStream_t>(ctx.stream)>>>(static_cast<const T*>(a.input.data()),static_cast<const bool*>(a.mask.data()),static_cast<const T*>(a.value.data()),static_cast<T*>(const_cast<void*>(a.out.data())),n,inner);
}
class Plan final:public sdk::Implementation<Contract>{public:void execute(const Context &ctx,const Contract::Args &a,const Contract::Attrs &)override{
 const auto n=a.out.numel();if(!n)return;const auto inner=n/a.mask.numel();const auto grid=unsigned(std::min<std::size_t>(1+(n-1)/256,65535));
 if(a.out.element_size()==2)launch<std::uint16_t>(ctx,a,n,inner,grid);
 else if(a.out.element_size()==4)launch<std::uint32_t>(ctx,a,n,inner,grid);
 else launch<std::uint64_t>(ctx,a,n,inner,grid);
 const auto status=mcPeekAtLastError();if(status!=mcSuccess)throw std::runtime_error(mcGetErrorString(status));}};
struct metax_maca_masked_fill_prefix_tensor final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_masked_fill_prefix_tensor::publish(sdk::Registry &registry) {const auto id=std::string("metax.maca.masked_fill_prefix_tensor:")+Contract::hash;
 registry.add<Contract>({id,Contract::hash,[](const Context &ctx,const Contract::Args &a,const Contract::Attrs &){int current=-1;
 if(ctx.device.type()!=device || !a.input.IsContiguous() || !a.mask.IsContiguous() || !a.value.IsContiguous() || !a.out.IsContiguous() || a.out.numel()>std::numeric_limits<std::ptrdiff_t>::max()/a.out.element_size() || mcGetDevice(&current)!=mcSuccess || current!=ctx.device.index())return Support::No("MetaX MaskedFillPrefixTensor requires contiguous tensors on the active device");
 if(ctx.stream){mcCtx_t active{},owner{};if(mcCtxGetCurrent(&active)!=mcSuccess || !active || mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream),&owner)!=mcSuccess || owner!=active)return Support::No("MetaX MaskedFillPrefixTensor requires a stream on the active context");}return Support::Yes();},
 [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},device});registry.set_default<Contract>(device,id);}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_masked_fill_prefix_tensor)

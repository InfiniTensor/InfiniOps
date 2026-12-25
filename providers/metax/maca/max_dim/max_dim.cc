#include <infini/ops/contracts/max_dim.h>
#include "../argmax/row_reduction.h"
#include <mcr/mc_runtime_api_deprecated.h>
#include <limits>
namespace {
using namespace infini::ops;using Contract=contracts::MaxDim;constexpr auto device=Device::Type::kMetax;
class Plan final:public sdk::Implementation<Contract>{public:void execute(const Context &ctx,const Contract::Args &a,const Contract::Attrs &)override{
 const auto width=a.input.size(-1),rows=a.input.numel()/width;if(!rows)return;const auto blocks=unsigned(rows<65535?rows:65535);
 argmax_kernel<<<blocks,256,0,static_cast<mcStream_t>(ctx.stream)>>>(static_cast<const float*>(a.input.data()),static_cast<std::int64_t*>(const_cast<void*>(a.indices.data())),rows,width,static_cast<float*>(const_cast<void*>(a.values.data())));
 auto status=mcPeekAtLastError();if(status!=mcSuccess)throw std::runtime_error(mcGetErrorString(status));}};
struct metax_maca_max_dim final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_max_dim::publish(sdk::Registry &registry) {const auto id=std::string("metax.maca.max_dim:")+Contract::hash;
 registry.add<Contract>({id,Contract::hash,[](const Context &ctx,const Contract::Args &a,const Contract::Attrs &attrs){int current=-1;mcCtx_t active{};auto rank=static_cast<std::int64_t>(a.input.ndim());
 if(ctx.device.type()!=device || !rank || (attrs.dim!=-1 && attrs.dim!=rank-1) || !a.input.IsContiguous() || !a.values.IsContiguous() || !a.indices.IsContiguous() || a.input.size(-1)>std::numeric_limits<int>::max() || a.input.numel()/a.input.size(-1)>std::numeric_limits<int>::max() || mcGetDevice(&current)!=mcSuccess || current!=ctx.device.index() || mcCtxGetCurrent(&active)!=mcSuccess || !active)
  return Support::No("MetaX MaxDim requires contiguous FP32 last-axis reduction on the active context");
 if(ctx.stream){mcCtx_t owner{};if(mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream),&owner)!=mcSuccess || owner!=active)return Support::No("MetaX MaxDim requires a stream on the active context");}return Support::Yes();},
 [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},device});registry.set_default<Contract>(device,id);}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_max_dim)

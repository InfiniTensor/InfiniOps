#include <infini/ops/contracts/log.h>
#include "../exp/unary_math.h"
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <algorithm>
#include <cmath>
#include <limits>
namespace {
using namespace infini::ops;using Contract=contracts::Log;constexpr auto device=Device::Type::kMetax;
class Plan final:public sdk::Implementation<Contract>{public:void execute(const Context &ctx,const Contract::Args &a,const Contract::Attrs &)override{
 auto n=a.out.numel();if(!n)return;auto blocks=unsigned(std::min<std::size_t>(1+(n-1)/256,65535));
 unary_math_kernel<true><<<blocks,256,0,static_cast<mcStream_t>(ctx.stream)>>>(static_cast<const float*>(a.input.data()),static_cast<float*>(const_cast<void*>(a.out.data())),n);
 auto status=mcPeekAtLastError();if(status!=mcSuccess)throw std::runtime_error(mcGetErrorString(status));}};
struct metax_maca_log final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_log::publish(sdk::Registry &registry) {const auto id=std::string("metax.maca.log:")+Contract::hash;
 registry.add<Contract>({id,Contract::hash,[](const Context &ctx,const Contract::Args &a,const Contract::Attrs &){int current=-1;mcCtx_t active{};
 if(ctx.device.type()!=device || a.input.dtype()!=DataType::kFloat32 || !a.input.IsContiguous() || !a.out.IsContiguous() || a.out.numel()>std::numeric_limits<std::ptrdiff_t>::max()/sizeof(float) || mcGetDevice(&current)!=mcSuccess || current!=ctx.device.index() || mcCtxGetCurrent(&active)!=mcSuccess || !active)return Support::No("MetaX Log requires contiguous FP32 tensors on the active context");
 if(ctx.stream){mcCtx_t owner{};if(mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream),&owner)!=mcSuccess || owner!=active)return Support::No("MetaX Log requires a stream on the active context");}return Support::Yes();},
 [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},device});registry.set_default<Contract>(device,id);}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_log)

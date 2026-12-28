#include <infini/ops/contracts/index_pairs.h>
#include "index_bounds.h"
#include <algorithm>
#include <cstdint>
#include <limits>
namespace {
using namespace infini::ops;using Contract=contracts::IndexPairs;constexpr auto device=Device::Type::kMetax;
__global__ void kernel(const std::uint32_t *src,const std::int64_t *rows,const std::int64_t *cols,std::uint32_t *out,std::size_t n,std::int64_t height,std::int64_t width,int *bad){
 for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){auto r=rows[i],c=cols[i];
  if(!normalize_index_pair(r,c,height,width)){atomicExch(bad,1);continue;}
  out[i]=src[std::size_t(r)*std::size_t(width)+std::size_t(c)];}
}
class Plan final : public sdk::Implementation<Contract> {
  PlanScratch scratch_;

public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    const auto n = a.rows.numel();
    if (!n) return;
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    const auto *rows = static_cast<const std::int64_t *>(a.rows.data());
    const auto *cols = static_cast<const std::int64_t *>(a.columns.data());
    auto *out = static_cast<std::uint32_t *>(const_cast<void *>(a.out.data()));
    const bool valid = metax_pairs::valid(ctx, scratch_, [&](int *status) {
      kernel<<<blocks, 256, 0, stream>>>(static_cast<const std::uint32_t *>(a.input.data()),
                                        rows, cols, out, n, a.input.size(0), a.input.size(1), status);
    });
    if (!valid) throw std::out_of_range("IndexPairs index is out of bounds");
  }
};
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

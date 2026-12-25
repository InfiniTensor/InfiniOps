#include <infini/ops/contracts/index_put_pairs.h>
#include "../index_pairs/index_bounds.h"
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
namespace {
using namespace infini::ops;using Contract=contracts::IndexPutPairs;constexpr auto device=Device::Type::kHygon;
__global__ void gather_or_write(std::uint32_t *matrix,const std::uint32_t *value,const std::int64_t *rows,const std::int64_t *cols,
                                std::size_t n,std::int64_t h,std::int64_t w) {
 for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x) {
  auto r=rows[i],c=cols[i];
  if(hygon_pairs::normalize(r,c,h,w)) { atomicExch(matrix+std::size_t(r)*std::size_t(w)+std::size_t(c),value[i]); }
 }
}
class Plan final:public sdk::Implementation<Contract> {
 public:
  bool capture_safe() const override { return false; }
  std::size_t workspace_size_in_bytes() const override { return sizeof(int); }
 void execute(const Context &ctx,const Contract::Args &a,const Contract::Attrs &) override {
  const auto n=a.rows.numel();if(!n)return;
  auto stream=static_cast<cudaStream_t>(ctx.stream);
  const auto blocks=static_cast<unsigned>(std::min<std::size_t>(1+(n-1)/256,65535));
  auto *rows=static_cast<const std::int64_t*>(a.rows.data());
  auto *cols=static_cast<const std::int64_t*>(a.columns.data());
  const auto h=static_cast<std::int64_t>(a.out.size(0));
  const auto w=static_cast<std::int64_t>(a.out.size(1));
  hygon_pairs::validate_all(ctx, rows, cols, n, h, w, blocks,
                            {&a.rows, &a.columns, &a.out, &a.values});
  gather_or_write<<<blocks,256,0,stream>>>(static_cast<std::uint32_t*>(const_cast<void*>(a.out.data())),static_cast<const std::uint32_t*>(a.values.data()),rows,cols,n,h,w);
  hygon_pairs::check(cudaPeekAtLastError());
 }
};
struct hygon_dtk_index_put_pairs final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_index_put_pairs::publish(sdk::Registry &registry) {
 const auto id=std::string("hygon.dtk.index_put_pairs:")+Contract::hash;
 registry.add<Contract>({id,Contract::hash,[](const Context &ctx,const Contract::Args &a,const Contract::Attrs &){
  int current=-1;
  if(ctx.device.type()!=device || !ctx.stream || a.out.device()!=ctx.device || a.values.device()!=ctx.device ||
     a.rows.device()!=ctx.device || a.columns.device()!=ctx.device ||
     !a.out.IsContiguous() || !a.values.IsContiguous() || !a.rows.IsContiguous() || !a.columns.IsContiguous() ||
     a.out.size(0)>std::numeric_limits<std::int64_t>::max() ||
     a.out.size(1)>std::numeric_limits<std::int64_t>::max() ||
     cudaGetDevice(&current)!=cudaSuccess || current!=ctx.device.index())
   return Support::No("Hygon index_put_pairs requires contiguous tensors and an active device stream");
  return Support::Yes();},
 [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},device});
 registry.set_default<Contract>(device,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_index_put_pairs)

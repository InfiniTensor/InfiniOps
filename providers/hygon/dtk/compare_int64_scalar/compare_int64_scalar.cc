#include <infini/ops/contracts/compare_int64_scalar.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
namespace {
using namespace infini::ops; using Contract=contracts::CompareInt64Scalar;
constexpr auto device=Device::Type::kHygon;
__global__ void kernel(const std::int64_t *a, bool *o, std::size_t n, std::int64_t t, bool lt) {
 for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x) { o[i]=lt ? a[i]<t : a[i]>=t; }
}
class Plan final:public sdk::Implementation<Contract>{public:
 void execute(const Context &ctx,const Contract::Args &a,const Contract::Attrs &attrs) override {
  auto n=a.out.numel();if(!n)return;
  auto blocks=static_cast<unsigned>(std::min<std::size_t>(1+(n-1)/256,65535));
  kernel<<<blocks,256,0,static_cast<cudaStream_t>(ctx.stream)>>>(static_cast<const std::int64_t*>(a.input.data()),static_cast<bool*>(const_cast<void*>(a.out.data())),n,attrs.threshold,attrs.less_than);
  auto status=cudaPeekAtLastError();if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
 }};
struct hygon_dtk_compare_int64_scalar final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_compare_int64_scalar::publish(sdk::Registry &registry) {
 const auto id=std::string("hygon.dtk.compare_int64_scalar:")+Contract::hash;
 registry.add<Contract>({id,Contract::hash,[](const Context &ctx,const Contract::Args &a,const Contract::Attrs &){
  int current=-1;
  if(ctx.device.type()!=device || !ctx.stream || a.out.device()!=ctx.device || !a.out.IsContiguous() ||
     a.out.numel()>std::numeric_limits<std::ptrdiff_t>::max()/8 || a.input.device()!=ctx.device || !a.input.IsContiguous() ||
     cudaGetDevice(&current)!=cudaSuccess || current!=ctx.device.index())
   return Support::No("Hygon compare_int64_scalar requires contiguous tensors on the active device and stream");
  return Support::Yes();},
 [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},device});
 registry.set_default<Contract>(device,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_compare_int64_scalar)

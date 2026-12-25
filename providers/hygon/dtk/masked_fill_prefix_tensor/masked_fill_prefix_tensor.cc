#include <infini/ops/contracts/masked_fill_prefix_tensor.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
namespace {
using namespace infini::ops;using Contract=contracts::MaskedFillPrefixTensor;
constexpr auto device=Device::Type::kHygon;
template<class T> __global__ void kernel(const T *input,const bool *mask,const T *value,
                       T *out,std::size_t n,std::size_t inner) {
 for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x)
  out[i]=mask[i/inner]?value[0]:input[i];
}
class Plan final:public sdk::Implementation<Contract> {
 public:void execute(const Context &ctx,const Contract::Args &a,const Contract::Attrs &) override {
  const auto n=a.out.numel();if(!n)return;
  const auto inner=n/a.mask.numel();
  auto grid=static_cast<unsigned>(std::min<std::size_t>(1+(n-1)/256,65535));
  if(a.input.dtype()==DataType::kInt64)
   kernel<<<grid,256,0,static_cast<cudaStream_t>(ctx.stream)>>>(
    static_cast<const std::uint64_t*>(a.input.data()),static_cast<const bool*>(a.mask.data()),
    static_cast<const std::uint64_t*>(a.value.data()),static_cast<std::uint64_t*>(const_cast<void*>(a.out.data())),n,inner);
  else
   kernel<<<grid,256,0,static_cast<cudaStream_t>(ctx.stream)>>>(
    static_cast<const std::uint32_t*>(a.input.data()),static_cast<const bool*>(a.mask.data()),
    static_cast<const std::uint32_t*>(a.value.data()),static_cast<std::uint32_t*>(const_cast<void*>(a.out.data())),n,inner);
  auto e=cudaPeekAtLastError();if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
 }
};
struct hygon_dtk_masked_fill_prefix_tensor final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_masked_fill_prefix_tensor::publish(sdk::Registry &registry) {
 const auto id=std::string("hygon.dtk.masked_fill_prefix_tensor:")+Contract::hash;
 registry.add<Contract>({id,Contract::hash,[](const Context &ctx,const Contract::Args &a,const Contract::Attrs &){
  if (ctx.device.type() != device || !ctx.stream)
    return Support::No("Hygon prefix fill requires a DTK device and stream");
  for (const auto *tensor : {&a.input, &a.mask, &a.value, &a.out}) {
    if (tensor->device() != ctx.device || !tensor->IsContiguous())
      return Support::No("Hygon prefix fill requires contiguous tensors on the owning device");
  }
  if (a.input.dtype() != DataType::kInt64 && a.input.dtype() != DataType::kFloat32)
    return Support::No("Hygon prefix fill requires int64 or float32 input");
  if (a.out.numel() > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(std::uint64_t))
    return Support::No("Hygon prefix fill output exceeds the supported address range");
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index())
    return Support::No("Hygon prefix fill requires the active DTK device");
  return Support::Yes();},
 [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},device});
 registry.set_default<Contract>(device,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_masked_fill_prefix_tensor)

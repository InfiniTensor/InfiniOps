#include <infini/ops/detail/device_properties.h>
#include <infini/ops/contracts/mul.h>
#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/mul/submission.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
namespace {
using namespace infini::ops;
using Contract=contracts::Mul;
constexpr auto device=Device::Type::kHygon;
using Backend=Runtime<device>;
class MulPlan final : public sdk::Implementation<Contract> {
 public:
  explicit MulPlan(const Contract::Args &a): submission_(a.input,a.other,a.out) {}
  void execute(const Context &c,const Contract::Args &a,const Contract::Attrs &) override {
    if (!a.out.numel()) return;
    submission_.run(static_cast<Backend::Stream>(c.stream),a.input.data(),a.other.data(),const_cast<void *>(a.out.data()));
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("Hygon Mul launch failed: ") + cudaGetErrorString(status));
  }
 private: cuda_style::MulSubmission<Backend, cuda_style::LocalMetadata<CudaDeviceBuffer<Backend>>, true> submission_;
};
Support supports(const Context &c,const Contract::Args &a,const Contract::Attrs &) {
  if(!c.stream)
    return Support::No("Hygon Mul requires a non-null stream");
  if(c.device.type()!=device || a.input.device()!=c.device || a.other.device()!=c.device || a.out.device()!=c.device)
    return Support::No("Hygon Mul requires its owning device");
  if(a.out.dtype()!=DataType::kFloat32 && a.out.dtype()!=DataType::kBFloat16)
    return Support::No("Hygon Mul supports FP32 and BF16");
  if(a.out.data() && (a.out.data()==a.input.data() || a.out.data()==a.other.data()))
    return Support::No("Hygon Mul requires disjoint output");
  const bool linear = a.input.shape()==a.out.shape() && a.other.shape()==a.out.shape() &&
                      a.input.IsContiguous() && a.other.IsContiguous() && a.out.IsContiguous();
  if(a.out.ndim()>cuda_style::kInlineBinaryRank && !linear)
    return Support::No("Hygon Mul high-rank strided or broadcast metadata is unsupported");
  auto count=a.out.numel();
  constexpr auto limit=std::uint64_t{1}+std::numeric_limits<std::uint32_t>::max();
  int current=-1;device_properties::LaunchLimits<cudaDeviceProp> props{};
  if(cudaGetDevice(&current)!=cudaSuccess || current!=c.device.index() ||
     !device_properties::read(props, current, cudaGetDeviceProperties, cudaSuccess))
    return Support::No("Hygon Mul device query failed");
  auto block=RuntimeUtils<device>::GetOptimalBlockSize();
  if(block<=0 || props.maxThreadsPerBlock<block || props.maxGridSize[0]<=0 || count>limit ||
     (count && (count-1)/block+1>static_cast<std::size_t>(props.maxGridSize[0])))
    return Support::No("Hygon Mul exceeds launch limits");
  return Support::Yes();
}
struct hygon_dtk_mul final {
  static void publish(sdk::Registry &r);
};

void hygon_dtk_mul::publish(sdk::Registry &r) {
 const auto id=std::string("pilot.hygon.mul.0:")+Contract::hash;
 r.add<Contract>({id,Contract::hash,supports,
  [](const Context &,const Contract::Args &a,const Contract::Attrs &){return std::make_unique<MulPlan>(a);},device});
 r.set_default<Contract>(device,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_mul)

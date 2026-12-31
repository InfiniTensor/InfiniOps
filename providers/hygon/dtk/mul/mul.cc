#include <infini/ops/detail/device_properties.h>
#include <infini/ops/contracts/mul.h>
#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/mul/submission.h"
#include <cuda_runtime.h>
#include "matrix.cuh"
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
namespace {
using namespace infini::ops;
using Contract=contracts::Mul;
constexpr auto device=Device::Type::kHygon;
using Backend=Runtime<device>;
class MulPlan final : public sdk::Implementation<Contract> {
 public:
  explicit MulPlan(const Contract::Args &a)
      : layout_(LinearLayout::prepare(a.input, a.other, a.out)) {
    if (layout_.pattern == Pattern::Generic) {
      matrix_ = MatrixLayout::prepare(a.input, a.other, a.out);
      submission_.emplace(a.input, a.other, a.out);
    }
  }
  void execute(const Context &c,const Contract::Args &a,const Contract::Attrs &) override {
    if (!a.out.numel()) return;
    auto stream = static_cast<Backend::Stream>(c.stream);
    // A dense plan can be rebound to an exact alias. Re-evaluate that case
    // from live bindings, without preparing generic metadata on dense calls.
    const bool alias = a.out.data() == a.input.data() || a.out.data() == a.other.data();
    const auto matrix = alias ? MatrixLayout::prepare(a.input, a.other, a.out) : matrix_;
    if (matrix.aligned(a.input, a.other, a.out)) {
      if (a.out.dtype() == DataType::kFloat32)
        submit_matrix<float>(stream, matrix, a.input, a.other, a.out);
      else
        submit_matrix<TypeMapType<device, DataType::kBFloat16>>(stream, matrix, a.input, a.other, a.out);
    } else if (layout_.pattern == Pattern::Generic)
      submission_->run(stream, a.input.data(), a.other.data(), const_cast<void *>(a.out.data()));
    else if (a.out.dtype() == DataType::kFloat32)
      submit_linear<float>(stream, layout_, a.input, a.other, a.out);
    else
      submit_linear<TypeMapType<device, DataType::kBFloat16>>(stream, layout_, a.input, a.other, a.out);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("Hygon Mul launch failed: ") + cudaGetErrorString(status));
  }
 private:
  MatrixLayout matrix_;
  LinearLayout layout_;
  using Submission = cuda_style::MulSubmission<Backend, cuda_style::LocalMetadata<CudaDeviceBuffer<Backend>>, true>;
  std::optional<Submission> submission_;
};
Support supports(const Context &c,const Contract::Args &a,const Contract::Attrs &) {
  if(!c.stream)
    return Support::No("Hygon Mul requires a non-null stream");
  if(c.device.type()!=device || a.input.device()!=c.device || a.other.device()!=c.device || a.out.device()!=c.device)
    return Support::No("Hygon Mul requires its owning device");
  if(a.out.dtype()!=DataType::kFloat32 && a.out.dtype()!=DataType::kBFloat16)
    return Support::No("Hygon Mul supports FP32 and BF16");
  if(a.out.data() && (a.out.data()==a.input.data() || a.out.data()==a.other.data()) &&
     !MatrixLayout::prepare(a.input, a.other, a.out).aligned(a.input, a.other, a.out))
    return Support::No("Hygon Mul requires disjoint output outside aligned matrices");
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
  if(block<256 || props.maxThreadsPerBlock<block || props.maxGridSize[0]<=0 || count>limit ||
     (count && (count-1)/256+1>static_cast<std::size_t>(props.maxGridSize[0])))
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

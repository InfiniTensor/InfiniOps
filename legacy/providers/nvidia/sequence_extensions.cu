#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <climits>
#include <infini/ops/compat/generated.h>
#include <infini/ops/contracts/causal_conv1d.h>
#include "../../../providers/nvidia/cuda/plan_metadata.h"
#include "../../../providers/nvidia/cuda/causal_conv1d/activated.cuh"
#include "../../../providers/nvidia/cuda/recurrent_gated_delta_rule/packed.cuh"

namespace infini::ops::sdk {
namespace {
using namespace compat;
constexpr auto device = Device::Type::kNvidia;

struct Activated {
  using Contract = CausalConv1dOverload1;
  static bool valid(const Contract::Args &args, bool storage) {
    const auto &[x, w, pool, bias, cu, read, write, silu, out, final] = args;
    using Op = contracts::CausalConv1d;
    using rules::state_pool_detail::pointer;
    for (const Tensor *view : nvidia_causal_conv::Views{
             &x, &w, &pool, pointer(bias), pointer(cu), pointer(read), pointer(write), &out, pointer(final)})
      if (view && (view->device() != x.device() || view->strides().size() != view->ndim()))
        return false;
    if (!silu || !Op::validate(Context(x.device()), {x, w, pool, bias, cu, read, write, out, final},
                               {}, storage)) return false;
    for (const auto *idx : {&cu, &read, &write})
      if (*idx && !(*idx)->IsContiguous()) return false;
    return w.size(2) == 4 && (cu ? cu->size(0) - 1 : x.size(0)) < INT_MAX &&
           x.size(1) <= std::size_t(INT64_MAX - 3) && x.size(2) <= 65535;
  }
  template <class T> static void submit(const Contract::Args &args, cudaStream_t stream) {
    using rules::state_pool_detail::pointer;
    const auto &[x, w, pool, bias, cu, read, write, silu, out, final] = args;
    nvidia_causal_conv::submit_activated<T>(
        {&x, &w, &pool, pointer(bias), pointer(cu), pointer(read), pointer(write), &out, pointer(final)},
        cu ? cu->size(0) - 1 : x.size(0), stream);
  }
};

struct Packed {
  using Contract = RecurrentGatedDeltaRuleOverload1;
  static nvidia_recurrent_delta::PackedViews views(const Contract::Args &args) {
    const auto &[q, k, v, g, beta, state, cu, read, write, norm, out] = args;
    return {&q, &k, &v, &g, &beta, &state, &cu, &read, &write, &out};
  }
  static bool valid(const Contract::Args &args, bool storage) {
    return nvidia_recurrent_delta::packed_supported(views(args), storage);
  }
  template <class T> static void submit(const Contract::Args &args, cudaStream_t stream) {
    nvidia_recurrent_delta::submit_packed<T>(views(args), std::get<9>(args), stream);
  }
};

// Extra forms use the same tuple snapshot, provider binding, handle and plan
// as frozen forms. Never retain borrowed argument views in a prepared object.
template <class Op, class Values = typename Op::Contract::Values> class Sequence;
template <class Op, class... T>
class Sequence<Op, std::tuple<T...>> final : public OperatorBase {
  using Contract = typename Op::Contract;
public:
  static bool supports(const T &...values) {
    const typename Contract::Args args{values...};
    int current = -1;
    const auto dev = std::get<0>(args).device();
    return dev.type() == device && cudaGetDevice(&current) == cudaSuccess &&
           current == dev.index() && Op::valid(args, false);
  }
  explicit Sequence(const T &...values) : metadata_(Contract::metadata({values...})) {}
  bool capture_safe() const override { return true; }
  void operator()(T... values) const {
    const typename Contract::Args args{values...};
    auto stream = static_cast<cudaStream_t>(stream_);
    owner_.validate(stream);
    if (!Contract::matches_metadata(args, metadata_) || !Op::valid(args, true))
      throw std::invalid_argument("invalid sequence state binding");
    owner_.check_launch();
    switch (std::get<0>(args).dtype()) {
    case DataType::kFloat16: Op::template submit<half>(args, stream); break;
    case DataType::kBFloat16: Op::template submit<__nv_bfloat16>(args, stream); break;
    case DataType::kFloat32: Op::template submit<float>(args, stream); break;
    default: throw std::invalid_argument("unsupported sequence dtype");
    }
    owner_.check_launch();
  }
private:
  nvidia::PlanMetadata owner_;
  typename Contract::Metadata metadata_;
};
} // namespace

INFINIOPS_INTERNAL void register_sequence_extensions(Registry &registry) {
  compat::add_pinned_overload<CausalConv1d, Sequence<Activated>, Activated::Contract, false>(
      registry, "CausalConv1d", "nvidia.cuda.causal_conv1d.silu", device, 0);
  compat::add_pinned_overload<RecurrentGatedDeltaRule, Sequence<Packed>, Packed::Contract, false>(
      registry, "RecurrentGatedDeltaRule", "nvidia.cuda.recurrent_gated_delta_rule.packed", device, 0);
}
} // namespace infini::ops::sdk

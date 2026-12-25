#include "cuda_aot.h"
#include "recurrent_delta_bundle.h"

#include <infini/ops/contracts/recurrent_gated_delta_rule.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

namespace {
using namespace infini::ops;
using Contract = contracts::RecurrentGatedDeltaRule;
using external_triton_delta::Variant;

int precision_index(DataType type) {
  switch (type) {
  case DataType::kFloat16: return 0;
  case DataType::kBFloat16: return 1;
  case DataType::kFloat32: return 2;
  default: return -1;
  }
}

const Variant &variant(const Contract::Args &args) {
  const int dim = args.q.size(3) == 64 ? 0 : 1;
  return external_triton_delta::variants[dim * 9 + precision_index(args.q.dtype()) * 3 +
                                         precision_index(args.g.dtype())];
}

bool contiguous(const Tensor &tensor) {
  if (!tensor.numel())
    return true;
  std::size_t stride = 1;
  for (auto axis = tensor.ndim(); axis-- > 0;) {
    const auto length = tensor.size(axis);
    if (length > 1 && stride != std::size_t(tensor.stride(axis)))
      return false;
    stride *= length;
  }
  return true;
}

Support qualify(const Context &context, const Contract::Args &args,
                const Contract::Attrs &) {
  const auto width = args.q.size(3), heads = args.v.size(2), batch = args.q.size(0);
  if (context.device.type() != Device::Type::kNvidia || args.q.size(1) != 1 ||
      (width != 64 && width != 128) || args.v.size(3) != width ||
      precision_index(args.q.dtype()) < 0 || precision_index(args.g.dtype()) < 0)
    return Support::No("Triton recurrent delta requires NVIDIA T1 and Dk=Dv64/128");
  if (args.q.size(0) && !triton_cuda_aot::compatible(context.device, external_triton_delta::capability))
    return Support::No("AOT image requires a matching primary context");
  constexpr auto limit = std::size_t(std::numeric_limits<std::int32_t>::max());
  if (heads > limit / width || batch > limit / (heads * width))
    return Support::No("Triton recurrent delta launch grid exceeds int32");
  for (const auto *tensor : {&args.q, &args.k, &args.v, &args.g, &args.beta,
                             &args.initial_state, &args.out})
    if (!contiguous(*tensor))
      return Support::No("Triton recurrent delta requires contiguous tensors");
  for (const auto *tensor : {&args.initial_state_indices, &args.final_state_indices,
                             &args.final_state})
    if (*tensor && !contiguous(**tensor))
      return Support::No("Triton recurrent delta requires contiguous optional tensors");
  return Support::Yes();
}

CUdeviceptr address(const Tensor &tensor) {
  return reinterpret_cast<CUdeviceptr>(tensor.data());
}
CUdeviceptr address(const std::optional<Tensor> &tensor) {
  return tensor ? address(*tensor) : 0;
}
std::int32_t index_bytes(const std::optional<Tensor> &tensor) {
  return tensor ? static_cast<std::int32_t>(tensor->element_size()) : 0;
}

class TritonRecurrentDelta final : public sdk::Kernel<Contract> {
public:
  TritonRecurrentDelta(const Context &context, const Contract::Args &args)
      : variant_(variant(args)), binding_(
            args.q.size(0) ? triton_cuda_aot::prepare(
                                 context.device, variant_.image,
                                 external_triton_delta::entry, external_triton_delta::capability)
                           : triton_cuda_aot::Binding{}) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (!args.q.size(0))
      return;
    auto q = address(args.q), k = address(args.k), v = address(args.v);
    auto g = address(args.g), beta = address(args.beta), pool = address(args.initial_state);
    auto initial_indices = address(args.initial_state_indices);
    auto final_indices = address(args.final_state_indices);
    auto out = address(args.out), final = address(args.final_state);
    auto heads = static_cast<std::int32_t>(args.v.size(2));
    auto ratio = static_cast<std::int32_t>(heads / args.q.size(2));
    auto pool_rows = static_cast<std::int64_t>(args.initial_state.size(0));
    auto read_bytes = index_bytes(args.initial_state_indices);
    auto write_bytes = index_bytes(args.final_state_indices);
    std::int32_t normalize = attrs.use_qk_l2norm;
    CUdeviceptr scratch = 0;
    void *params[] = {&q, &k, &v, &g, &beta, &pool, &initial_indices,
                      &final_indices, &out, &final, &heads, &ratio, &pool_rows,
                      &read_bytes, &write_bytes, &normalize, &scratch};
    static_assert(sizeof(params) / sizeof(params[0]) == external_triton_delta::parameters,
                  "recurrent delta launcher ABI mismatch");
    const auto rows = static_cast<unsigned>(args.q.size(0) * heads * args.v.size(3));
    binding_.launch(static_cast<CUstream>(context.stream), rows,
                    external_triton_delta::threads, variant_.shared, params);
  }

private:
  const Variant &variant_;
  triton_cuda_aot::Binding binding_;
};

sdk::Provider<Contract> descriptor() {
  return {
      "external.nvidia.recurrent_gated_delta_rule.triton_aot", Contract::hash,
      qualify,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<TritonRecurrentDelta>(context, args);
      },
      Device::Type::kNvidia};
}
} // namespace
struct external_triton_recurrent_delta final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    registry.add(descriptor());
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, external_triton_recurrent_delta)

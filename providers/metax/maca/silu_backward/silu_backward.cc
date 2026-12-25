#include <infini/ops/contracts/silu_backward.h>

#include "../stream_context.h"
#include <common/maca_bfloat16.h>
#include <maca_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::SiluBackward;
constexpr auto device = Device::Type::kMetax;

template <class T> __device__ T store(float x);
template <> __device__ float store<float>(float x) { return x; }
template <> __device__ __half store<__half>(float x) { return __float2half_rn(x); }
template <> __device__ __maca_bfloat16 store<__maca_bfloat16>(float x) {
  return __float2bfloat16_rn(x);
}

template <class T>
__global__ void silu_backward(const T *grad, const T *input, T *out, std::size_t count) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(blockDim.x) * gridDim.x) {
    const float x = float(input[i]);
    const float sigmoid = 1.0f / (1.0f + expf(-x));
    out[i] = store<T>(float(grad[i]) * sigmoid * (1.0f + x * (1.0f - sigmoid)));
  }
}

template <class T>
void launch(const Contract::Args &args, mcStream_t stream, std::size_t count) {
  constexpr unsigned threads = 256;
  const auto blocks = static_cast<unsigned>(std::min<std::size_t>(65535, 1 + (count - 1) / threads));
  silu_backward<T><<<blocks, threads, 0, stream>>>(
      static_cast<const T *>(args.grad_output.data()), static_cast<const T *>(args.input.data()),
      static_cast<T *>(const_cast<void *>(args.grad_input.data())), count);
}

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
  // The shared contract checks shape, storage spans, equal dtypes and output disjointness.
  if (!metax::owns_stream(ctx))
    return Support::No("MetaX SiLU backward requires a stream in the active context");
  if (!args.input.numel()) return Support::Yes();
  for (const Tensor *t : {&args.grad_output, &args.input, &args.grad_input}) {
    if (!t->IsContiguous() || reinterpret_cast<std::uintptr_t>(t->data()) % t->element_size())
      return Support::No("MetaX SiLU backward requires aligned contiguous tensors");
  }
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    const auto count = args.input.numel();
    if (!count) return;
    if (!metax::owns_stream(ctx))
      throw std::invalid_argument("MetaX SiLU backward requires a stream in the active context");
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    switch (args.input.dtype()) {
    case DataType::kFloat32: launch<float>(args, stream, count); break;
    case DataType::kFloat16: launch<__half>(args, stream, count); break;
    case DataType::kBFloat16: launch<__maca_bfloat16>(args, stream, count); break;
    default: throw std::invalid_argument("Unsupported MetaX SiLU backward dtype");
    }
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }
};

struct metax_maca_silu_backward final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_silu_backward::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.maca.silu_backward:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan>();
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_silu_backward)

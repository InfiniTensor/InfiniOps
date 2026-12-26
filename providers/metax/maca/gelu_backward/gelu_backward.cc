#include "../ops/activation/gelu_backward/bf16.h"
#include "../../../common/cuda_style/gelu/backward.cuh"

#include <cstdint>
#include <cstring>

namespace {
// Keep the specialization local when this package is attached to a consumer
// linked against a separately built provider SDK.
struct GeluBackend final : infini::ops::metax_training::Backend {};
} // namespace

namespace infini::ops::cuda_style::gelu_backward {
namespace {
using BF16 = GeluBackend::BFloat16;
using Pack = metax::gelu_backward::Pack<8>;
constexpr unsigned rows = 4096, columns = 4304, threads = 256;
static_assert((rows * columns) % (threads * 8) == 0);

template<bool Approximate>
__global__ void dense_backward(const Pack *grad, const Pack *input, Pack *out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const Pack x = input[i], g = grad[i];
  Pack y;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float d = metax::gelu_backward::derivative<Approximate>(float(x.v[j]));
    y.v[j] = BF16(float(g.v[j]) * d);
  }
  out[i] = y;
}

bool packed_vision(const Tensor &x, const BF16 *grad, const BF16 *input, BF16 *output) {
  // Contiguity is checked by the common provider. Recheck addresses on rebind.
  if (x.ndim() != 3 || x.size(0) != 1 || x.size(1) != rows || x.size(2) != columns)
    return false;
  const auto bits = reinterpret_cast<std::uintptr_t>(grad) |
                    reinterpret_cast<std::uintptr_t>(input) |
                    reinterpret_cast<std::uintptr_t>(output);
  if (bits % alignof(Pack)) return false;
  int version = 0;
  mcDeviceProp_t prop{};
  return mcRuntimeGetVersion(&version) == mcSuccess && version == 3050 &&
         mcGetDeviceProperties(&prop, static_cast<int>(x.device().index())) == mcSuccess &&
         std::strcmp(prop.name, "MetaX C500") == 0;
}
} // namespace

template<>
void launch<BF16, GeluBackend>(const Context &ctx, const Contract::Args &a, unsigned grid,
                               bool approximate) {
  auto *grad = static_cast<const BF16 *>(a.grad_output.data());
  auto *input = static_cast<const BF16 *>(a.input.data());
  auto *output = static_cast<BF16 *>(const_cast<void *>(a.grad_input.data()));
  const auto stream = static_cast<mcStream_t>(ctx.stream);
  if (!packed_vision(a.input, grad, input, output)) {
    gelu_backward_kernel<<<grid, 256, 0, stream>>>(grad, input, output, a.grad_input.numel(), approximate);
    return;
  }
  constexpr unsigned blocks = rows * columns / (threads * 8);
  auto *g = reinterpret_cast<const Pack *>(grad);
  auto *x = reinterpret_cast<const Pack *>(input);
  auto *y = reinterpret_cast<Pack *>(output);
  if (approximate) dense_backward<true><<<blocks, threads, 0, stream>>>(g, x, y);
  else dense_backward<false><<<blocks, threads, 0, stream>>>(g, x, y);
}
} // namespace infini::ops::cuda_style::gelu_backward

namespace {
struct metax_maca_gelu_backward final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_gelu_backward::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::gelu_backward::add<GeluBackend>(registry, "metax.maca");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_gelu_backward)

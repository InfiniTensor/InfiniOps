#include <infini/ops/contracts/safe_softmax.h>
#include "../softmax/long_rows.cuh"

#include <cstdint>
#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::hygon::softmax_rows;
using Contract = contracts::SafeSoftmax;
constexpr auto device = Device::Type::kHygon;
constexpr unsigned row_count = 65536;
constexpr unsigned items = width / threads;
static_assert(width == 4096 && threads == 256);

// Only vote on the original input. A NaN or +inf defeats the vote, then
// propagates through the same FP32 reduction and division as Softmax.
__global__ void __launch_bounds__(threads) safe_rows(const float *input,
                                                     float *__restrict__ output,
                                                     unsigned count) {
  const unsigned row = blockIdx.x + blockIdx.y * gridDim.x;
  if (row >= count) return;
  const auto base = std::size_t(row) * width + threadIdx.x;
  float values[items], acc = -FLT_MAX;
  int masked = 1;
#pragma unroll
  for (unsigned i = 0; i < items; ++i) {
    values[i] = input[base + i * threads];
    masked &= values[i] == -INFINITY;
    acc = Maximum{}(acc, values[i]);
  }
  masked = __syncthreads_and(masked);
  const float peak = forward_reduce<true>(acc);
  acc = 0.f;
#pragma unroll
  for (unsigned i = 0; i < items; ++i) {
    values[i] = expf(values[i] - peak);
    acc += values[i];
  }
  const float sum = forward_reduce<false>(acc);
#pragma unroll
  for (unsigned i = 0; i < items; ++i)
    output[base + i * threads] = masked ? 0.f : values[i] / sum;
}

Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  const auto eligible = [&](const Tensor &t) {
    return t.device() == ctx.device && t.dtype() == DataType::kFloat32 &&
           t.ndim() == 2 && t.size(0) == row_count && t.size(1) == width &&
           t.IsContiguous() && reinterpret_cast<std::uintptr_t>(t.data()) % alignof(float) == 0;
  };
  if (ctx.device.type() != device || (attrs.dim != -1 && attrs.dim != 1) ||
      !eligible(a.input) || !eligible(a.out))
    return Support::No("Hygon SafeSoftmax requires contiguous FP32 [65536,4096] on the last axis");
  // Recheck the active device and stream on each prepared rebind.
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index() ||
      !owns_stream(ctx.stream, current))
    return Support::No("Hygon SafeSoftmax requires a stream on the active device");
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    safe_rows<<<dim3(row_count / 2, 2), threads, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
        static_cast<const float *>(a.input.data()), static_cast<float *>(const_cast<void *>(a.out.data())), row_count);
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};

struct hygon_dtk_safe_softmax final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_safe_softmax::publish(sdk::Registry &registry) {
  const auto id = std::string("hygon.dtk.safe_softmax:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan>();
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_safe_softmax)

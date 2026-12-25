#include "../common/active_stream.h"
#include "interval.h"
#include <infini/ops/contracts/bernoulli_scalar.h>
#include <infini/ops/contracts/uniform.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <curand_kernel.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kNvidia;

using infini::ops::nvidia::owns_stream;

using nvidia::random_fill_detail::Interval;
using nvidia::random_fill_detail::interval;

Interval limits(DataType dtype, double from, double to) {
  switch (dtype) {
  case DataType::kFloat16: return interval<__half>(from, to);
  case DataType::kBFloat16: return interval<__nv_bfloat16>(from, to);
  case DataType::kFloat32: return interval<float>(from, to);
  default: throw std::invalid_argument("Invalid NVIDIA random fill dtype");
  }
}

// Each invocation consumes [offset, offset + count) on Philox subsequence 0.
// Preserve seed bits and bind the invocation at execute time, never in the plan.
template<class T, bool Uniform>
__global__ void fill_kernel(T *out, std::size_t count, unsigned long long seed,
                            unsigned long long offset, double first, double second, Interval bounds) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, 0, offset + i, &rng);
    // curand_uniform can return 1. Scale a raw word instead for [0, 1).
    const double u = static_cast<double>(curand(&rng)) * 0x1p-32;
    if constexpr (Uniform) {
      const T value = T(first + u * (second - first));
      const float rounded = static_cast<float>(value);
      if (bounds.low == bounds.high || rounded < bounds.low)
        out[i] = T(bounds.low);
      else if (rounded > bounds.high)
        out[i] = T(bounds.high);
      else
        out[i] = value;
    } else {
      out[i] = T(u < first ? 1.0f : 0.0f);
    }
  }
}

template<class Contract>
class RandomFillPlan final : public sdk::Implementation<Contract> {
  using Args = typename Contract::Args;
  using Attrs = typename Contract::Attrs;
  static constexpr bool uniform = std::is_same_v<Contract, contracts::Uniform>;

  template<class T>
  static void submit(cudaStream_t stream, const Args &args, double first, double second, Interval bounds) {
    constexpr unsigned threads = 256;
    const auto n = args.out.numel();
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(65535, 1 + (n - 1) / threads));
    fill_kernel<T, uniform><<<blocks, threads, 0, stream>>>(
        static_cast<T *>(const_cast<void *>(args.out.data())), n,
        static_cast<unsigned long long>(args.seed), args.offset, first, second, bounds);
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

public:
  // Replaying captured launch arguments would silently repeat RNG state.
  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Args &args, const Attrs &attrs) override {
    if (!args.out.numel()) return;
    const auto stream = static_cast<cudaStream_t>(context.stream);
    Interval bounds{};
    double first, second = 0;
    if constexpr (uniform) {
      first = attrs.from;
      second = attrs.to;
      bounds = limits(args.out.dtype(), first, second);
    } else {
      first = attrs.probability;
    }
    switch (args.out.dtype()) {
    case DataType::kFloat16: return submit<__half>(stream, args, first, second, bounds);
    case DataType::kBFloat16: return submit<__nv_bfloat16>(stream, args, first, second, bounds);
    case DataType::kFloat32: return submit<float>(stream, args, first, second, bounds);
    default: throw std::invalid_argument("Invalid NVIDIA random fill dtype");
    }
  }
};

template<class Contract>
void register_fill(sdk::Registry &registry, const char *name) {
  using Args = typename Contract::Args;
  using Attrs = typename Contract::Attrs;
  const auto id = std::string(name) + ":" + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const Args &args, const Attrs &attrs) {
      if constexpr (std::is_same_v<Contract, contracts::Uniform>) {
        const auto bounds = limits(args.out.dtype(), attrs.from, attrs.to);
        if (bounds.low > bounds.high)
          return Support::No("NVIDIA uniform interval contains no representable output");
      }
      if (!owns_stream(context))
        return Support::No("NVIDIA random fill requires the current context's stream");
      return Support::Yes();
    },
    [](const Context &, const Args &, const Attrs &) {
      return std::make_unique<RandomFillPlan<Contract>>();
    }, device});
  registry.set_default<Contract>(device, id);
}

struct nvidia_cuda_random_fill final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_random_fill::publish(sdk::Registry &registry) {
  register_fill<contracts::Uniform>(registry, "nvidia.cuda.uniform");
  register_fill<contracts::BernoulliScalar>(registry, "nvidia.cuda.bernoulli_scalar");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_random_fill)

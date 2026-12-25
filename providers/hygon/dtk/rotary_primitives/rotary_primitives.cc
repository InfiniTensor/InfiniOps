
#include <infini/ops/contracts/arange.h>
#include <infini/ops/contracts/cos.h>
#include <infini/ops/contracts/sin.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;
constexpr unsigned threads = 256;

template<class UInt>
__global__ void range_kernel(UInt *out, std::size_t size, std::uint64_t start, std::uint64_t step) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < size; i += std::size_t(gridDim.x) * blockDim.x) {
    // Unsigned modular arithmetic preserves the exact signed bit pattern even
    // when the intermediate signed product would overflow.
    out[i] = static_cast<UInt>(start + std::uint64_t(i) * step);
  }
}

template<bool IsCos>
__global__ void trig_kernel(const float *input, float *out, std::size_t size) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < size; i += std::size_t(gridDim.x) * blockDim.x) {
    if constexpr (IsCos) out[i] = cosf(input[i]);
    else out[i] = sinf(input[i]);
  }
}

unsigned blocks(std::size_t size) {
  return static_cast<unsigned>(std::min<std::size_t>(65535, 1 + (size - 1) / threads));
}

bool aligned(const Tensor &x) {
  return reinterpret_cast<std::uintptr_t>(x.data()) % x.element_size() == 0;
}

bool active(const Context &context) {
  int current = -1;
  return context.device.type() == device && context.stream &&
         cudaGetDevice(&current) == cudaSuccess && current == context.device.index();
}

void check_launch() {
  const auto status = cudaPeekAtLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

class RangePlan final : public sdk::Implementation<contracts::Arange> {
 public:
  void execute(const Context &context, const contracts::Arange::Args &args,
               const contracts::Arange::Attrs &attrs) override {
    if (!active(context)) throw std::runtime_error("Hygon Arange requires its active device");
    const auto size = args.out.numel();
    if (!size) return;
    const auto stream = static_cast<cudaStream_t>(context.stream);
    auto *dst = const_cast<void *>(args.out.data());
    if (args.out.dtype() == DataType::kInt64)
      range_kernel<<<blocks(size), threads, 0, stream>>>(static_cast<std::uint64_t *>(dst), size, attrs.start, attrs.step);
    else
      range_kernel<<<blocks(size), threads, 0, stream>>>(static_cast<std::uint32_t *>(dst), size, attrs.start, attrs.step);
    check_launch();
  }
};

template<bool IsCos>
using Trig = std::conditional_t<IsCos, contracts::Cos, contracts::Sin>;

template<bool IsCos>
class TrigPlan final : public sdk::Implementation<Trig<IsCos>> {
 public:
  void execute(const Context &context, const typename Trig<IsCos>::Args &args,
               const typename Trig<IsCos>::Attrs &) override {
    if (!active(context)) throw std::runtime_error("Hygon trigonometric op requires its active device");
    const auto size = args.out.numel();
    if (!size) return;
    const auto stream = static_cast<cudaStream_t>(context.stream);
    trig_kernel<IsCos><<<blocks(size), threads, 0, stream>>>(
      static_cast<const float *>(args.input.data()),
      static_cast<float *>(const_cast<void *>(args.out.data())), size);
    check_launch();
  }
};

template<bool IsCos>
void register_trig(sdk::Registry &registry, const char *id) {
  using Contract = Trig<IsCos>;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const typename Contract::Args &args, const typename Contract::Attrs &) {
      const auto &x = args.input;
      const auto &out = args.out;
      if (!active(context) || x.dtype() != DataType::kFloat32 || out.dtype() != DataType::kFloat32 ||
          !x.IsContiguous() || !out.IsContiguous() || !aligned(x) || !aligned(out) ||
          out.numel() > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float))
        return Support::No("Hygon trigonometric provider requires contiguous aligned FP32 tensors and an active device stream");
      return Support::Yes();
    },
    [](const Context &, const typename Contract::Args &, const typename Contract::Attrs &) {
      return std::make_unique<TrigPlan<IsCos>>();
    }, device});
  registry.set_default<Contract>(device, id);
}

struct hygon_dtk_rotary_primitives final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_rotary_primitives::publish(sdk::Registry &registry) {
  using Contract = contracts::Arange;
  constexpr const char *range_id = "hygon.dtk.arange";
  registry.add<Contract>({range_id, Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
      if (!active(context) || !aligned(args.out))
        return Support::No("Hygon Arange requires aligned output and an active device stream");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) {return std::make_unique<RangePlan>();}, device});
  registry.set_default<Contract>(device, range_id);
  register_trig<false>(registry, "hygon.dtk.sin");
  register_trig<true>(registry, "hygon.dtk.cos");
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_rotary_primitives)

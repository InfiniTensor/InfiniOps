#include "../../../common/matmul/layout.h"
#include "../common/direct_launch.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::matmul_detail;
namespace launch = nvidia::direct_launch;
constexpr auto device = Device::Type::kNvidia;
constexpr unsigned block = 256;

// Preserve the native 4d32ac4 reduction order and FP32 accumulation.
template<class T>
__global__ void matmul(T *out, const T *x, const T *y, Layout l) {
  const auto p = l.offsets(blockIdx.x);
  float sum = 0;
  for (size_t j = threadIdx.x; j < l.k; j += block)
    sum += static_cast<float>(x[p.lhs + j * l.left_k]) *
           static_cast<float>(y[p.rhs + j * l.right_k]);
  __shared__ float partial[block];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned step = block / 2; step; step /= 2) {
    if (threadIdx.x < step) partial[threadIdx.x] += partial[threadIdx.x + step];
    __syncthreads();
  }
  if (!threadIdx.x) out[p.dst] = static_cast<T>(partial[0]);
}

class Product final : public sdk::Implementation<Op> {
  Layout layout;
public:
  explicit Product(const Op::Args &a) : layout(a) {}
  bool capture_safe() const override { return true; }
  void execute(const Context &ctx, const Op::Args &a, const Op::Attrs &) override {
    launch::check_status();
    auto submit = [&](auto tag) {
      using T = decltype(tag);
      matmul<T><<<layout.count, block, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
          launch::out<T>(a.out), launch::in<T>(a.input), launch::in<T>(a.other), layout);
    };
    if (a.out.dtype() == DataType::kFloat64) submit(double{});
    else launch::dispatch(a.out.dtype(), submit);
    launch::check_status();
  }
};

struct nvidia_cuda_matmul final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_matmul::publish(sdk::Registry &registry) {
  constexpr auto id = "nvidia.cuda.matmul";
  registry.add<Op>({id, Op::hash,
    [](const Context &ctx, const Op::Args &a, const Op::Attrs &) {
      auto status = launch::current(ctx);
      if (!status) return status;
      if (a.out.numel() > INT32_MAX)
        return Support::No("Matmul output exceeds CUDA grid limit");
      return supported(a);
    },
    [](const Context &, const Op::Args &a, const Op::Attrs &) {
      return std::make_unique<Product>(a);
    }, device});
  registry.set_default<Op>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_matmul)

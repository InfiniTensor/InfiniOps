#include <infini/ops/contracts/softmax_backward.h>
#ifdef INFINIOPS_HYGON_ONLINE_SOFTMAX_BACKWARD
#include <infini/ops/online.h>
#include <vector>
#endif
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Op = contracts::SoftmaxBackward;
constexpr auto device = Device::Type::kHygon;
constexpr unsigned width = 4096, threads = 1024, lanes = 64;

// Each wave owns one consecutive group of 256 columns. Hand off only the
// running FP32 values, maintaining the native t, t+256, ... FMA sequence.
__global__ void __launch_bounds__(threads)
ordered_wave(const float *grad, const float *prob, float *__restrict__ out, unsigned rows) {
  using Four = float __attribute__((ext_vector_type(4)));
  const unsigned row = blockIdx.x + blockIdx.y * gridDim.x;
  if (row >= rows) return;
  const unsigned t = threadIdx.x, lane = t % lanes;
  const unsigned pos = row * width + t * 4;
  Four g, y;
  __builtin_memcpy(&g, grad + pos, sizeof(g));
  __builtin_memcpy(&y, prob + pos, sizeof(y));
  __shared__ float sums[256];
#pragma unroll
  for (unsigned stage = 0; stage < threads / lanes; ++stage) {
    if (t / lanes == stage) {
      Four acc = {};
      if (stage) __builtin_memcpy(&acc, sums + lane * 4, sizeof(acc));
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] = __builtin_fmaf(g[k], y[k], acc[k]);
      __builtin_memcpy(sums + lane * 4, &acc, sizeof(acc));
    }
    __syncthreads();
  }
  // The first two levels must pair 128 apart before pairing 64 apart.
  float dot = (sums[lane] + sums[lane + 128]) + (sums[lane + 64] + sums[lane + 192]);
#pragma unroll
  for (int step = 32; step; step >>= 1) dot += __shfl_down(dot, step, lanes);
  dot = __shfl(dot, 0, lanes);
  Four result = y * (g - dot);
  __builtin_nontemporal_store(result, reinterpret_cast<Four *>(out + pos));
}

Support supports(const Context &ctx, const Op::Args &a, const Op::Attrs &attrs) {
  // The contract checks shape, dtype equality and output disjointness.
  const auto &x = a.output;
  if (ctx.device.type() != device || !ctx.stream || !x.ndim() ||
      (attrs.dim != -1 && attrs.dim != static_cast<std::int64_t>(x.ndim()) - 1) ||
      x.dtype() != DataType::kFloat32 || x.size(-1) != width ||
      !x.numel() || x.numel() > UINT32_MAX)
    return Support::No("DTK wave backward requires nonempty FP32 rows of 4096 and a stream");
  for (auto *v : {&a.grad_output, &a.output, &a.grad_input})
    if (v->device() != ctx.device || !v->IsContiguous() ||
        reinterpret_cast<std::uintptr_t>(v->data()) % 16)
      return Support::No("DTK wave backward requires dense 16-byte aligned storage");
  int current = -1, owner = -1;
  cudaDeviceProp props{};
  if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index() ||
      hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != current ||
      cudaGetDeviceProperties(&props, current) != cudaSuccess ||
      props.warpSize != lanes || props.maxThreadsPerBlock < threads ||
      props.maxThreadsDim[0] < threads || props.sharedMemPerBlock < 256 * sizeof(float))
    return Support::No("DTK wave backward requires wave64 and an active device-owned stream");
  return Support::Yes();
}

struct WavePlan final : sdk::Implementation<Op> {
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto rows = static_cast<unsigned>(a.output.numel() / width);
    const auto ny = 1 + (rows - 1) / 65535;
    const dim3 grid(1 + (rows - 1) / ny, ny);
    ordered_wave<<<grid, threads, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
        static_cast<const float *>(a.grad_output.data()), static_cast<const float *>(a.output.data()),
        static_cast<float *>(const_cast<void *>(a.grad_input.data())), rows);
    const auto rc = cudaGetLastError();
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
  }
};

struct hygon_dtk_softmax_backward_wave final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_softmax_backward_wave::publish(sdk::Registry &registry) {
  sdk::Provider<Op> wave{
      std::string("hygon.dtk.softmax_backward_wave:") + Op::hash, Op::hash, supports,
      [](const Context &, const Op::Args &, const Op::Attrs &) {
        return std::make_unique<WavePlan>();
      }, device};
#ifdef INFINIOPS_HYGON_ONLINE_SOFTMAX_BACKWARD
  wave = sdk::Registry::limit_bindings(std::move(wave));
  // Same path as a CANDIDATE leaf, keeping the public policy ID of this group.
  registry.add_challenger<Op>(std::move(wave),
      [](const sdk::Registry &r, const Context &ctx, const Op::Args &a, const Op::Attrs &v,
         const std::vector<std::string> &ids) {
        // Only the DTK cached row was verified for identical FMA and reduction order.
        static const std::string baseline = std::string("hygon.dtk.softmax_backward:") + Op::hash;
        return r.has_default(Op::key, device) && r.default_id<Op>(device) == baseline &&
               sdk::online::dispatch<Op>(r, ctx, a, v, ids);
      });
#else
  registry.add_binding_limited_variant<Op>(std::move(wave));
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_softmax_backward_wave)

#include "kernel.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/gelu/submission.h"
#include "../common/activation.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Gelu;
using Backend = Runtime<Device::Type::kHygon>;

constexpr unsigned lanes = 4;
constexpr unsigned threads = 256;
constexpr unsigned min_elements = 1u << 20;

template <class T, bool approximate>
__global__ void dense_gelu(const T *input, T *output, unsigned count) {
  const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * lanes;
  if (i >= count) return;
  constexpr unsigned bytes = lanes * sizeof(T);
  alignas(bytes) T values[lanes];
  __builtin_memcpy(values, __builtin_assume_aligned(input + i, bytes), bytes);
#pragma unroll
  for (unsigned j = 0; j < lanes; ++j)
    values[j] = cuda_style::GeluKernelPolicy{approximate}.apply<Device::Type::kHygon>(values[j]);
  __builtin_memcpy(__builtin_assume_aligned(output + i, bytes), values, bytes);
}

template <class T>
bool launch_dense(Backend::Stream stream, const Contract::Args &a, bool approximate) {
  const auto *input = static_cast<const T *>(a.input.data());
  auto *output = static_cast<T *>(const_cast<void *>(a.out.data()));
  // A prepared plan can be rebound to storage with different alignment.
  if ((reinterpret_cast<std::uintptr_t>(input) | reinterpret_cast<std::uintptr_t>(output)) %
      (lanes * sizeof(T))) return false;
  const auto n = static_cast<unsigned>(a.out.numel());
  const auto blocks = 1 + (n - 1) / (threads * lanes);
  if (approximate)
    dense_gelu<T, true><<<blocks, threads, 0, stream>>>(input, output, n);
  else
    dense_gelu<T, false><<<blocks, threads, 0, stream>>>(input, output, n);
  const auto status = cudaPeekAtLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("DTK dense GELU launch failed: ") +
                             cudaGetErrorString(status));
  return true;
}

class GeluPlan final : public sdk::Implementation<Contract> {
public:
  explicit GeluPlan(const Contract::Args &args)
      : submission_(args.input, args.out),
        dense_(args.input.IsContiguous() && args.out.IsContiguous() &&
               args.out.numel() >= min_elements &&
               args.out.numel() <= std::numeric_limits<unsigned>::max() &&
               args.out.numel() % lanes == 0) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const auto stream = static_cast<Backend::Stream>(context.stream);
    if (dense_) {
      if (args.input.dtype() == DataType::kBFloat16 &&
          launch_dense<__nv_bfloat16>(stream, args, attrs.tanh_approximation)) return;
      if (args.input.dtype() == DataType::kFloat32 &&
          launch_dense<float>(stream, args, attrs.tanh_approximation)) return;
    }
    submission_.run(stream, args.input, args.out, {attrs.tanh_approximation});
  }

private:
  cuda_style::GeluSubmission<Backend, true> submission_;
  const bool dense_;
};

struct hygon_dtk_gelu final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_gelu::publish(sdk::Registry &registry) {
  hygon::add_activation<Contract, Backend>(registry, "pilot.hygon.gelu.0", hygon::prepare_gelu);
}
} // namespace

namespace infini::ops::hygon {
std::unique_ptr<sdk::Kernel<contracts::Gelu>>
prepare_gelu(const contracts::Gelu::Args &args) {
  return std::make_unique<GeluPlan>(args);
}
} // namespace infini::ops::hygon

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_gelu)

#include <infini/ops/contracts/mse.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Mse;
constexpr auto device = Device::Type::kHygon;
__global__ void elementwise(const float *input, const float *target, const float *grad,
                            float *out, std::size_t n, int reduction) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    const float diff = input[i] - target[i];
    out[i] = grad ? (2.0f * diff * (reduction == 1 ? 1.0f / float(n) : 1.0f) * grad[reduction == 0 ? i : 0]) : diff * diff;
  }
}
__global__ void reduced(const float *input, const float *target, float *out, std::size_t n, int reduction) {
  __shared__ float partial[256];
  float value = 0;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) { float d = input[i] - target[i]; value += d * d; }
  partial[threadIdx.x] = value; __syncthreads();
  for (int offset = 128; offset; offset /= 2) { if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset]; __syncthreads(); }
  if (!threadIdx.x) out[0] = reduction == 1 ? (n ? partial[0] / float(n) : NAN) : partial[0];
}
class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    auto n = a.input.numel(); auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto input = static_cast<const float *>(a.input.data()), target = static_cast<const float *>(a.target.data());
    auto out = static_cast<float *>(const_cast<void *>(a.out.data()));
    if (!a.grad && attrs.reduction != 0) reduced<<<1,256,0,stream>>>(input,target,out,n,int(attrs.reduction));
    else if (n) {
      auto grad = a.grad ? static_cast<const float *>(a.grad->data()) : nullptr;
      auto blocks = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
      elementwise<<<blocks,256,0,stream>>>(input,target,grad,out,n,int(attrs.reduction));
    }
    auto status = cudaPeekAtLastError(); if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};
struct hygon_dtk_mse final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_mse::publish(sdk::Registry &registry) {
  auto id = std::string("hygon.dtk.mse:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
      int current=-1;
      if (!ctx.stream || ctx.device.type() != device || attrs.reduction < 0 || attrs.reduction > 2)
        return Support::No("Hygon MSE requires a live stream and valid reduction");
      for (const auto *tensor : {&a.input, &a.target, &a.out})
        if (tensor->device() != ctx.device || tensor->dtype() != DataType::kFloat32)
          return Support::No("Hygon MSE requires same-device FP32 tensors");
      if (a.grad && (a.grad->device() != ctx.device || a.grad->dtype() != DataType::kFloat32))
        return Support::No("Hygon MSE requires same-device FP32 gradient");
      if (!a.input.IsContiguous() || !a.target.IsContiguous() || !a.out.IsContiguous() ||
          (a.grad && !a.grad->IsContiguous()) || cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index())
        return Support::No("Hygon MSE requires contiguous FP32 tensors on the current device");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); }, device});
  registry.set_default<Contract>(device,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_mse)

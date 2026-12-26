#include <infini/ops/contracts/mse.h>

#include <cub/device/device_reduce.cuh>
#if __has_include(<cub/iterator/counting_input_iterator.cuh>)
#include <cub/iterator/counting_input_iterator.cuh>
#include <cub/iterator/transform_input_iterator.cuh>
#else
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Mse;
constexpr auto device = Device::Type::kNvidia;
constexpr int block_size = 256;

void check(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

struct SquareDifference {
  const float *input;
  const float *target;

  __host__ __device__ float operator()(int index) const {
    const float difference = input[index] - target[index];
    return difference * difference;
  }
};

#if __has_include(<cub/iterator/counting_input_iterator.cuh>)
using Indices = cub::CountingInputIterator<int>;
using Squares = cub::TransformInputIterator<float, SquareDifference, Indices>;
#else
using Indices = thrust::counting_iterator<int>;
using Squares = thrust::transform_iterator<SquareDifference, Indices, float, float>;
#endif

Squares squared_differences(const Contract::Args &args) {
  return Squares(Indices(0),
                 {static_cast<const float *>(args.input.data()), static_cast<const float *>(args.target.data())});
}

float *output(const Contract::Args &args) {
  return static_cast<float *>(const_cast<void *>(args.out.data()));
}

__global__ void elementwise(const float *input, const float *target, const float *grad,
                            float *out, int count, int reduction) {
  const float scale = reduction == 1 ? 2.0f / float(count) : 2.0f;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < std::size_t(count); i += blockDim.x * gridDim.x) {
    const float difference = input[i] - target[i];
    out[i] = grad ? scale * difference * grad[reduction == 0 ? i : 0] : difference * difference;
  }
}

__global__ void finish_reduction(float *out, int count, int reduction) {
  if (count == 0)
    *out = reduction == 1 ? nanf("") : 0.0f;
  else
    *out /= float(count);
}

class MsePlan final : public sdk::Implementation<Contract> {
public:
  MsePlan(const Contract::Args &args, const Contract::Attrs &attrs) {
    const auto count = static_cast<int>(args.input.numel());
    if (!args.grad && attrs.reduction != 0 && count != 0)
      check(cub::DeviceReduce::Sum(nullptr, workspace_size_, squared_differences(args), output(args), count),
            "query CUDA MSE workspace");
  }

  std::size_t workspace_size_in_bytes() const override { return workspace_size_; }

  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) override {
    const auto count = static_cast<int>(args.input.numel());
    const auto reduction = static_cast<int>(attrs.reduction);
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    if (!args.grad && reduction != 0) {
      if (count != 0) {
        auto bytes = workspace_size_;
        check(cub::DeviceReduce::Sum(ctx.workspace, bytes, squared_differences(args), output(args), count, stream),
              "reduce squared differences");
      }
      if (count == 0 || reduction == 1) {
        finish_reduction<<<1, 1, 0, stream>>>(output(args), count, reduction);
        check(cudaPeekAtLastError(), "finalize CUDA MSE reduction");
      }
      return;
    }
    if (count != 0) {
      const int blocks = std::min(1 + (count - 1) / block_size, 65535);
      elementwise<<<blocks, block_size, 0, stream>>>(
          static_cast<const float *>(args.input.data()), static_cast<const float *>(args.target.data()),
          args.grad ? static_cast<const float *>(args.grad->data()) : nullptr, output(args), count, reduction);
      check(cudaPeekAtLastError(), "launch CUDA MSE elementwise operation");
    }
  }

private:
  std::size_t workspace_size_ = 0;
};

struct nvidia_cuda_mse final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_mse::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cuda.mse";
  registry.add<Contract>({id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        if (args.input.dtype() != DataType::kFloat32 ||
            args.input.numel() > std::numeric_limits<int>::max() ||
            !args.input.IsContiguous() || !args.target.IsContiguous() || !args.out.IsContiguous() ||
            (args.grad && !args.grad->IsContiguous()))
          return Support::No("CUDA MSE requires contiguous FP32 tensors with up to INT_MAX elements");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<MsePlan>(args, attrs);
      }, device});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_mse)

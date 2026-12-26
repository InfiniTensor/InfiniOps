#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/div_tensor.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Op = contracts::DivTensor;
constexpr auto device = Device::Type::kHygon;

__global__ void divide(const float *input, const float *other, float *output,
                       std::size_t count, std::size_t width, bool row_broadcast) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x)
    output[i] = input[i] / other[row_broadcast ? i / width : i];
}

struct Impl final : sdk::Implementation<Op> {
  static std::string provider_id() { return std::string("hygon.dtk.div_tensor:").append(Op::hash); }

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!ctx.stream || ctx.device.type() != device)
      return Support::No("Hygon DivTensor requires a Hygon device and non-null stream");
    for (const auto *t : {&a.input, &a.other, &a.out})
      if (t->device() != ctx.device || t->dtype() != DataType::kFloat32 || !t->IsContiguous())
        return Support::No("Hygon DivTensor requires same-device contiguous FP32 tensors");
    if (a.input.shape() != a.out.shape())
      return Support::No("Hygon DivTensor requires input/output shapes to agree");
    if (a.other.numel() != 1 && a.other.shape() != a.out.shape()) {
      if (a.out.ndim() == 0 || a.other.ndim() != a.out.ndim() || a.other.size(a.other.ndim() - 1) != 1)
        return Support::No("Hygon DivTensor supports a scalar, equal shapes or one divisor per last-axis row");
      for (std::size_t i = 0; i + 1 < a.out.ndim(); ++i)
        if (a.other.size(i) != a.out.size(i))
          return Support::No("Hygon DivTensor row-divisor prefix shape mismatch");
    }
    if (a.out.numel() > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float))
      return Support::No("Hygon DivTensor exceeds addressable range");
    int current = -1;
    cudaDeviceProp props{};
    if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index() ||
        cudaGetDeviceProperties(&props, current) != cudaSuccess ||
        props.maxThreadsPerBlock < 256 || props.maxGridSize[0] <= 0)
      return Support::No("Hygon DivTensor requires valid active-device launch limits");
    return Support::Yes();
  }

  Impl(const Context &ctx, const Args &, const Attrs &) {
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, ctx.device.index()) != cudaSuccess || props.maxGridSize[0] <= 0)
      throw std::invalid_argument("Hygon DivTensor device launch properties unavailable");
    max_blocks_ = static_cast<unsigned>(std::min(props.maxGridSize[0], 65535));
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto count = a.out.numel();
    if (!count) return;
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(1 + (count - 1) / 256, max_blocks_));
    // A scalar broadcasts over the complete output, including rank-zero inputs.
    const auto width = a.other.numel() == 1 ? count : a.out.size(-1);
    divide<<<blocks, 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
        static_cast<const float *>(a.input.data()), static_cast<const float *>(a.other.data()),
        static_cast<float *>(const_cast<void *>(a.out.data())), count,
        width, a.other.shape() != a.out.shape());
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("Hygon DivTensor launch: ") + cudaGetErrorString(status));
  }

private:
  unsigned max_blocks_;
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Impl)

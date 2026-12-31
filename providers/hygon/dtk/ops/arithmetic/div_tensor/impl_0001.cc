#include <infini/ops/detail/device_properties.h>
#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/div_tensor.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Op = contracts::DivTensor;
constexpr auto device = Device::Type::kHygon;

template <bool RowDivisor>
__global__ void divide(const float *input, const float *other, float *output,
                       std::size_t count, std::size_t width) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x)
    output[i] = input[i] / other[RowDivisor ? i / width : i];
}

struct Axis {
  std::size_t extent, input, other, out;
};

template <std::size_t Capacity>
struct Layout {
  Axis axes[Capacity];
  unsigned rank;
};

template <std::size_t Capacity>
__global__ void divide_strided(const float *input, const float *other, float *output,
                               std::size_t count, Layout<Capacity> layout) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    std::size_t remaining = i, left = 0, right = 0, dst = 0;
    for (unsigned d = 0; d < layout.rank; ++d) {
      const auto &axis = layout.axes[d];
      const auto next = d + 1 == layout.rank ? 0 : remaining / axis.extent;
      const auto coord = remaining - next * axis.extent;
      left += coord * axis.input;
      right += coord * axis.other;
      dst += coord * axis.out;
      remaining = next;
    }
    output[dst] = input[left] / other[right];
  }
}

std::size_t broadcast_stride(const Tensor &t, std::size_t from_right) {
  if (from_right >= t.ndim()) return 0;
  const auto d = t.ndim() - 1 - from_right;
  return t.size(d) == 1 ? 0 : static_cast<std::size_t>(t.stride(d));
}

template <std::size_t Capacity>
Layout<Capacity> layout_for(const Op::Args &a) {
  Layout<Capacity> layout{};
  for (std::size_t j = 0; j < a.out.ndim(); ++j) {
    const auto d = a.out.ndim() - 1 - j;
    if (a.out.size(d) == 1) continue;
    layout.axes[layout.rank++] = {a.out.size(d), broadcast_stride(a.input, j),
                                  broadcast_stride(a.other, j), static_cast<std::size_t>(a.out.stride(d))};
  }
  return layout;
}

struct Impl final : sdk::Implementation<Op> {
  static std::string provider_id() { return std::string("hygon.dtk.div_tensor:").append(Op::hash); }

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!ctx.stream || ctx.device.type() != device)
      return Support::No("Hygon DivTensor requires a Hygon device and non-null stream");
    for (const auto *t : {&a.input, &a.other, &a.out})
      if (t->device() != ctx.device || t->dtype() != DataType::kFloat32)
        return Support::No("Hygon DivTensor requires same-device FP32 tensors");
    if (a.out.numel() > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float))
      return Support::No("Hygon DivTensor exceeds addressable range");
    int current = -1;
    device_properties::LaunchLimits<cudaDeviceProp> props{};
    if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index() ||
        !device_properties::read(props, current, cudaGetDeviceProperties, cudaSuccess) ||
        props.maxThreadsPerBlock < 256 || props.maxGridSize[0] <= 0)
      return Support::No("Hygon DivTensor requires valid active-device launch limits");
    return Support::Yes();
  }

  Impl(const Context &ctx, const Args &a, const Attrs &) {
    device_properties::LaunchLimits<cudaDeviceProp> props{};
    if (!device_properties::read(props, ctx.device.index(), cudaGetDeviceProperties, cudaSuccess) || props.maxGridSize[0] <= 0)
      throw std::invalid_argument("Hygon DivTensor device launch properties unavailable");
    max_blocks_ = static_cast<unsigned>(std::min(props.maxGridSize[0], 65535));
    if (!a.out.numel() || !a.out.IsContiguous() || !a.input.IsContiguous() ||
        !a.other.IsContiguous() || a.input.numel() != a.out.numel()) return;
    // The contract has already checked the broadcast. Equal counts exclude
    // expansion, and a single trailing expansion gives one divisor per row.
    if (a.other.numel() == a.out.numel()) {
      path_ = Path::Linear;
    } else if (a.other.numel() == 1) {
      // A scalar divisor spans the entire contiguous output as one row.
      width_ = a.out.numel();
      path_ = Path::Row;
    } else if (a.out.ndim() && (!a.other.ndim() || a.other.size(a.other.ndim() - 1) == 1)) {
      width_ = a.out.size(a.out.ndim() - 1);
      if (a.other.numel() == a.out.numel() / width_) path_ = Path::Row;
    }
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto count = a.out.numel();
    if (!count) return;
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(1 + (count - 1) / 256, max_blocks_));
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const auto *input = static_cast<const float *>(a.input.data());
    const auto *other = static_cast<const float *>(a.other.data());
    auto *out = static_cast<float *>(const_cast<void *>(a.out.data()));
    if (path_ == Path::Linear) {
      divide<false><<<blocks, 256, 0, stream>>>(input, other, out, count, 1);
    } else if (path_ == Path::Row) {
      divide<true><<<blocks, 256, 0, stream>>>(input, other, out, count, width_);
    } else if (a.out.ndim() <= 8) {
      divide_strided<<<blocks, 256, 0, stream>>>(input, other, out, count, layout_for<8>(a));
    } else {
      // Every retained extent is at least two and the contract checks numel.
      constexpr auto max_axes = std::numeric_limits<std::size_t>::digits;
      divide_strided<<<blocks, 256, 0, stream>>>(input, other, out, count, layout_for<max_axes>(a));
    }
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("Hygon DivTensor launch: ") + cudaGetErrorString(status));
  }

private:
  enum class Path { Linear, Row, Strided };
  Path path_ = Path::Strided;
  std::size_t width_ = 1;
  unsigned max_blocks_;
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Impl)

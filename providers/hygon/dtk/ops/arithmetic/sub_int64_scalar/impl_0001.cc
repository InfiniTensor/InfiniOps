#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/sub_int64_scalar.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Op = contracts::SubInt64Scalar;
constexpr auto device = Device::Type::kHygon;

__global__ void kernel(const std::uint64_t *a, std::uint64_t *o, std::size_t n, std::uint64_t v) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    o[i] = a[i] - v;
  }
}

struct Impl final : sdk::Implementation<Op> {
  static std::string provider_id() { return std::string("hygon.dtk.sub_int64_scalar:").append(Op::hash); }

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    int current = -1;
    if (ctx.device.type() != device || !ctx.stream || a.out.device() != ctx.device || !a.out.IsContiguous() ||
        a.out.numel() > std::numeric_limits<std::ptrdiff_t>::max() / 8 ||
        a.input.device() != ctx.device || !a.input.IsContiguous() ||
        cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index())
      return Support::No("Hygon sub_int64_scalar requires contiguous tensors on the active device and stream");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    auto n = a.out.numel();
    if (!n) return;
    auto blocks = static_cast<unsigned>(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
        static_cast<const std::uint64_t *>(a.input.data()),
        static_cast<std::uint64_t *>(const_cast<void *>(a.out.data())), n, static_cast<std::uint64_t>(attrs.value));
    auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Impl)

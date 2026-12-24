#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/mul_scalar.h>
#include "../../../stream_context.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Op = contracts::MulScalar;
constexpr auto device = Device::Type::kMetax;
constexpr unsigned threads = 256;

__global__ void multiply(const float *input, float *out, std::size_t count, float factor) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * blockDim.x)
    out[i] = input[i] * factor;
}

struct Impl final : sdk::Implementation<Op> {
  static constexpr sdk::source::DeviceDefault registration{"metax.maca.mul_scalar", device};

  static Support supports(const Context &ctx, const Args &args, const Attrs &attrs) {
    if (!metax::owns_stream(ctx) || args.input.device() != ctx.device || args.out.device() != ctx.device ||
        !args.input.IsContiguous() || !args.out.IsContiguous() || args.input.dtype() != DataType::kFloat32 ||
        args.out.dtype() != DataType::kFloat32 || args.input.shape() != args.out.shape() ||
        !std::isfinite(static_cast<float>(attrs.alpha)) ||
        args.out.numel() > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float) ||
        reinterpret_cast<std::uintptr_t>(args.input.data()) % alignof(float) ||
        reinterpret_cast<std::uintptr_t>(args.out.data()) % alignof(float))
      return Support::No("MetaX MulScalar requires aligned contiguous FP32, a finite scalar and an owning stream");
    return Support::Yes();
  }

  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    const auto count = args.out.numel();
    if (!count) return;
    const auto grid = unsigned(std::min<std::size_t>(1 + (count - 1) / threads, 65535));
    multiply<<<grid, threads, 0, static_cast<mcStream_t>(ctx.stream)>>>(
        static_cast<const float *>(args.input.data()),
        static_cast<float *>(const_cast<void *>(args.out.data())), count, float(attrs.alpha));
    const auto error = mcPeekAtLastError();
    if (error != mcSuccess) throw std::runtime_error(mcGetErrorString(error));
  }
};
} // namespace

INFINIOPS_REGISTER_IMPL_PRIMARY(Impl)

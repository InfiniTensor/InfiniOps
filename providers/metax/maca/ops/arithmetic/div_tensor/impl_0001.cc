#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/div_tensor.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <algorithm>
#include <limits>

namespace {
using namespace infini::ops;
using Op = contracts::DivTensor;
constexpr auto device = Device::Type::kMetax;

struct Geometry {
  std::size_t shape[4], input_stride[4], other_stride[4];
};

__global__ void kernel(const float *input, const float *other, float *out, std::size_t n, Geometry g) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    auto rem = i;
    std::size_t a = 0, b = 0;
    for (int j = 3; j >= 0; --j) {
      auto coord = rem % g.shape[j];
      rem /= g.shape[j];
      a += coord * g.input_stride[j];
      b += coord * g.other_stride[j];
    }
    out[i] = input[a] / other[b];
  }
}

struct Impl final : sdk::Implementation<Op> {
  static std::string provider_id() { return std::string("metax.maca.div_tensor:").append(Op::hash); }

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    int current = -1;
    mcCtx_t active{};
    if (ctx.device.type() != device || a.input.dtype() != DataType::kFloat32 || a.out.ndim() > 4 ||
        !a.input.IsContiguous() || !a.other.IsContiguous() || !a.out.IsContiguous() ||
        a.out.numel() > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float) ||
        mcGetDevice(&current) != mcSuccess || current != ctx.device.index() ||
        mcCtxGetCurrent(&active) != mcSuccess || !active)
      return Support::No("MetaX DivTensor requires contiguous FP32 operands, broadcast rank <=4 and active device");
    if (ctx.stream) {
      mcCtx_t owner{};
      if (mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream), &owner) != mcSuccess || owner != active)
        return Support::No("MetaX DivTensor requires a stream on the active context");
    }
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto n = a.out.numel();
    if (!n) return;
    Geometry g{{1, 1, 1, 1}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    auto rank = a.out.ndim();
    for (std::size_t i = 0; i < rank; ++i) {
      auto j = 4 - rank + i;
      g.shape[j] = a.out.size(i);
      auto ip = rank - a.input.ndim(), op = rank - a.other.ndim();
      if (i >= ip && a.input.size(i - ip) != 1) g.input_stride[j] = a.input.stride(i - ip);
      if (i >= op && a.other.size(i - op) != 1) g.other_stride[j] = a.other.stride(i - op);
    }
    auto blocks = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    kernel<<<blocks, 256, 0, static_cast<mcStream_t>(ctx.stream)>>>(
        static_cast<const float *>(a.input.data()), static_cast<const float *>(a.other.data()),
        static_cast<float *>(const_cast<void *>(a.out.data())), n, g);
    auto status = mcPeekAtLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Impl)

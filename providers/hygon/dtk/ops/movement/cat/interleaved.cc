#include <infini/ops/contracts/cat.h>
#include <infini/ops/online.h>
#include <cuda_runtime.h>
#include <limits>

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;

// A is dense [H,T,W]. B views [T,H,2W] at either half's storage offset.
// Width and all indices below are in 16-byte words, not elements.
__global__ void join_heads(uint4 *out, const uint4 *a, const uint4 *b,
                           unsigned rows, unsigned shift) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned width = 1u << shift;
  if (i >= rows * width) return;
  const unsigned t = i >> shift, col = i & (width - 1);
  const unsigned h = blockIdx.y, row = h * rows + t;
  const auto x = a[row * width + col];
  const auto y = b[(t * gridDim.y + h) * (2 * width) + col];
  out[row * (2 * width) + col] = x;
  out[row * (2 * width) + width + col] = y;
}

struct Interleaved final : sdk::Implementation<contracts::Cat> {
  static constexpr unsigned pack = sizeof(uint4) / sizeof(std::uint16_t);

  static Support supports(const Context &ctx, const Args &args, const Attrs &attrs) {
    const auto &out = args.out;
    if (args.inputs.size() != 2 || out.ndim() != 4 || out.size(0) != 1 ||
        (attrs.dim != -1 && attrs.dim != 3) || out.dtype() != DataType::kBFloat16 ||
        !out.IsContiguous() || out.size(1) > 65535 || out.size(2) < 2 || !out.numel() ||
        out.numel() > std::numeric_limits<unsigned>::max() / out.element_size())
      return Support::No("interleaved Cat requires a nonempty BF16 last-axis pair on a bounded grid");
    const auto &a = args.inputs[0];
    const auto &b = args.inputs[1];
    const auto width = a.size(3), words = width / pack;
    if (!a.IsContiguous() || width != b.size(3) || width % pack || (words & (words - 1)) ||
        b.stride(3) != 1 || std::size_t(b.stride(2)) != out.size(1) * out.size(3) ||
        (out.size(1) > 1 && std::size_t(b.stride(1)) != out.size(3)))
      return Support::No("interleaved Cat requires equal power-of-two packet rows and token-major right input");
    for (const auto *t : {&a, &b, &out})
      if (!t->data() || reinterpret_cast<std::uintptr_t>(t->data()) % sizeof(uint4))
        return Support::No("interleaved Cat requires aligned storage");
    int current = -1, owner = -1;
    if (!ctx.stream || infini::rt::runtime_device_type() != Device::Type::kHygon ||
        cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index() ||
        hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != current)
      return Support::No("interleaved Cat requires an active DTK stream");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &args, const Attrs &) override {
    const auto &a = args.inputs[0];
    const unsigned rows = a.size(2), words = a.size(3) / pack;
    constexpr unsigned threads = 128;
    const dim3 grid((rows * words - 1) / threads + 1, unsigned(a.size(1)));
    auto check = [] {
      const auto status = cudaGetLastError();
      if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    };
    check();
    join_heads<<<grid, threads, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
        static_cast<uint4 *>(const_cast<void *>(args.out.data())),
        static_cast<const uint4 *>(a.data()), static_cast<const uint4 *>(args.inputs[1].data()),
        rows, __builtin_ctz(words));
    check();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(CANDIDATE, Interleaved)

#include "../../cuda/common/active_stream.h"
#include <infini/ops/contracts/rms_norm.h>

#include <cuda_runtime.h>
#include <flashinfer/norm.cuh>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Op = contracts::RmsNorm;
constexpr auto device = Device::Type::kNvidia;
constexpr uint32_t max_width = 65536;
constexpr uint32_t tile_bytes = 256 * 1024;
static_assert(tile_bytes >= max_width * sizeof(float));

void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("FlashInfer RMSNorm: ") +
                             cudaGetErrorString(status));
}

Support supports(const Context &ctx, const Op::Args &a, const Op::Attrs &) {
  const auto type = a.input.dtype();
  if (ctx.device.type() != device || a.weight.dtype() != type ||
      (type != DataType::kFloat16 && type != DataType::kBFloat16 &&
       type != DataType::kFloat32))
    return Support::No("FlashInfer RMSNorm requires matching NVIDIA FP16, BF16 or FP32");
  if (!nvidia::owns_stream(ctx))
    return Support::No("FlashInfer RMSNorm requires a stream owned by the active CUDA context");

  // Bound both grid.x and the uint32_t row products inside RMSNormKernel.
  const auto width = a.input.size(-1);
  const auto heads = a.input.ndim() == 3 ? a.input.size(1) : 1;
  if (width > max_width || (heads && a.input.size(0) > INT32_MAX / heads))
    return Support::No("FlashInfer RMSNorm width or grid exceeds supported range");
  if (!heads || !a.input.size(0)) return Support::Yes();
  const auto bytes = rules::rms_detail::element_bytes(type);
  for (const Tensor *t : {&a.input, &a.out}) {
    if (rules::rms_detail::span(*t) / bytes > UINT32_MAX)
      return Support::No("FlashInfer RMSNorm exceeds 32-bit indexing");
  }

  // Recheck scratch alongside live data. Invalid bindings must miss before
  // the first launch, including when a disjoint plan rebinds in-place.
  if (ctx.workspace && a.input.data() && a.input.data() == a.out.data()) {
    const auto base = reinterpret_cast<uintptr_t>(ctx.workspace);
    const auto size = ctx.workspace_size_in_bytes;
    if (base % bytes || size > UINTPTR_MAX - base)
      return Support::No("FlashInfer RMSNorm invalid workspace range");
    for (const Tensor *t : {&a.input, &a.weight}) {
      if (!t->data()) continue;
      const auto ptr = reinterpret_cast<uintptr_t>(t->data());
      if (ptr <= base ? base - ptr < rules::rms_detail::span(*t) : ptr - base < size)
        return Support::No("FlashInfer RMSNorm workspace overlaps tensor storage");
    }
  }
  return Support::Yes();
}

// Use the public header kernel directly. A scalar specialization handles
// addresses rebound without the alignment assumed by the vector launcher.
template <unsigned Vec, class T>
void submit(cudaStream_t stream, T *x, T *w, T *y, uint32_t rows,
            uint32_t width, uint32_t xs, uint32_t ys, float eps) {
  const unsigned warps = std::min(8u, (width / Vec + 31u) / 32u);
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(rows);
  config.blockDim = dim3(32, warps);
  config.dynamicSmemBytes = warps * sizeof(float);
  config.stream = stream;
  check(cudaLaunchKernelEx(&config, flashinfer::norm::RMSNormKernel<Vec, T>,
                           x, w, y, width, xs, ys, 0.f, eps));
}

class FlashRms final : public sdk::Implementation<Op> {
  uint32_t groups_ = 0, rows_ = 0, width_, xs_ = 0, ys_ = 0, tile_ = 0;
  std::size_t row_bytes_;

public:
  explicit FlashRms(const Args &a) {
    const auto &x = a.input;
    const auto &y = a.out;
    width_ = x.size(-1);
    row_bytes_ = width_ * rules::rms_detail::element_bytes(x.dtype());
    const auto heads = x.ndim() == 3 ? x.size(1) : 1;
    if (!x.size(0) || !heads) return;
    const auto packed_heads = [heads](const Tensor &t) {
      return static_cast<std::size_t>(t.stride(0)) == heads * t.stride(1);
    };
    const bool flat = x.ndim() == 2 || (packed_heads(x) && packed_heads(y));
    groups_ = flat ? 1 : x.size(0);
    rows_ = flat ? x.size(0) * heads : heads;
    xs_ = rows_ > 1 ? x.stride(-2) : width_;
    ys_ = rows_ > 1 ? y.stride(-2) : width_;
    // Addresses can become identical after preparation. Reserve a bounded
    // output tile only for layouts where exact alias is possible.
    if (x.strides() == y.strides())
      tile_ = std::min<uint32_t>(rows_, ys_ == width_ ? tile_bytes / row_bytes_ : 1);
  }

  std::size_t workspace_size_in_bytes() const override { return tile_ * row_bytes_; }

  template <class T>
  void run(const Context &ctx, const Args &a, float eps) const {
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto out = a.out;
    auto *input = static_cast<T *>(const_cast<void *>(a.input.data()));
    auto *weight = static_cast<T *>(const_cast<void *>(a.weight.data()));
    auto *output = static_cast<T *>(out.data());
    const bool alias = input == output;
    for (uint32_t g = 0; g < groups_; ++g) {
      auto *x = input + g * a.input.stride(0);
      auto *y = output + g * a.out.stride(0);
      for (uint32_t start = 0; start < rows_;) {
        const auto count = alias ? std::min(tile_, rows_ - start) : rows_;
        auto *src = x + start * xs_;
        auto *dst = y + start * ys_;
        // The library declares restrict pointers. Never submit an in-place
        // pair, even when all input reads appear to precede output writes.
        auto *target = alias ? static_cast<T *>(ctx.workspace) : dst;
        const auto pitch = alias ? width_ : ys_;
        constexpr unsigned vec = 16 / sizeof(T);
        const auto addresses = reinterpret_cast<uintptr_t>(src) |
                               reinterpret_cast<uintptr_t>(weight) |
                               reinterpret_cast<uintptr_t>(target);
        if (!(addresses % 16) && !(width_ % vec) && !(xs_ % vec) && !(pitch % vec))
          submit<vec>(stream, src, weight, target, count, width_, xs_, pitch, eps);
        else
          submit<1>(stream, src, weight, target, count, width_, xs_, pitch, eps);
        if (alias)
          check(cudaMemcpyAsync(dst, target, count * row_bytes_,
                                cudaMemcpyDeviceToDevice, stream));
        start += count;
      }
    }
  }

  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    if (!groups_ || !rows_) return;
    switch (a.input.dtype()) {
    case DataType::kFloat16: return run<half>(ctx, a, attrs.eps);
    case DataType::kBFloat16: return run<__nv_bfloat16>(ctx, a, attrs.eps);
    case DataType::kFloat32: return run<float>(ctx, a, attrs.eps);
    default: throw std::logic_error("unqualified FlashInfer RMSNorm type");
    }
  }
};

struct nvidia_flashinfer_rms_norm {
  static void publish(sdk::Registry &registry);
};

void nvidia_flashinfer_rms_norm::publish(sdk::Registry &registry) {
  registry.add_variant<Op>({
      "nvidia.flashinfer.rms_norm", Op::hash, supports,
      [](const Context &, const Op::Args &a, const Op::Attrs &) {
        return std::make_unique<FlashRms>(a);
      }, device});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_flashinfer_rms_norm)

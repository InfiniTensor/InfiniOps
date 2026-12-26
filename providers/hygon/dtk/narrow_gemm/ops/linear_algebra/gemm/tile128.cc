#include <infini/ops/contracts/gemm.h>
#include <infini/ops/online.h>
#include "../../submit.h"
#include <cuda_runtime_api.h>
#include <cstring>
#include <limits>

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
// DTK 26.04 gfx936 MT128x128x16, GSU1. Preserve the ordinary NN operand
// order, scalar policy and FP32 compute type. No temporary output or split K.
struct Tile128 final : sdk::Implementation<contracts::Gemm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (ctx.device.type() != Device::Type::kHygon || !ctx.stream ||
        v.trans_a.value_or(0) || v.trans_b.value_or(0) || v.alpha.value_or(1.f) != 1.f ||
        v.allow_reduced_precision_reduction || !v.allow_split_k)
      return Support::No("requires NN with unit alpha on an explicit DTK stream");
    for (auto *t : {&a.a, &a.b, &a.y})
      if (t->ndim() != 3 || t->device() != ctx.device || t->dtype() != DataType::kFloat32 ||
          !t->data() || reinterpret_cast<std::uintptr_t>(t->data()) % 16 ||
          t->numel() > std::numeric_limits<int>::max())
        return Support::No("requires aligned FP32 batches with 32-bit indexing");
    const auto h = a.y.size(0), m = a.y.size(1), n = a.y.size(2), k = a.a.size(2);
    // Small output grids with long reductions can use a different DTK
    // reduction order. Stay within the measured range of up to 256 depth
    // tiles, with at least 128 independent blocks.
    if (h < 8 || h > 65535 || m % 128 || k % 32 || n <= 64 || n > 128 || n % 8 ||
        h * m < 128 * 128 || k / 16 > 256 ||
        a.a.size(0) != h || a.b.size(0) != h || !a.a.IsContiguous() || !a.y.IsContiguous())
      return Support::No("requires full row tiles and a single wide column tile");
    using Stride = Tensor::Stride;
    const bool interleaved = a.b.stride(0) == Stride(n) && a.b.stride(1) == Stride(h * n) &&
                             a.b.stride(2) == 1;
    if (!a.b.IsContiguous() && !interleaved)
      return Support::No("expected packed or token-major right operand");
    int current = -1, owner = -1;
    cudaDeviceProp props{};
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    cudaStreamCaptureStatus capture{};
    if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index() ||
        hipStreamGetDevice(stream, &owner) != 0 || owner != current ||
        cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone ||
        cudaGetDeviceProperties(&props, current) != cudaSuccess)
      return Support::No("requires an active gfx936 device and matching uncaptured stream");
    const auto *arch = std::strstr(props.name, "gfx936");
    if (!arch || (arch[6] && arch[6] != ':'))
      return Support::No("requires gfx936");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    hygon::submit_tile128(ctx.device.index(), ctx.stream, a.a.data(), a.b.data(),
                          const_cast<void *>(a.y.data()), a.y.size(0), a.y.size(1),
                          a.a.size(2), a.y.size(2), a.b.stride(1), a.b.stride(0));
  }
};
} // namespace
INFINIOPS_IMPLEMENTATION(CANDIDATE, Tile128)

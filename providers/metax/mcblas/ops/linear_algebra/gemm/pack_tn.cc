#include <infini/ops/contracts/gemm.h>
#include <infini/ops/online.h>

#include "../../../../maca/common/primary_handle.h"
#include "../../../../maca/gemm/submission.h"
#include "../../../../maca/stream_context.h"

#include <cstdint>
#include <cstring>
#include <limits>

namespace {
using namespace infini::ops;
using metax::check_gemm_status;
using Word = std::uint32_t;

// A private handle never changes the math policy on the default provider.
struct StrictBlas {
  using Handle = mcblasHandle_t;
  static constexpr const char *name = "packed BMM";
  static constexpr auto success = MCBLAS_STATUS_SUCCESS;
  static constexpr auto create = mcblasCreate;
  static constexpr auto destroy = mcblasDestroy;
};

// [rows, batch, K] -> [batch, rows, K]. Both operands share one launch.
// The supported K granularity makes every row a whole number of vectors.
template<class T>
__global__ void pack_pair(const T *a, const T *b, T *dst, int batch, int m, int n, int width) {
  const int rows = blockIdx.y ? n : m;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= batch * rows * width) return;
  const int t = i / width;
  const int src = (t % rows * batch + t / rows) * width + i % width;
  dst[(blockIdx.y ? batch * m * width : 0) + i] = (blockIdx.y ? b : a)[src];
}

// Dense B [batch,K,N] -> [batch,N,K], or interleaved B -> dense for
// unaligned outputs where the vendor's TN kernel is expensive.
template<bool Interleaved>
__global__ void transpose_b(const Word *src, Word *dst, int batch, int n, int k) {
  __shared__ Word tile[32][33];
  const int h = blockIdx.z, col = blockIdx.x * 32, row = blockIdx.y * 32;
  const int x = threadIdx.x;
#pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8) {
    if constexpr (Interleaved) {
      if (col + x < k) tile[y][x] = src[((row + y) * batch + h) * k + col + x];
    } else if (row + y < k) {
      tile[y][x] = src[(h * k + row + y) * n + col + x];
    }
  }
  __syncthreads();
#pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8) {
    if constexpr (Interleaved) {
      if (col + y < k) dst[(h * k + col + y) * n + row + x] = tile[x][y];
    } else if (row + x < k) {
      dst[(h * n + col + y) * k + row + x] = tile[x][y];
    }
  }
}

void check_launch() {
  const auto status = mcPeekAtLastError();
  if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
}

struct PackTN final : sdk::Implementation<contracts::Gemm> {
  static bool dense(const Args &a, const Attrs &v) {
    return !v.trans_b.value_or(0) && a.a.IsContiguous() && a.b.IsContiguous();
  }

  static std::size_t bytes(const Args &a, const Attrs &v) {
    return sizeof(float) * (a.b.numel() + (dense(a, v) ? 0 : a.a.numel()));
  }

  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (!v.full_fp32 || v.allow_reduced_precision_reduction || !v.allow_split_k ||
        v.trans_a.value_or(0) || v.alpha.value_or(1.f) != 1.f ||
        a.a.ndim() != 3 || a.b.ndim() != 3 || a.y.ndim() != 3 || !a.y.IsContiguous() ||
        a.a.dtype() != DataType::kFloat32 || a.b.dtype() != a.a.dtype() || a.y.dtype() != a.a.dtype())
      return Support::No("packed BMM requires strict FP32, unscaled, non-transposed A");
    const auto batch = a.y.size(0), m = a.y.size(1), n = a.y.size(2), k = a.a.size(2);
    constexpr auto limit = std::numeric_limits<int>::max();
    // NN and TN use different reduction trees for some K ranges on C500.
    // Irregular tile grids also changed the FP32 result in paired tests.
    // Only admit balanced power-of-two grids within the measured range.
    const auto tiled = [](std::size_t extent) {
      return extent >= 256 && extent <= 4096 && !(extent & (extent - 1));
    };
    if (k < 64 || k > 96 || k % 8)
      return Support::No("packed BMM requires a qualified FP32 reduction width");
    if (batch < 2 || batch > 65535 || !tiled(m) || !tiled(n) ||
        std::max(m, n) > 2 * std::min(m, n) || a.y.numel() > limit ||
        a.a.numel() > limit / 2 || a.b.numel() > limit / 2 ||
        a.a.size(0) != batch || a.b.size(0) != batch)
      return Support::No("packed BMM requires complete tiles, bounded strides and no broadcast");
    if (!dense(a, v)) {
      const int r = v.trans_b.value_or(0) ? 1 : 2;
      const auto pitch = static_cast<Tensor::Stride>(batch * k);
      if (a.a.stride(0) != Tensor::Stride(k) || a.a.stride(1) != pitch || a.a.stride(2) != 1 ||
          a.b.stride(0) != Tensor::Stride(k) || a.b.stride(r) != pitch || a.b.stride(3 - r) != 1)
        return Support::No("packed BMM requires dense NN or compact batch-interleaved rows");
    }
    // Online replacement must never introduce an allocation or make an
    // otherwise valid default fail. Recheck the live scratch on every call.
    const auto scratch = reinterpret_cast<std::uintptr_t>(ctx.workspace);
    const auto required = bytes(a, v);
    constexpr auto end = std::numeric_limits<std::uintptr_t>::max();
    if (!scratch || scratch % alignof(float) || ctx.workspace_size_in_bytes < required ||
        scratch > end - required)
      return Support::No("packed BMM needs supplied aligned scratch");
    for (auto *t : {&a.a, &a.b, &a.y}) {
      const auto p = reinterpret_cast<std::uintptr_t>(t->data());
      const auto size = t->numel() * sizeof(float);
      if (!p || p % alignof(float) || p > end - size || (scratch < p + size && p < scratch + required))
        return Support::No("packed BMM requires aligned tensors disjoint from scratch");
    }
    int ordinal = -1, version = 0;
    mcDeviceProp_t props{};
    if (ctx.device.type() != Device::Type::kMetax || mcGetDevice(&ordinal) != mcSuccess ||
        ordinal != ctx.device.index() || (ctx.stream && !metax::owns_stream(ctx)) ||
        mcRuntimeGetVersion(&version) != mcSuccess || version != 3050 ||
        mcGetDeviceProperties(&props, ordinal) != mcSuccess || std::strcmp(props.name, "MetaX C500") ||
        !metax::is_active_primary<StrictBlas>(ordinal, metax::current_context()))
      return Support::No("packed BMM requires the validated C500 runtime and primary context");
    return Support::Yes();
  }

  PackTN(const Context &, const Args &a, const Attrs &v)
      : owner(metax::current_context()), required(bytes(a, v)), packed(dense(a, v)) {}
  std::size_t workspace_size_in_bytes() const override { return required; }
  Support binding_support(const Context &) const override {
    return metax::current_context() == owner ? Support::Yes() : Support::No("packed BMM context changed");
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto handle = metax::primary_handle<StrictBlas>(ctx.device.index(), owner);
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    metax::GemmSubmission::bind_stream(handle, stream);
    check_gemm_status(mcblasSetMathMode(handle, MCBLAS_PEDANTIC_MATH), "setting packed BMM precision");
    mcblasMath_t actual{};
    check_gemm_status(mcblasGetMathMode(handle, &actual), "checking packed BMM precision");
    if (actual != MCBLAS_PEDANTIC_MATH) throw std::runtime_error("strict FP32 unavailable");

    const int batch = a.y.size(0), m = a.y.size(1), n = a.y.size(2), k = a.a.size(2);
    const bool tn = reinterpret_cast<std::uintptr_t>(a.y.data()) % 256 == 0;
    auto *dst = static_cast<Word *>(ctx.workspace);
    const auto *left = packed ? static_cast<const Word *>(a.a.data()) : dst;
    auto *right = packed ? dst : dst + a.a.numel();
    const auto *b = static_cast<const Word *>(a.b.data());
    check_launch();
    if (!packed) {
      const auto launch = [&](auto word) {
        using T = decltype(word);
        const int width = k / (sizeof(T) / sizeof(float));
        const int count = batch * std::max(m, n) * width;
        pack_pair<<<dim3((count + 255) / 256, tn ? 2 : 1), 256, 0, stream>>>(
            static_cast<const T *>(a.a.data()), static_cast<const T *>(a.b.data()),
            static_cast<T *>(ctx.workspace), batch, m, n, width);
      };
      const auto addresses = reinterpret_cast<std::uintptr_t>(a.a.data()) |
          reinterpret_cast<std::uintptr_t>(b) | reinterpret_cast<std::uintptr_t>(dst);
      if (addresses % sizeof(uint4) == 0) launch(uint4{});
      else launch(Word{});
      check_launch();
      if (!tn)
        transpose_b<true><<<dim3((k + 31) / 32, n / 32, batch), dim3(32, 8), 0, stream>>>(
            b, right, batch, n, k);
    } else if (tn) {
      transpose_b<false><<<dim3(n / 32, (k + 31) / 32, batch), dim3(32, 8), 0, stream>>>(
          b, right, batch, n, k);
    }
    check_launch();
    const float one = 1.f, zero = 0.f;
    check_gemm_status(mcblasGemmStridedBatchedEx(
        handle, tn ? MCBLAS_OP_T : MCBLAS_OP_N, MCBLAS_OP_N, n, m, k, &one,
        packed && !tn ? b : right, MACA_R_32F, tn ? k : n, n * k,
        left, MACA_R_32F, k, m * k, &zero, const_cast<void *>(a.y.data()),
        MACA_R_32F, n, m * n, batch, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT),
        "submitting packed BMM");
  }

private:
  const metax::ContextIdentity owner;
  const std::size_t required;
  const bool packed;
};
} // namespace

INFINIOPS_IMPLEMENTATION(CANDIDATE, PackTN)

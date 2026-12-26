#include <cuda_runtime.h>
#include <cstdint>
#include "../../../../../common/gpu/gemm.h"

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
namespace k2560 {
constexpr int width = 2560;
constexpr int rank = 8;

// One lane owns one whole dot product. Unrolling exposes independent loads
// without partitioning K or changing the FP32 dependency chain.
template <bool Transposed>
__global__ void project_2560(const BFloat *x, const BFloat *w, BFloat *y, int rows) {
  const int row = blockIdx.x * 8 + threadIdx.y;
  const int col = threadIdx.x;
  if (row >= rows) return;
  float sum = 0.f;
#pragma unroll 32
  for (int k = 0; k < width; ++k) {
    const int index = Transposed ? col * width + k : k * rank + col;
    // Match the generic DTK FMA even when rounding the product alone would overflow.
    sum = __builtin_fmaf(float(x[row * width + k]), float(w[index]), sum);
  }
  y[row * rank + col] = BFloat(sum);
}

enum class Layout { Other, Rows, Columns };

struct StridedGemm final : sdk::Implementation<contracts::Gemm> {
  static Layout projection(const Args &args, const Attrs &attrs) {
    const auto &a = args.a, &b = args.b, &y = args.y;
    if (!attrs.allow_reduced_precision_reduction || !attrs.allow_split_k ||
        attrs.trans_a.value_or(0) || attrs.alpha.value_or(1.f) != 1.f ||
        a.dtype() != DataType::kBFloat16 || b.dtype() != a.dtype() || y.dtype() != a.dtype() ||
        a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2 ||
        a.size(1) != width || y.size(1) != rank || y.size(0) < 256 || y.size(0) > 384 ||
        a.stride(1) != 1 || a.stride(0) != width || y.stride(1) != 1 || y.stride(0) != rank)
      return Layout::Other;
    const int k = attrs.trans_b.value_or(0);
    if (b.stride(k) == rank && b.stride(1 - k) == 1) return Layout::Rows;
    if (b.stride(k) == 1 && b.stride(1 - k) == width) return Layout::Columns;
    return Layout::Other;
  }

  static Support supports(const Context &ctx, const Args &args, const Attrs &attrs) {
    auto support = Native::supports(ctx, args, attrs);
    if (support && ctx.stream && projection(args, attrs) != Layout::Other) {
      int owner = -1;
      if (hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != ctx.device.index())
        return Support::No("Hygon projection requires a stream on the owning device");
    }
    return support;
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    const auto layout = projection(args, attrs);
    if (layout == Layout::Other)
      return Native{}.execute(ctx, args, attrs);
    auto x = static_cast<const BFloat *>(args.a.data());
    auto w = static_cast<const BFloat *>(args.b.data());
    auto y = static_cast<BFloat *>(const_cast<void *>(args.y.data()));
    const int rows = args.y.size(0);
    const auto stream = static_cast<Stream>(ctx.stream);
    const dim3 block(rank, 8);
    if (layout == Layout::Columns)
      project_2560<true><<<(rows + 7) / 8, block, 0, stream>>>(x, w, y, rows);
    else
      project_2560<false><<<(rows + 7) / 8, block, 0, stream>>>(x, w, y, rows);
    check_launch();
  }
};
} // namespace k2560

namespace k4096 {
struct alignas(16) Pack {
  BFloat value[8];
};

__device__ Pack load_pack(const BFloat *p) {
  Pack result;
  __builtin_memcpy(&result, __builtin_assume_aligned(p, alignof(Pack)), sizeof(result));
  return result;
}

// A wave produces an 8x8 tile. Load 64 consecutive K positions at a time,
// padding the shared rows to avoid bank conflicts. Each lane owns a full
// dot product, including the carry across tiles, in ascending K order.
template<bool ColumnMajor>
__global__ void project_4096(const BFloat *a, const BFloat *b, BFloat *y, int rows, float alpha) {
  const int lane = threadIdx.x, r = lane / 8, c = lane % 8;
  const int row = blockIdx.x * 8 + r;
  __shared__ Pack left[8][9];
  __shared__ Pack right[ColumnMajor ? 8 * 9 : 64];
  const BFloat *x_ptr = a + (row < rows ? row : 0) * 4096 + c * 8;
  const BFloat *w_ptr = b + (ColumnMajor ? r * 4096 + c * 8 : lane * 8);
  Pack xv = load_pack(x_ptr), wv = load_pack(w_ptr);
  float sum = 0;
  for (int base = 0; base < 4096; base += 64) {
    // Tail lanes must still load weights and participate in both barriers.
    left[r][c] = xv;
    right[ColumnMajor ? r * 9 + c : lane] = wv;
    // Fetch the next panel while accumulating this one from shared memory.
    if (base + 64 < 4096) {
      xv = load_pack(x_ptr + base + 64);
      wv = load_pack(w_ptr + (base + 64) * (ColumnMajor ? 1 : 8));
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      const float x = float(left[r][i / 8].value[i % 8]);
      const float w = float(ColumnMajor ? right[c * 9 + i / 8].value[i % 8]
                                       : right[i].value[c]);
      sum = fmaf(x, w, sum);
    }
    __syncthreads();
  }
  if (row < rows) y[row * 8 + c] = BFloat(alpha * sum);
}

struct StridedGemm final : sdk::Implementation<contracts::Gemm> {
  static Support supports(const Context &ctx, const Args &args, const Attrs &attrs) {
    return Native::supports(ctx, args, attrs);
  }

  enum class Path { Generic, RowMajor, ColumnMajor };
  Path path = Path::Generic;

  StridedGemm(const Context &, const Args &args, const Attrs &attrs) {
    for (const auto *t : {&args.a, &args.b, &args.y})
      if (t->ndim() != 2 || t->dtype() != DataType::kBFloat16) return;
    if (args.y.size(0) < 256 || args.y.size(0) > 512 || args.y.size(1) != 8 ||
        !args.y.IsContiguous()) return;
    const int ta = attrs.trans_a.value_or(0), tb = attrs.trans_b.value_or(0);
    if (args.a.size(1 - ta) != 4096 || args.a.stride(ta) != 4096 ||
        args.a.stride(1 - ta) != 1) return;
    if (args.b.stride(tb) == 1 && args.b.stride(1 - tb) == 4096)
      path = Path::ColumnMajor;
    else if (args.b.stride(tb) == 8 && args.b.stride(1 - tb) == 1)
      path = Path::RowMajor;
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    if (path == Path::Generic) return Native{}.execute(ctx, args, attrs);
    const auto *a = static_cast<const BFloat *>(args.a.data());
    const auto *b = static_cast<const BFloat *>(args.b.data());
    // A prepared plan may be rebound to unaligned storage.
    const auto addresses = reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b);
    if (addresses % alignof(Pack)) return Native{}.execute(ctx, args, attrs);
    auto *y = static_cast<BFloat *>(const_cast<void *>(args.y.data()));
    const auto stream = static_cast<Stream>(ctx.stream);
    const unsigned rows = args.y.size(0);
    const float alpha = attrs.alpha.value_or(1.f);
    if (path == Path::ColumnMajor)
      project_4096<true><<<(rows + 7) / 8, 64, 0, stream>>>(a, b, y, rows, alpha);
    else
      project_4096<false><<<(rows + 7) / 8, 64, 0, stream>>>(a, b, y, rows, alpha);
    check_launch();
  }
};
} // namespace k4096

namespace k17408 {
constexpr int width = 17408;
constexpr int rank = 8;

struct alignas(16) Pack {
  BFloat values[8];
};

template<bool Aligned>
__device__ Pack load_pack(const BFloat *ptr) {
  Pack result;
  if constexpr (Aligned)
    __builtin_memcpy(&result, __builtin_assume_aligned(ptr, alignof(Pack)), sizeof(result));
  else
    __builtin_memcpy(&result, ptr, sizeof(result));
  return result;
}

// The generic launch puts at most 120 rows in four blocks. Use one
// wave per row instead. Stage 128 consecutive K values in shared memory
// so both weight layouts can use contiguous loads. Each of the eight
// outputs keeps its original increasing-K FP32 accumulation order.
template<bool Column, bool Aligned>
__global__ void long_project(const BFloat *a, const BFloat *b, BFloat *y, float alpha) {
  constexpr int tile = 128;
  static_assert(width % tile == 0);
  const int row = blockIdx.x, lane = threadIdx.x, col = lane % rank;
  __shared__ Pack lhs[tile / 8], rhs[tile];
  float sum = 0;
  for (int k = 0; k < width; k += tile) {
    Pack x[2], w[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int j = i * 64 + lane;
      w[i] = load_pack<Aligned>(b + (Column ? col * width + k + j / 8 * 8 : (k + j) * rank));
      x[i] = load_pack<Aligned>(a + row * width + k + i * 64 + col * 8);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      rhs[i * 64 + lane] = w[i];
      if (lane < rank) lhs[i * 8 + lane] = x[i];
    }
    __syncthreads();
    if (lane < rank) {
#pragma unroll
      for (int j = 0; j < tile; ++j) {
        const auto weight = Column ? rhs[j / 8 * rank + col].values[j % 8] : rhs[j].values[col];
        sum = fmaf(float(lhs[j / 8].values[j % 8]), float(weight), sum);
      }
    }
  }
  if (lane < rank) y[row * rank + lane] = BFloat(alpha * sum);
}

struct StridedGemm final : sdk::Implementation<contracts::Gemm> {
  using Args = contracts::Gemm::Args;
  using Attrs = contracts::Gemm::Attrs;

  static Support supports(const Context &ctx, const Args &args, const Attrs &attrs) {
    return Native::supports(ctx, args, attrs);
  }

  enum class Layout { Generic, Column, Row };
  Layout layout = Layout::Generic;

  StridedGemm(const Context &, const Args &args, const Attrs &attrs) {
    for (const auto *t : {&args.a, &args.b, &args.y})
      if (t->ndim() != 2 || t->dtype() != DataType::kBFloat16) return;
    const int ta = attrs.trans_a.value_or(0), tb = attrs.trans_b.value_or(0);
    if (args.a.size(1 - ta) != width || args.y.size(1) != rank || !args.y.IsContiguous() ||
        args.a.stride(ta) != width || args.a.stride(1 - ta) != 1)
      return;
    if (args.b.stride(tb) == 1 && args.b.stride(1 - tb) == width)
      layout = Layout::Column;
    else if (args.b.stride(tb) == rank && args.b.stride(1 - tb) == 1)
      layout = Layout::Row;
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    if (layout == Layout::Generic) return Native{}.execute(ctx, args, attrs);
    const auto *a = static_cast<const BFloat *>(args.a.data());
    const auto *b = static_cast<const BFloat *>(args.b.data());
    auto *y = static_cast<BFloat *>(const_cast<void *>(args.y.data()));
    const auto stream = static_cast<Stream>(ctx.stream);
    const float alpha = attrs.alpha.value_or(1.f);
    const int rows = args.y.size(0);
    // Alignment can change on plan rebind.
    const auto addresses = reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b);
    if (addresses % alignof(Pack) == 0) {
      if (layout == Layout::Column)
        long_project<true, true><<<rows, 64, 0, stream>>>(a, b, y, alpha);
      else
        long_project<false, true><<<rows, 64, 0, stream>>>(a, b, y, alpha);
    } else if (layout == Layout::Column) {
      long_project<true, false><<<rows, 64, 0, stream>>>(a, b, y, alpha);
    } else {
      long_project<false, false><<<rows, 64, 0, stream>>>(a, b, y, alpha);
    }
    check_launch();
  }
};
} // namespace k17408

namespace heads {
// A short QK^T or dO V^T can use interleaved heads. Adjacent channels
// are contiguous even when consecutive tokens belong to different rows
// of the physical matrix. Keep one accumulator per output, in K order.
template<class T>
__global__ void head_scores(const T *a, const T *b, T *out, Size ah, Size ar,
                            Size bh, Size bc, unsigned m, unsigned n, float alpha) {
  const unsigned col = blockIdx.x * 16 + threadIdx.x % 16;
  const unsigned row = blockIdx.y * 16 + threadIdx.x / 16;
  const unsigned h = blockIdx.z;
  if (row >= m || col >= n) return;
  a += h * ah + row * ar;
  b += h * bh + col * bc;
  float sum = 0.f;
#pragma unroll
  for (unsigned k = 0; k < 72; k += 4) {
    alignas(16) T x[4], w[4];
    __builtin_memcpy(x, __builtin_assume_aligned(a + k, 4 * sizeof(T)), sizeof(x));
    __builtin_memcpy(w, __builtin_assume_aligned(b + k, 4 * sizeof(T)), sizeof(w));
#pragma unroll
    for (int j = 0; j < 4; ++j)
      sum = __builtin_fmaf(float(x[j]), float(w[j]), sum);
  }
  out[(h * m + row) * n + col] = T(alpha * sum);
}

struct StridedGemm final : PrecisionKernel<contracts::Gemm> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return Native::supports(ctx, a, v);
  }

  template<class T>
  static bool launch_scores(const Context &ctx, const Args &args, const Attrs &v) {
    const auto &a = args.a, &b = args.b, &y = args.y;
    const int k = v.trans_b.value_or(0) ? 2 : 1;
    if (a.ndim() != 3 || b.ndim() != 3 || y.ndim() != 3 || !y.IsContiguous() ||
        y.size(0) > 64 || a.size(0) != y.size(0) || b.size(0) != y.size(0) ||
        v.trans_a.value_or(0) || a.size(2) != 72 || a.stride(2) != 1 ||
        b.stride(k) != 1 || a.stride(0) % 4 || b.stride(0) % 4 ||
        a.stride(1) % 4 || b.stride(3 - k) % 4 ||
        (reinterpret_cast<std::uintptr_t>(a.data()) |
         reinterpret_cast<std::uintptr_t>(b.data())) % (4 * sizeof(T)))
      return false;

    const unsigned m = y.size(1), n = y.size(2);
    const dim3 grid((n + 15) / 16, (m + 15) / 16, y.size(0));
    head_scores<<<grid, 256, 0, static_cast<Stream>(ctx.stream)>>>(
        static_cast<const T *>(a.data()), static_cast<const T *>(b.data()),
        static_cast<T *>(const_cast<void *>(y.data())), a.stride(0), a.stride(1),
        b.stride(0), b.stride(3 - k), m, n, v.alpha.value_or(1.f));
    check_launch();
    return true;
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (a.a.dtype() == a.y.dtype() && a.b.dtype() == a.y.dtype()) {
      if (a.y.dtype() == DataType::kFloat32 && launch_scores<float>(ctx, a, v)) return;
      if (a.y.dtype() == DataType::kBFloat16 && launch_scores<BFloat>(ctx, a, v)) return;
    }
    Native{}.execute(ctx, a, v);
  }
};
} // namespace heads

// The public GEMM rule and Native domain check matrix ranks, storage and K.
// Keep one registration and let each layout fall back to Native on rebind.
struct ProjectionGemm final : sdk::Implementation<contracts::Gemm> {
  k4096::StridedGemm mid;
  k17408::StridedGemm wide;

  ProjectionGemm(const Context &ctx, const Args &args, const Attrs &attrs)
      : mid(ctx, args, attrs), wide(ctx, args, attrs) {}

  static Support supports(const Context &ctx, const Args &args, const Attrs &attrs) {
    auto support = Native::supports(ctx, args, attrs);
    if (!support || !ctx.stream) return support;
    const auto k = args.a.size(attrs.trans_a.value_or(0) ? -2 : -1);
    if (k == 2560 || k == 4096 || k == 17408) {
      int owner = -1;
      if (hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != ctx.device.index())
        return Support::No("Hygon projection requires a stream on the owning device");
    }
    return support;
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    const auto k = args.a.size(attrs.trans_a.value_or(0) ? -2 : -1);
    if (k == 72 && args.y.ndim() == 3 && args.y.numel())
      return heads::StridedGemm{}.execute(ctx, args, attrs);
    if (k == 17408) return wide.execute(ctx, args, attrs);
    if (k == 4096) return mid.execute(ctx, args, attrs);
    if (k == 2560) return k2560::StridedGemm{}.execute(ctx, args, attrs);
    Native{}.execute(ctx, args, attrs);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, ProjectionGemm)

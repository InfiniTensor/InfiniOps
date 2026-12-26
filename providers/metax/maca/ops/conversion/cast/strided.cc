#include <mcr/mc_runtime.h>
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/cast.h"
#include "../../../common/primary_handle.h"
#include "../../../stream_context.h"

namespace {
constexpr unsigned heads = 8, width = 72, lanes = 4;
constexpr unsigned packets_per_head = width / lanes;

template<class T>
struct alignas(lanes * sizeof(T)) Pack {
  T data[lanes];
};

// Enumerate a token's 8 heads together. A packet never crosses a 72-element
// row, including when the following row is separated by a projection gap.
template<class In, class Out>
__global__ void cast_heads(const In *x, Out *y, unsigned packets,
                           Size xh, Size xt, Size yh, Size yt, bool linear) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= packets) return;
  Size src_offset = lanes * i, dst_offset = lanes * i;
  if (!linear) {
    const unsigned head = (i / packets_per_head) % heads;
    const unsigned token = i / (packets_per_head * heads);
    const unsigned col = (i % packets_per_head) * lanes;
    src_offset = head * xh + token * xt + col;
    dst_offset = head * yh + token * yt + col;
  }
  const auto *src = x + src_offset;
  auto *dst = y + dst_offset;
  Pack<In> a;
  Pack<Out> b;
  __builtin_memcpy(&a, __builtin_assume_aligned(src, alignof(Pack<In>)), sizeof(a));
#pragma unroll
  for (unsigned j = 0; j < lanes; ++j)
    b.data[j] = Out(float(a.data[j]));
  __builtin_memcpy(__builtin_assume_aligned(dst, alignof(Pack<Out>)), &b, sizeof(b));
}

bool head_shape(const Tensor &t) {
  return t.ndim() == 4 && t.size(0) == 1 && t.size(1) == heads &&
         t.size(2) >= 512 && t.size(2) <= 8192 && t.size(3) == width;
}

// Matching dense permutations can be converted in physical order. The
// transposed key gradient has unit token stride, unlike the Q/K/V inputs.
bool token_major(const Tensor &t) {
  return t.stride(1) == width && t.stride(2) == heads * width && t.stride(3) == 1;
}

bool transposed_key(const Tensor &t) {
  const auto tokens = static_cast<std::ptrdiff_t>(t.size(2));
  return t.stride(1) == width * tokens && t.stride(2) == 1 && t.stride(3) == tokens;
}

bool head_rows(const Tensor &t) {
  if (t.stride(3) != 1) return false;
  const Size h = t.stride(1), s = t.stride(2);
  return h % lanes == 0 && s % lanes == 0 &&
         ((h >= width && h <= s / heads) || (s >= width && s <= h / t.size(2)));
}

template<class In, class Out>
bool submit_heads(const Context &ctx, const Tensor &x, const Tensor &y) {
  // A cached plan may be rebound at a different storage offset.
  if (reinterpret_cast<std::uintptr_t>(x.data()) % alignof(Pack<In>) ||
      reinterpret_cast<std::uintptr_t>(y.data()) % alignof(Pack<Out>))
    return false;
  const bool linear = (token_major(x) && token_major(y)) ||
                      (transposed_key(x) && transposed_key(y));
  // Scattered stores can erase the gain. Keep those on the general path.
  if (!linear && !(head_rows(x) && (token_major(y) || y.IsContiguous())))
    return false;
  const unsigned n = x.numel() / lanes;
  cast_heads<<<(n + 255) / 256, 256, 0, static_cast<Stream>(ctx.stream)>>>(
      static_cast<const In *>(x.data()), static_cast<Out *>(const_cast<void *>(y.data())),
      n, x.stride(1), x.stride(2), y.stride(1), y.stride(2), linear);
  check_launch();
  return true;
}

// Mixed-precision cat.out converts each contiguous shard directly into its
// columns of the reduction buffer. A block stays within one output row.
template<unsigned Width>
__global__ void cast_shard(const BFloat *input, float *output, unsigned cols, Size pitch) {
  const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * Width;
  if (i >= cols) return;
  input += Size(blockIdx.y) * cols + i;
  output += Size(blockIdx.y) * pitch + i;
  if constexpr (Width == 1) {
    *output = float(*input);
  } else {
    BFloat x[Width];
    float y[Width];
    __builtin_memcpy(x, __builtin_assume_aligned(input, sizeof(x)), sizeof(x));
#pragma unroll
    for (unsigned j = 0; j < Width; ++j) y[j] = float(x[j]);
    __builtin_memcpy(__builtin_assume_aligned(output, sizeof(y)), y, sizeof(y));
  }
}

// Cover four columns per thread even for uneven shards. Consecutive lanes
// visit consecutive elements in the scalar path, without crossing a row.
template<bool Packed>
__global__ void narrow_shard(const float *input, BFloat *output, unsigned cols, Size pitch) {
  input += Size(blockIdx.y) * cols;
  output += Size(blockIdx.y) * pitch;
  const unsigned base = blockIdx.x * blockDim.x * lanes;
  if constexpr (Packed) {
    const unsigned i = base + threadIdx.x * lanes;
    if (i >= cols) return;
    Pack<float> x;
    Pack<BFloat> y;
    __builtin_memcpy(&x, __builtin_assume_aligned(input + i, alignof(Pack<float>)), sizeof(x));
#pragma unroll
    for (unsigned j = 0; j < lanes; ++j) y.data[j] = BFloat(x.data[j]);
    __builtin_memcpy(__builtin_assume_aligned(output + i, alignof(Pack<BFloat>)), &y, sizeof(y));
  } else {
#pragma unroll
    for (unsigned j = 0; j < lanes; ++j) {
      const unsigned i = base + threadIdx.x + j * blockDim.x;
      if (i < cols) output[i] = BFloat(input[i]);
    }
  }
}

struct StridedCast final : FloatingKernel<contracts::Cast> {
  StridedCast() {
    if (!owner_.context)
      throw std::invalid_argument("MetaX strided Cast requires an active context");
  }

  Support binding_support(const Context &) const override {
    if (!(metax::current_context() == owner_))
      return Support::No("MetaX strided Cast requires its preparing context");
    return Support::Yes();
  }

  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (ctx.stream && !metax::owns_stream(ctx))
      return Support::No("MetaX strided Cast requires a stream on the active context");
    return Native::supports(ctx, a, v);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    check_launch();
    const auto &x = a.input, &y = a.out;
    if (head_shape(x) && head_shape(y)) {
      if (x.dtype() == DataType::kBFloat16 && y.dtype() == DataType::kFloat32 &&
          submit_heads<BFloat, float>(ctx, x, y)) return;
      if (x.dtype() == DataType::kFloat32 && y.dtype() == DataType::kBFloat16 &&
          submit_heads<float, BFloat>(ctx, x, y)) return;
    }
    // Short bias and normalization shards do not amortize the row grid.
    constexpr Size min_columns = 32 * 1024;
    const bool narrow = x.dtype() == DataType::kFloat32 && y.dtype() == DataType::kBFloat16;
    const bool widen = x.dtype() == DataType::kBFloat16 && y.dtype() == DataType::kFloat32;
    if ((!narrow && !widen) || y.ndim() != 2 || y.size(0) != 8 || y.size(1) < min_columns ||
        y.stride(1) != 1 || y.IsContiguous() || !x.IsContiguous() ||
        x.shape() != y.shape() || y.numel() > UINT32_MAX)
      return Native{}.execute(ctx, a, v);

    const unsigned cols = y.size(1);
    const Size pitch = y.stride(0);
    const auto stream = static_cast<Stream>(ctx.stream);
    constexpr unsigned threads = 256;
    if (narrow) {
      const auto *src = static_cast<const float *>(x.data());
      auto *dst = static_cast<BFloat *>(const_cast<void *>(y.data()));
      const dim3 grid((cols - 1) / (lanes * threads) + 1, 8);
      if (cols % lanes == 0 && pitch % lanes == 0 &&
          reinterpret_cast<std::uintptr_t>(src) % alignof(Pack<float>) == 0 &&
          reinterpret_cast<std::uintptr_t>(dst) % alignof(Pack<BFloat>) == 0)
        narrow_shard<true><<<grid, threads, 0, stream>>>(src, dst, cols, pitch);
      else
        narrow_shard<false><<<grid, threads, 0, stream>>>(src, dst, cols, pitch);
      check_launch();
      return;
    }
    const auto *src = static_cast<const BFloat *>(x.data());
    auto *dst = static_cast<float *>(const_cast<void *>(y.data()));
    // Check the actual binding and both row strides, including the last row.
    if (cols % 4 == 0 && pitch % 4 == 0 &&
        reinterpret_cast<std::uintptr_t>(src) % 8 == 0 &&
        reinterpret_cast<std::uintptr_t>(dst) % 16 == 0)
      cast_shard<4><<<dim3((cols - 1) / (4 * threads) + 1, 8), threads, 0, stream>>>(
          src, dst, cols, pitch);
    else
      cast_shard<1><<<dim3((cols - 1) / threads + 1, 8), threads, 0, stream>>>(
          src, dst, cols, pitch);
    check_launch();
  }

private:
  const metax::ContextIdentity owner_ = metax::current_context();
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, StridedCast)

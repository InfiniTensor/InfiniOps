#include <cuda_runtime.h>
#include "../../../../../common/gpu/separate_table_rope.h"

#include <limits>
#include <type_traits>

// The DTK CUDA frontend cannot include HIP headers alongside CUDA headers.
extern "C" int hipStreamGetDevice(void *, int *);

namespace {
constexpr unsigned threads = 256;

// Only the last dimension needs to be contiguous. Input and output may
// independently use token-major, head-major or padded storage.
struct HeadLayout {
  Size batch, token, head;
  explicit HeadLayout(const Tensor &t)
      : batch(t.ndim() == 4 ? t.stride(0) : 0), token(t.stride(-3)), head(t.stride(-2)) {}

  __device__ Size offset(Size h) const {
    return blockIdx.z * batch + blockIdx.x * token + h * head;
  }
};

template <unsigned Half, class Table>
__global__ void rotate_strided(const BFloat *input, HeadLayout in, BFloat *out, HeadLayout dst,
                               const std::int64_t *ids, const Table *cosine, const Table *sine,
                               Size rows, Size heads, bool broadcast) {
  const unsigned h = blockIdx.y * (threads / Half) + threadIdx.x / Half;
  if (h >= heads)
    return;
  const Size token = broadcast ? blockIdx.x : Size(blockIdx.z) * gridDim.x + blockIdx.x;
  const Size row = ids[token];
  if (row >= rows)
    return;
  const unsigned lane = threadIdx.x % Half;
  const Size pos = row * Half + lane;
  const Size i = in.offset(h) + lane, j = dst.offset(h) + lane;
  const float c = float(cosine[pos]), s = float(sine[pos]);
  const float x = float(input[i]), y = float(input[i + Half]);
  out[j] = BFloat(x * c - y * s);
  out[j + Half] = BFloat(y * c + x * s);
}

struct TableRope final : Logical<contracts::SeparateTableRope> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    auto support = Logical<contracts::SeparateTableRope>::supports(ctx, a, v);
    if (!support)
      return support;
    int owner = -1;
    if (ctx.stream && (hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != ctx.device.index()))
      return Support::No("DTK table RoPE requires a stream on the active device");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto &x = a.input;
    const Size batch = x.ndim() == 4 ? x.size(0) : 1;
    const Size seq = x.size(-3), heads = x.size(-2), width = x.size(-1);
    const auto table = a.cos_table.dtype();
    if (!v.is_neox || !x.numel() || (width != 128 && width != 256) ||
        seq > std::numeric_limits<int>::max() || batch > 65535 || heads > 65535 ||
        x.dtype() != DataType::kBFloat16 || a.positions.dtype() != DataType::kInt64 ||
        (table != DataType::kBFloat16 && table != DataType::kFloat32) ||
        x.stride(-1) != 1 || a.out.stride(-1) != 1 || !a.positions.IsContiguous() ||
        !a.cos_table.IsContiguous() || !a.sin_table.IsContiguous())
      return Native{}.execute(ctx, a, v);

    const dim3 grid(seq, (heads * (width / 2) + threads - 1) / threads, batch);
    const auto launch = [&](auto cosine) {
      const auto run = [&](auto half_width) {
        rotate_strided<decltype(half_width)::value><<<grid, threads, 0, static_cast<Stream>(ctx.stream)>>>(
            static_cast<const BFloat *>(x.data()), HeadLayout(x),
            static_cast<BFloat *>(const_cast<void *>(a.out.data())), HeadLayout(a.out),
            static_cast<const std::int64_t *>(a.positions.data()), cosine,
            static_cast<decltype(cosine)>(a.sin_table.data()), a.cos_table.size(0), heads,
            a.positions.ndim() == 1);
      };
      if (width == 128)
        run(std::integral_constant<unsigned, 64>{});
      else
        run(std::integral_constant<unsigned, 128>{});
    };
    if (table == DataType::kFloat32)
      launch(static_cast<const float *>(a.cos_table.data()));
    else
      launch(static_cast<const BFloat *>(a.cos_table.data()));
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, TableRope)

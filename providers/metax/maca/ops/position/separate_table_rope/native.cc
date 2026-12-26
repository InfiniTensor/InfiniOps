#include <mcr/mc_runtime.h>
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/separate_table_rope.h"

#include "../../../common/primary_handle.h"
#include "../../../stream_context.h"

#include <limits>

namespace {
// Each block spans one token and a whole number of heads. A one-dimensional
// position vector is shared across batches, while a matrix selects per batch.
constexpr unsigned threads = 256;
template <unsigned Half, class Table>
__global__ void rotate_dense(const BFloat *input, BFloat *out, const std::int64_t *ids,
                             const Table *cosine, const Table *sine, Size rows,
                             Size heads, bool broadcast) {
  const Size token = Size(blockIdx.z) * gridDim.x + blockIdx.x;
  const Size head = blockIdx.y * (threads / Half) + threadIdx.x / Half;
  if (head >= heads)
    return;
  const Size row = ids[broadcast ? blockIdx.x : token];
  if (row >= rows)
    return;
  const unsigned lane = threadIdx.x % Half;
  const Size i = (token * heads + head) * (2 * Half) + lane;
  const Size pos = row * Half + lane;
  const float c = float(cosine[pos]), s = float(sine[pos]);
  const float x = float(input[i]), y = float(input[i + Half]);
  out[i] = BFloat(x * c - y * s);
  out[i + Half] = BFloat(y * c + x * s);
}

struct TableRope final : Logical<contracts::SeparateTableRope> {
  TableRope() {
    if (!owner_.context)
      throw std::invalid_argument("MetaX RoPE requires an active context");
  }

  Support binding_support(const Context &) const override {
    if (!(metax::current_context() == owner_))
      return Support::No("MetaX RoPE requires its preparing context");
    return Support::Yes();
  }

  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (ctx.stream && !metax::owns_stream(ctx))
      return Support::No("MetaX RoPE requires a stream on the active context");
    return Logical<contracts::SeparateTableRope>::supports(ctx, a, v);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto &x = a.input;
    const Size batch = x.ndim() == 4 ? x.size(0) : 1;
    const Size seq = x.size(-3), heads = x.size(-2), width = x.size(-1);
    const auto table = a.cos_table.dtype();
    if (!v.is_neox || (width != 128 && width != 256) || !x.numel() ||
        seq > std::numeric_limits<int>::max() || batch > 65535 || heads > 65535 ||
        x.dtype() != DataType::kBFloat16 || a.positions.dtype() != DataType::kInt64 ||
        (table != DataType::kBFloat16 && table != DataType::kFloat32) ||
        !x.IsContiguous() || !a.out.IsContiguous() || !a.positions.IsContiguous() ||
        !a.cos_table.IsContiguous() || !a.sin_table.IsContiguous())
      return Native{}.execute(ctx, a, v);

    const dim3 grid(seq, (heads * (width / 2) + threads - 1) / threads, batch);
    const auto launch = [&](auto cosine) {
      using Pointer = decltype(cosine);
      const auto run = [&](auto half_width) {
        rotate_dense<decltype(half_width)::value><<<grid, threads, 0, static_cast<Stream>(ctx.stream)>>>(
            static_cast<const BFloat *>(x.data()), static_cast<BFloat *>(const_cast<void *>(a.out.data())),
            static_cast<const std::int64_t *>(a.positions.data()), cosine,
            static_cast<Pointer>(a.sin_table.data()), a.cos_table.size(0), heads, a.positions.ndim() == 1);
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

private:
  const metax::ContextIdentity owner_ = metax::current_context();
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, TableRope)

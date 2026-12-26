#include <mcr/mc_runtime.h>
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/mul_scalar.h"
#include "../../../common/primary_handle.h"
#include "../../../stream_context.h"

#include <algorithm>
#include <cmath>

namespace {
// Keep head and row offsets independent for views into padded or interleaved
// buffers. The unary contract guarantees disjoint writes, including in-place.
template<class T>
__global__ void scale_rows(const T *input, T *out, Size input_head, Size output_head,
                           Size input_row, Size output_row, unsigned width, float alpha) {
  const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col < width) {
    const Size src = blockIdx.y * input_head + blockIdx.z * input_row + col;
    const Size dst = blockIdx.y * output_head + blockIdx.z * output_row + col;
    out[dst] = T(float(input[src]) * alpha);
  }
}

struct StridedScale final : sdk::Implementation<contracts::MulScalar> {
  // Restrict the extra binding checks to large non-dense row views.
  // Plan metadata fixes both layouts, including on pointer/stream rebinding.
  static bool row_domain(const Args &a) {
    const auto &y = a.out;
    return y.ndim() == 4 && y.size(0) == 1 && y.size(1) <= 65535 && y.size(2) <= 65535 &&
           y.size(3) >= 64 && y.size(3) <= 16384 && y.numel() >= 65536 &&
           !(a.input.IsContiguous() && y.IsContiguous());
  }

  metax::ContextIdentity owner{};

  StridedScale(const Context &, const Args &a, const Attrs &) {
    if (!row_domain(a)) return;
    owner = metax::current_context();
    if (!owner.context)
      throw std::runtime_error("MetaX MulScalar needs an active context");
  }

  Support binding_support(const Context &) const override {
    if (owner.context && !(owner == metax::current_context()))
      return Support::No("MetaX MulScalar context changed");
    return Support::Yes();
  }

  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (ctx.stream && row_domain(a) && !metax::owns_stream(ctx))
      return Support::No("MetaX MulScalar requires a stream owned by the active context");
    return Native::supports(ctx, a, v);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!owner.context) return Native{}.execute(ctx, a, v);
    const auto &x = a.input;
    const auto &y = a.out;
    check_launch();
    // A NaN factor and NaN input may propagate different payloads if the
    // compiler exchanges multiply operands. Preserve Native for that case.
    if (std::isnan(v.alpha) || x.stride(3) != 1 || y.stride(3) != 1)
      return Native{}.execute(ctx, a, v);

    constexpr unsigned max_threads = 256;
    unsigned rows = y.size(2), width = y.size(3);
    // Collapse only within a head. Never include the gap before the next head.
    if (x.stride(2) == width && y.stride(2) == width && rows * width <= 65535 * max_threads) {
      width *= rows;
      rows = 1;
    }
    // A short, pitched row cannot borrow columns from its neighbour.
    const unsigned threads = std::min(max_threads, ((width + 63) / 64) * 64);
    const dim3 grid((width + threads - 1) / threads, y.size(1), rows);
    const auto launch = [&](auto value) {
      using T = decltype(value);
      scale_rows<<<grid, threads, 0, static_cast<Stream>(ctx.stream)>>>(
          static_cast<const T *>(x.data()), static_cast<T *>(const_cast<void *>(y.data())),
          x.stride(1), y.stride(1), x.stride(2), y.stride(2), width, float(v.alpha));
    };
    if (y.dtype() == DataType::kFloat32) launch(float{});
    else if (y.dtype() == DataType::kBFloat16) launch(BFloat{});
    else launch(__half{});
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, StridedScale)

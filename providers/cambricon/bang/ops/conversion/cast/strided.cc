#include "pitched.h"

struct BangCast {
  BangArray input, out;
  int count, width, input_pitch, output_pitch;
  int repeats = 1;
};
void launch_bang_cast_strided(BangCast, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangCast a) {
  for (int i = taskId; i < a.count; i += taskDim)
    store(a.out, i, load(a.input, i));
}
} // namespace
void launch_bang_cast_strided(BangCast a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  if (a.width) {
    const auto *x = static_cast<const unsigned short *>(a.input.data);
    auto *y = static_cast<unsigned short *>(a.out.data);
    if (a.repeats > 1)
      expand_rows<true><<<grid, cnrtFuncTypeUnion1, queue>>>(
          x, y, a.count / a.width, a.width, a.input_pitch, a.output_pitch, a.repeats);
    else
      expand_rows<false><<<grid, cnrtFuncTypeUnion1, queue>>>(
          x, y, a.count / a.width, a.width, a.input_pitch, a.output_pitch, 1);
  } else {
    compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  }
  check_bang_launch();
}
#else
#include <infini/ops/contracts/cast.h>
namespace {
// Numeric bounds all products by the logical count or physical span.
// Fold dense suffixes, then adjacent input broadcast axes, then affine
// outer rows. An expanded row always writes to distinct output storage.
void select_rows(const Context &ctx, BangCast &a) {
  const auto &x = a.input;
  const auto &y = a.out;
  if (x.type != kBangBF16 || y.type != kBangF32 || a.count < 2048 ||
      x.rank != y.rank || reinterpret_cast<std::uintptr_t>(x.data) % 2 ||
      reinterpret_cast<std::uintptr_t>(y.data) % 4)
    return;
  int width = 1, rows = 1, repeats = 1, xp = 0, yp = 0;
  for (int d = x.rank - 1; d >= 0; --d) {
    if (x.shape[d] != y.shape[d]) return;
    if (x.shape[d] == 1) continue;
    if (rows == 1 && repeats == 1 && x.stride[d] == width && y.stride[d] == width) {
      width *= x.shape[d];
      continue;
    }
    if (rows == 1 && x.stride[d] == 0 && y.stride[d] == width * repeats) {
      repeats *= x.shape[d];
      continue;
    }
    if (rows == 1) {
      xp = x.stride[d];
      yp = y.stride[d];
      if (width < 64 || xp < width || yp < width) return;
      if (repeats > 1 && yp != width * repeats) return;
    } else if (std::int64_t(xp) * rows != x.stride[d] ||
               std::int64_t(yp) * rows != y.stride[d]) {
      return;
    }
    rows *= x.shape[d];
  }
  int isa = 0;
  unsigned long long id = 0;
  if (rows < 2 || ctx.device.type() != Device::Type::kCambricon ||
      cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, ctx.device.index()) != cnrtSuccess ||
      isa != 592 || cnrtQueueGetId(static_cast<cnrtQueue_t>(ctx.stream), &id) != cnrtSuccess)
    return;
  a.width = width;
  a.input_pitch = xp;
  a.output_pitch = yp / repeats;
  a.repeats = repeats;
}

struct Native final : Numeric<contracts::Cast> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.input.dtype() == a.out.dtype()) return Support::No("mixed floating cast only");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    BangCast cast{array_of(a.input), array_of(a.out), int(a.out.numel()), 0, 0, 0};
    // Keep dense-to-pitched bindings even when the logical ranks differ.
    if (cast.count >= 2048 && pitched_widen(ctx, a)) {
      cast.width = cast.input_pitch = cast.out.shape[1];
      cast.output_pitch = cast.out.stride[0];
    } else {
      select_rows(ctx, cast);
    }
    launch_bang_cast_strided(cast, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)

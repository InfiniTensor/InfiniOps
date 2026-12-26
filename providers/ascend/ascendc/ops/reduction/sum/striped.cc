namespace infini_sum {
constexpr unsigned lanes = 16; // BF16 elements per DMA block
constexpr unsigned stripe = 32;
constexpr unsigned max_rows = 640;
constexpr unsigned capacity = max_rows * stripe;
constexpr unsigned splits = 10;
}

#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_sum_striped(
    GM_ADDR input, GM_ADDR output, uint32_t rows, uint32_t width, uint32_t parts) {
  using namespace AscendC;
  using namespace infini_sum;
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  // One block owns a disjoint stripe across all reduced rows. Divide in
  // DMA units so even a non-divisible width needs no over-read or padding.
  const uint32_t group = GetBlockIdx() / parts;
  const uint32_t part = GetBlockIdx() % parts;
  const uint32_t units = width / lanes;
  const uint32_t begin = (units * part / parts) * lanes;
  const uint32_t size = (units * (part + 1) / parts) * lanes - begin;
  GlobalTensor<bfloat16_t> x, y;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));

  TPipe pipe;
  TQue<QuePosition::VECIN, 1> in;
  TQue<QuePosition::VECOUT, 1> out;
  TBuf<QuePosition::VECCALC> scratch;
  pipe.InitBuffer(in, 1, capacity * sizeof(bfloat16_t));
  pipe.InitBuffer(out, 1, (capacity / 2) * sizeof(bfloat16_t));
  pipe.InitBuffer(scratch, capacity * sizeof(float));
  auto tile = in.AllocTensor<bfloat16_t>();
  DataCopyParams load{uint16_t(rows), uint16_t(size / lanes),
                      uint16_t((width - size) / lanes), 0};
  DataCopy(tile, x[group * rows * width + begin], load);
  in.EnQue(tile);
  auto ready = in.DeQue<bfloat16_t>();
  auto acc = scratch.Get<float>();
  Cast(acc, ready, RoundMode::CAST_NONE, rows * size);
  PipeBarrier<PIPE_V>();
  in.FreeTensor(ready);
  // A pair takes one Add. On odd levels the unpaired middle row stays
  // live at the end of the next level. Round only at the final store.
  while (rows > 1) {
    const uint32_t next = (rows + 1) / 2;
    Add(acc, acc, acc[next * size], (rows / 2) * size);
    PipeBarrier<PIPE_V>();
    rows = next;
  }
  auto result = out.AllocTensor<bfloat16_t>();
  Cast(result, acc, RoundMode::CAST_RINT, size);
  out.EnQue(result);
  auto packed = out.DeQue<bfloat16_t>();
  DataCopy(y[group * width + begin], packed, size);
  out.FreeTensor(packed);
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/sum.h>
#include <infini/rt/extensions.h>
#include "aclrtlaunch_infini_sum_striped.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
using namespace infini_sum;

struct StripedSum final : sdk::Implementation<contracts::Sum> {
  struct Geometry {
    uint32_t groups, rows, width, parts;
  };
  static Geometry geometry(const Tensor &x, int64_t dim) {
    if (dim < 0) dim += int64_t(x.ndim());
    const auto rows = x.size(dim);
    size_t width = 1;
    for (size_t i = dim + 1; i < x.ndim(); ++i) width *= x.size(i);
    const auto groups = x.numel() / rows / width;
    // At most 40 vector blocks. Each paired group gets up to ten
    // stripes of at most capacity / 2 elements per row.
    if (rows == 2 && groups <= 4 && width % lanes == 0 && width <= splits * (capacity / 2)) {
      const auto parts = width / lanes < splits ? width / lanes : splits;
      return {uint32_t(groups), 2, uint32_t(width), uint32_t(parts)};
    }
    if (groups == 1 && rows >= 3 && rows <= max_rows && width % stripe == 0 && width <= 40 * stripe)
      return {1, uint32_t(rows), uint32_t(width), uint32_t(width / stripe)};
    return {};
  }

  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    namespace rt = infini::rt::runtime;
    if (!active(c) || infini::rt::runtime_device_type() != c.device.type())
      return Support::No("Striped Sum requires an active Ascend910B2C stream");
    const auto owner = rt::CurrentGraphContext(static_cast<rt::Stream>(c.stream));
    if (!owner.valid() || owner.device != c.device)
      return Support::No("Striped Sum requires a compatible InfiniRT stream");
    // The Sum rule validates the axis, shapes, matching types and disjoint storage.
    if (a.input.dtype() != DataType::kBFloat16 || !a.input.numel() || a.input.ndim() > 8 ||
        !a.input.IsContiguous() || !a.out.IsContiguous() || !v.dim || v.dim->size() != 1 ||
        !geometry(a.input, v.dim->front()).parts)
      return Support::No("Striped Sum requires contiguous BF16 pairs or aligned columns");
    return Support::Yes();
  }

  StripedSum(const Context &, const Args &a, const Attrs &v) : g(geometry(a.input, v.dim->front())) {}
  void execute(const Context &c, const Args &a, const Attrs &) override {
    check(aclrtlaunch_infini_sum_striped(g.groups * g.parts, static_cast<aclrtStream>(c.stream),
                                        ptr(a.input), ptr(a.out), g.rows, g.width, g.parts));
  }
  Geometry g;
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(VARIANT, StripedSum)

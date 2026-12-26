namespace infini_sum {
constexpr unsigned lanes = 16; // BF16 elements per DMA block
constexpr unsigned stripe = 32;
constexpr unsigned max_rows = 640;
constexpr unsigned capacity = max_rows * stripe;
constexpr unsigned splits = 10;
}

#ifdef INFINIOPS_ASCEND_KERNEL
namespace infini_sum_columns {
using namespace AscendC;
// Match the validated ACLNN axis-0 order on 910B2C: 47 segments of
// 86 rows and a 54-row tail. Within each segment, accumulate groups of
// nine (1152) or four (4304), then fold those sums in increasing order.
// Reducing a contiguous [width,4096] view along axis 1 changes this tree.
constexpr uint32_t rows = 4096, segments = 48, span = 86;
constexpr uint32_t lanes = 2 * segments, tile = 2 * rows;

template <uint32_t Group>
__aicore__ inline void run(GM_ADDR input, GM_ADDR output, uint32_t width) {
  // 1152 columns divide evenly across 48 blocks if each owns 24.
  // Width 4304 has 89 full tiles and a final tile of 32 columns.
  constexpr uint32_t block = Group == 9 ? 24 : 48;
  constexpr uint32_t groups = (span + Group - 1) / Group;
  constexpr uint32_t pitch = groups * lanes;
  constexpr uint32_t count = Group * pitch;
  constexpr uint32_t final = block * segments;
  GlobalTensor<bfloat16_t> x, y;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> in;
  TQue<QuePosition::VECOUT, 1> out;
  TBuf<QuePosition::VECCALC> work;
  pipe.InitBuffer(in, 2, tile * sizeof(bfloat16_t));
  pipe.InitBuffer(out, 1, 48 * sizeof(bfloat16_t));
  constexpr uint32_t workspace = (tile + 8 + 2 * count + 2 * final + 4 * pitch) * sizeof(float);
  static_assert(workspace + (2 * tile + 48) * sizeof(bfloat16_t) <= 192 * 1024);
  pipe.InitBuffer(work, workspace);
  auto src = work.Get<float>();
  auto local = src[tile + 8];
  auto index = local[count].ReinterpretCast<uint32_t>();
  auto parts = local[2 * count];
  auto order = parts[final].ReinterpretCast<uint32_t>();
  auto staged = parts[2 * final];

  // Map two contiguous physical columns onto independent vector lanes.
  // Layout after Gather is [position in group, group, column, segment].
  for (uint32_t i = 0; i < lanes; ++i)
    index.SetValue(i, (i / segments * rows + i % segments * span) * 4);
  for (uint32_t i = 0; i < block; ++i)
    order.SetValue(i, i * segments * 4);
  src.SetValue(tile, 0.0f);
  PipeBarrier<PIPE_ALL>();
  auto offsets = index.ReinterpretCast<int32_t>();
  for (uint32_t i = 1; i < Group * groups; ++i) {
    const uint32_t r = i % groups * Group + i / groups;
    if (r >= span)
      Duplicate(offsets[i * lanes], int32_t(tile * 4), lanes);
    else
      Adds(offsets[i * lanes], offsets, int32_t(r * 4), lanes);
  }
  auto transpose = order.ReinterpretCast<int32_t>();
  for (uint32_t i = 1; i < segments; ++i)
    Adds(transpose[i * block], transpose, int32_t(i * 4), block);
  PipeBarrier<PIPE_ALL>();
  // The last segment has 54 elements. Pad with the ACLNN positive zero identity
  // so no gather crosses a column or preserves an all-negative-zero sum.
  for (uint32_t r = rows - (segments - 1) * span; r < span; ++r) {
    const uint32_t k = (r % Group * groups + r / Group) * lanes;
    index.SetValue(k + segments - 1, tile * 4);
    index.SetValue(k + lanes - 1, tile * 4);
  }
  PipeBarrier<PIPE_ALL>();
  for (uint32_t base = GetBlockIdx() * block; base < width; base += GetBlockNum() * block) {
    const uint32_t n = width - base < block ? width - base : block;
    if (n < block) {
      Duplicate(parts[n * segments], 0.f, (block - n) * segments);
      PipeBarrier<PIPE_V>();
    }
    auto first = in.AllocTensor<bfloat16_t>();
    DataCopy(first, x[base * rows], tile);
    in.EnQue(first);
    for (uint32_t j = 0; j < n; j += 2) {
      if (j + 2 < n) {
        auto next = in.AllocTensor<bfloat16_t>();
        DataCopy(next, x[(base + j + 2) * rows], tile);
        in.EnQue(next);
      }
      auto t = in.DeQue<bfloat16_t>();
      Cast(src, t, RoundMode::CAST_NONE, tile);
      in.FreeTensor(t);
      PipeBarrier<PIPE_V>();
      Gather(local, src, index, 0, count);
      PipeBarrier<PIPE_V>();
      for (uint32_t g = 1; g < Group; ++g) {
        Add(local, local, local[g * pitch], pitch);
        PipeBarrier<PIPE_V>();
      }
      // Retain four pairs to amortize the ordered segment reduction.
      DataCopyParams scatter{uint16_t(groups), uint16_t(lanes / 8), 0, uint16_t(3 * lanes / 8)};
      DataCopy(staged[(j % 8) * segments], local, scatter);
      PipeBarrier<PIPE_V>();
      if (j % 8 == 6) {
        for (uint32_t g = 1; g < groups; ++g) {
          Add(staged, staged, staged[g * 4 * lanes], 4 * lanes);
          PipeBarrier<PIPE_V>();
        }
        DataCopy(parts[(j - 6) * segments], staged, 4 * lanes);
        PipeBarrier<PIPE_V>();
      }
    }
    Gather(local, parts, order, 0, final);
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 1; i < segments; ++i) {
      Add(local, local, local[i * block], block);
      PipeBarrier<PIPE_V>();
    }
    auto z = out.AllocTensor<bfloat16_t>();
    Cast(z, local, RoundMode::CAST_RINT, n);
    out.EnQue(z);
    z = out.DeQue<bfloat16_t>();
    if constexpr (block == 24) {
      DataCopyExtParams bytes{1, block * sizeof(bfloat16_t), 0, 0, 0};
      DataCopyPad(y[base], z, bytes);
    } else {
      DataCopy(y[base], z, n);
    }
    out.FreeTensor(z);
    PipeBarrier<PIPE_V>();
  }
}
} // namespace infini_sum_columns
extern "C" __global__ __aicore__ void infini_sum_columns_bf16(
    GM_ADDR input, GM_ADDR output, uint32_t width) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (width == 1152)
    infini_sum_columns::run<9>(input, output, width);
  else
    infini_sum_columns::run<4>(input, output, width);
}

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
#include "aclrtlaunch_infini_sum_columns_bf16.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
using namespace infini_sum;

struct StripedSum final : sdk::Implementation<contracts::Sum> {
  struct Geometry {
    uint32_t groups, rows, width, parts;
  };
  static bool columns(const Tensor &x, int64_t axis) {
    if (x.ndim() != 2 || (axis != 0 && axis != -2) || x.size(0) != 4096 ||
        (x.size(1) != 1152 && x.size(1) != 4304) || x.stride(0) != 1 || x.stride(1) != 4096)
      return false;
    int32_t major, minor, patch;
    return aclrtGetVersion(&major, &minor, &patch) == ACL_SUCCESS &&
           major == 1 && minor == 17 && patch == 0;
  }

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
    // A device match alone does not exclude a stream from a different
    // ACL context on the same card. Query only, never change the switch.
    uint32_t ignored = 0;
    if (!owner.valid() || owner.device != c.device ||
        aclrtGetStreamOverflowSwitch(c.stream, &ignored) != ACL_SUCCESS)
      return Support::No("Striped Sum requires a compatible InfiniRT stream");
    // The Sum rule validates the axis, shapes, matching types and disjoint storage.
    if (a.input.dtype() != DataType::kBFloat16 || !a.input.numel() || a.input.ndim() > 8 ||
        !a.out.IsContiguous() || !v.dim || v.dim->size() != 1)
      return Support::No("Striped Sum requires a single BF16 axis and dense result");
    if (!a.input.IsContiguous())
      return columns(a.input, v.dim->front()) ? Support::Yes()
          : Support::No("Column Sum requires a validated transposed vision gradient");
    if (!geometry(a.input, v.dim->front()).parts)
      return Support::No("Striped Sum requires contiguous BF16 pairs or aligned columns");
    return Support::Yes();
  }

  StripedSum(const Context &, const Args &a, const Attrs &v)
      : g(a.input.IsContiguous() ? geometry(a.input, v.dim->front()) : Geometry{}) {
    if (aclrtGetCurrentContext(&prepared) != ACL_SUCCESS || !prepared)
      throw std::runtime_error("Striped Sum requires an active ACL context");
  }
  Support binding_support(const Context &) const override {
    aclrtContext current = nullptr;
    return aclrtGetCurrentContext(&current) == ACL_SUCCESS && current == prepared
        ? Support::Yes() : Support::No("Striped Sum ACL context changed");
  }
  void execute(const Context &c, const Args &a, const Attrs &) override {
    if (!g.parts) {
      check(aclrtlaunch_infini_sum_columns_bf16(48, static_cast<aclrtStream>(c.stream),
                                                ptr(a.input), ptr(a.out), a.input.size(1)));
      return;
    }
    check(aclrtlaunch_infini_sum_striped(g.groups * g.parts, static_cast<aclrtStream>(c.stream),
                                        ptr(a.input), ptr(a.out), g.rows, g.width, g.parts));
  }
  Geometry g;
  aclrtContext prepared = nullptr;
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(VARIANT, StripedSum)

#include "../../device.h"

namespace {
constexpr int strip_bytes = 64 * 1024;
constexpr int short_bytes = 2048;
constexpr int rows_per_task = 4;
constexpr int strips_per_row = 4;
} // namespace

void launch_bang_copy_pitched(const void *, void *, int, int, int, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
// Strides and widths are in bytes. A row start may exceed 2 GiB even
// when the pitch and the span of one four-row DMA fit in signed int.
__mlu_global__ void gather_rows(const char *src, char *dst, int pitch, int width) {
  __nram__ char buffer[rows_per_task * short_bytes];
  const int row = taskId * rows_per_task;
  __memcpy(buffer, src + static_cast<long long>(row) * pitch, width,
           GDRAM2NRAM, width, pitch, rows_per_task - 1);
  __memcpy(dst + row * width, buffer, rows_per_task * width, NRAM2GDRAM);
}

template<int Capacity>
__mlu_global__ void gather_strips(const char *src, char *dst, int pitch, int width) {
  __nram__ char buffer[Capacity];
  const int row = taskId / strips_per_row;
  // Split on element boundaries. Do not read row padding on the last task.
  const int step = ((width / 2 + strips_per_row - 1) / strips_per_row) * 2;
  const int offset = (taskId % strips_per_row) * step;
  const int count = width - offset < step ? width - offset : step;
  __memcpy(buffer, src + static_cast<long long>(row) * pitch + offset, count, GDRAM2NRAM);
  __memcpy(dst + row * width + offset, buffer, count, NRAM2GDRAM);
}
} // namespace

void launch_bang_copy_pitched(const void *input, void *output, int rows, int pitch,
                              int width, cnrtQueue_t queue) {
  const auto *src = static_cast<const char *>(input);
  auto *dst = static_cast<char *>(output);
  check_bang_launch();
  if (width <= short_bytes) {
    const cnrtDim3_t grid{unsigned(rows / rows_per_task), 1, 1};
    gather_rows<<<grid, cnrtFuncTypeBlock, queue>>>(src, dst, pitch, width);
  } else {
    const cnrtDim3_t grid{unsigned(rows * strips_per_row), 1, 1};
    if (width <= strips_per_row * strip_bytes)
      gather_strips<strip_bytes><<<grid, cnrtFuncTypeBlock, queue>>>(src, dst, pitch, width);
    else
      gather_strips<4 * strip_bytes><<<grid, cnrtFuncTypeBlock, queue>>>(src, dst, pitch, width);
  }
  check_bang_launch();
}
#else
#include <infini/ops/contracts/copy.h>
#include <infini/ops/online.h>
#include <climits>
#include <cstring>

namespace {
struct PitchedCopy final : sdk::Implementation<contracts::Copy> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    const auto &x = a.input;
    const auto &y = a.out;
    // Copy validation already enforces matching types, natural alignment
    // and disjoint spans. These different strides exclude exact aliases.
    if (x.dtype() != DataType::kBFloat16 || x.ndim() != 2 || x.shape() != y.shape() ||
        x.size(0) < 2 || x.size(0) > 32 || x.size(1) > 2 * strips_per_row * strip_bytes ||
        x.stride(1) != 1 || y.stride(1) != 1 || y.stride(0) != int(x.size(1)) ||
        x.stride(0) <= y.stride(0) || x.stride(0) > INT_MAX / 2)
      return Support::No("requires pitched BF16 rows and a dense destination");
    // Stay inside the common signed element-index domain of the default.
    if (x.stride(0) > (INT_MAX - int(x.size(1))) / int(x.size(0) - 1))
      return Support::No("pitched source exceeds the shared indexing domain");
    const int width = int(x.size(1)) * 2;
    if (width <= short_bytes) {
      if (width < 32 || x.size(0) % rows_per_task ||
          x.stride(0) > (INT_MAX - width) / (2 * (rows_per_task - 1)))
        return Support::No("short rows require complete groups within DMA range");
    } else if (width < 2 * strip_bytes) {
      return Support::No("row too short to split across four tasks");
    }
    cnrtDeviceProp_t prop{};
    if (ctx.device.type() != Device::Type::kCambricon || !active_queue(ctx) ||
        cnrtGetDeviceProperties(&prop, ctx.device.index()) != cnrtSuccess ||
        std::strcmp(prop.name, "MLU590-M9D") != 0)
      return Support::No("requires an active MLU590-M9D queue");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto &x = a.input;
    launch_bang_copy_pitched(x.data(), output_of(a.out), int(x.size(0)),
                             int(x.stride(0)) * 2, int(x.size(1)) * 2,
                             static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(CANDIDATE, PitchedCopy)

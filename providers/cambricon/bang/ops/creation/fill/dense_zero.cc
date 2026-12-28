#include "../../device.h"

void launch_bang_dense_zero(void *, int, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
// Materialize one reusable zero tile per task. Byte copies keep both the
// output's natural BF16 alignment and the last partial tile valid.
__mlu_global__ void zero_tiles(char *dst, int bytes) {
  constexpr int tile = 16384;
  __nram__ float zero[tile / sizeof(float)];
  __bang_write_value(zero, tile / sizeof(float), 0.f);
  for (int offset = taskId * tile; offset < bytes; offset += taskDim * tile) {
    const int count = bytes - offset < tile ? bytes - offset : tile;
    __memcpy(dst + offset, zero, count, NRAM2GDRAM);
  }
}
} // namespace

void launch_bang_dense_zero(void *dst, int bytes, cnrtQueue_t queue) {
  check_bang_launch();
  const cnrtDim3_t grid{32, 1, 1};
  zero_tiles<<<grid, cnrtFuncTypeBlock, queue>>>(static_cast<char *>(dst), bytes);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/fill.h>
#include <infini/ops/online.h>
#include <cstring>
#include <limits>

namespace {
struct DenseZero final : sdk::Implementation<contracts::Fill> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    const auto &out = a.out;
    // Bound byte offsets including the increment after the final store.
    // Limit dense BF16 storage to 512 MiB. Include the increment on
    // the last iteration of every worker in the signed offset bound.
    constexpr unsigned max_elements = 1u << 28;
    static_assert(2u * max_elements + 32u * 16384u <= std::numeric_limits<int>::max());
    if (v.value != 0. || std::signbit(v.value) || out.dtype() != DataType::kBFloat16 ||
        !out.IsContiguous() || out.numel() < 32768 || out.numel() > max_elements)
      return Support::No("requires dense BF16, positive zero and 64 KiB to 512 MiB");
    cnrtDeviceProp_t prop{};
    if (ctx.device.type() != Device::Type::kCambricon || !active_queue(ctx) ||
        cnrtGetDeviceProperties(&prop, ctx.device.index()) != cnrtSuccess ||
        std::strcmp(prop.name, "MLU590-M9D") != 0)
      return Support::No("requires an active MLU590-M9D queue");
    namespace rt = infini::rt::runtime;
    const auto owner = rt::CurrentGraphContext(static_cast<cnrtQueue_t>(ctx.stream));
    if (!owner.valid() || owner.scope != rt::GraphContext::Scope::Native || owner.device != ctx.device)
      return Support::No("requires a queue owned by the current MLU context");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    launch_bang_dense_zero(output_of(a.out), int(a.out.numel()) * 2,
                           static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif

INFINIOPS_IMPLEMENTATION(CANDIDATE, DenseZero)

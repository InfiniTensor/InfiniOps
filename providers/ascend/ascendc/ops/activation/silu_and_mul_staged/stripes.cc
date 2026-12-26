#ifdef INFINIOPS_ASCEND_KERNEL
// Each block owns a 32-byte aligned stripe of the logical output. Limit
// each transfer to one row's length so at most one gate/value gap is crossed.
extern "C" __global__ __aicore__ void infini_staged_stripes_bf16(
    GM_ADDR x, GM_ADDR y, uint32_t rows, uint32_t width) {
  constexpr unsigned tile = 7168;
  const unsigned step = width < tile ? width : tile;
  using namespace AscendC;
  using T = bfloat16_t;
  constexpr int depth = 2;
  TPipe pipe;
  TQue<QuePosition::VECIN, depth> inputs;
  TQue<QuePosition::VECOUT, depth> outputs;
  TBuf<QuePosition::VECCALC> scratch;
  pipe.InitBuffer(inputs, depth, 2 * tile * sizeof(T));
  pipe.InitBuffer(outputs, depth, tile * sizeof(T));
  pipe.InitBuffer(scratch, 3 * tile * sizeof(float));
  auto a = scratch.Get<float>();
  auto b = a[tile];
  auto c = a[2 * tile];
  GlobalTensor<T> src, dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(x));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(y));
  const unsigned count = rows * width / GetBlockNum();
  const unsigned start = GetBlockIdx() * count;
  for (unsigned done = 0; done < count; done += step) {
    const unsigned n = count - done < step ? count - done : step;
    const unsigned pos = start + done;
    const unsigned row = pos / width;
    const unsigned offset = pos + row * width;
    // At the boundary skip the other half of the packed input row.
    const unsigned left = (row + 1) * width - pos;
    const unsigned first = n < left ? n : left;
    auto in = inputs.AllocTensor<T>();
    DataCopy(in, src[offset], first);
    DataCopy(in[tile], src[offset + width], first);
    if (first < n) {
      DataCopy(in[first], src[offset + first + width], n - first);
      DataCopy(in[tile + first], src[offset + first + 2 * width], n - first);
    }
    inputs.EnQue(in);
    auto pair = inputs.DeQue<T>();
    auto result = outputs.AllocTensor<T>();
    Cast(a, pair, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Muls(c, a, -1.0f, n);
    PipeBarrier<PIPE_V>();
    Exp(b, c, n);
    PipeBarrier<PIPE_V>();
    Adds(c, b, 1.0f, n);
    PipeBarrier<PIPE_V>();
    Div(b, a, c, n);
    PipeBarrier<PIPE_V>();
    // Store the first rounding in UB before converting back for Mul.
    Cast(result, b, RoundMode::CAST_RINT, n);
    Cast(c, pair[tile], RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Cast(a, result, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    inputs.FreeTensor(pair);
    Mul(b, a, c, n);
    PipeBarrier<PIPE_V>();
    Cast(result, b, RoundMode::CAST_RINT, n);
    outputs.EnQue(result);
    auto ready = outputs.DeQue<T>();
    DataCopy(dst[pos], ready, n);
    outputs.FreeTensor(ready);
  }
}
#else
#include "../../launch.h"
#include "../../../../common/stream_context.h"
#include "aclrtlaunch_infini_staged_stripes_bf16.h"
#include <infini/ops/contracts/silu_and_mul_staged.h>
#include <infini/ops/online.h>
#include <limits>
#include <thread>

namespace {
using namespace infini::ops;
using Op = contracts::SiluAndMulStaged;
static_assert(Op::version == 2);

struct Stripes final : sdk::Implementation<Op> {
  static constexpr unsigned blocks = 32;
  static constexpr unsigned lanes = 32 / sizeof(std::uint16_t);

  using Binding = ascend::StreamBinding<aclrtStreamGetId>;

  static bool eager(const Context &ctx) {
    std::uint32_t ignored = 0;
    aclmdlRICaptureStatus status{};
    aclmdlRI graph = nullptr;
    return Binding::current(ctx).owner &&
           aclrtGetStreamOverflowSwitch(ctx.stream, &ignored) == ACL_SUCCESS &&
           aclmdlRICaptureGetInfo(ctx.stream, &status, &graph) == ACL_SUCCESS &&
           status == ACL_MODEL_RI_CAPTURE_STATUS_NONE;
  }

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    for (auto *t : {&a.input, &a.out}) {
      if (t->device() != ctx.device || t->dtype() != DataType::kBFloat16 ||
          t->ndim() != 2 || !t->IsContiguous() ||
          reinterpret_cast<std::uintptr_t>(t->data()) % 32)
        return Support::No("staged stripes require aligned contiguous BF16 matrices");
    }
    // Both the row split and the block split must be whole DMA blocks.
    // Bound the complete packed input, including the final value half.
    const auto rows = a.out.size(0), width = a.out.size(1);
    if (!rows || !width || width % lanes ||
        rows > std::numeric_limits<std::uint32_t>::max() / 2 / width ||
        (rows * width) % (blocks * lanes) || !eager(ctx))
      return Support::No("staged stripes require complete DMA blocks on an eager 910B2C stream");
    return Support::Yes();
  }

  Stripes(const Context &ctx, const Args &, const Attrs &) : binding(Binding::require(ctx)) {}

  Support binding_support(const Context &ctx) const override {
    const auto current = Binding::current(ctx);
    if (failed || std::this_thread::get_id() != worker || current.owner != binding.owner ||
        current.stream != binding.stream || current.stream_id != binding.stream_id)
      return Support::No("staged stripes require the original healthy worker, context and stream");
    return Support::Yes();
  }

  void execute(const Context &, const Args &a, const Attrs &) override {
    const auto status = aclrtlaunch_infini_staged_stripes_bf16(
        blocks, binding.stream, ascend::vector::ptr(a.input), ascend::vector::ptr(a.out),
        static_cast<std::uint32_t>(a.out.size(0)), static_cast<std::uint32_t>(a.out.size(1)));
    if (status != ACL_SUCCESS) {
      failed = true;
      ascend::vector::check(status);
    }
  }

  Binding binding;
  std::thread::id worker = std::this_thread::get_id();
  bool failed = false;
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(CANDIDATE, Stripes)

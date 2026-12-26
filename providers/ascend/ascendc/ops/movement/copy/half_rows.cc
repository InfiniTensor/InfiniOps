// Pack a half-width slice of [1,T,H,256] into dense [1,H,T,128].
// The live input address already selects the half. No floating-point work.
namespace infini_half_rows {
constexpr unsigned width = 128;
constexpr unsigned tile = 256;
}

#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_copy_half_rows(
    GM_ADDR src, GM_ADDR dst, uint32_t heads, uint32_t tokens) {
  using namespace AscendC;
  using namespace infini_half_rows;
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const uint32_t head = GetBlockIdx() % heads;
  const uint32_t start = GetBlockIdx() / heads * tile;
  const uint16_t count = tokens - start < tile ? tokens - start : tile;
  constexpr uint32_t bytes = width * sizeof(uint16_t);
  GlobalTensor<uint8_t> input, output;
  input.SetGlobalBuffer(src);
  output.SetGlobalBuffer(dst);
  TPipe pipe;
  TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> queue;
  pipe.InitBuffer(queue, 1, tile * bytes);
  auto local = queue.AllocTensor<uint8_t>();
  // GM gap is measured in bytes. Each row is already a multiple of 32,
  // so the output can be written as one contiguous span, even on tails.
  DataCopyExtParams load{count, bytes, (2 * heads - 1) * bytes, 0, 0};
  DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
  DataCopyPad(local, input[(start * heads + head) * (2 * bytes)], load, pad);
  queue.EnQue(local);
  auto ready = queue.DeQue<uint8_t>();
  DataCopyExtParams store{1, count * bytes, 0, 0, 0};
  DataCopyPad(output[(head * tokens + start) * bytes], ready, store);
  queue.FreeTensor(ready);
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/copy.h>
#include <infini/rt/extensions.h>
#include "aclrtlaunch_infini_copy_half_rows.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;

struct HalfRows final : sdk::Implementation<contracts::Copy> {
  HalfRows(const Context &c, const Args &, const Attrs &)
      : owner_(infini::rt::runtime::CurrentGraphContext(c.stream)) {}

  Support binding_support(const Context &c) const override {
    aclrtContext current = nullptr;
    if (aclrtGetCurrentContext(&current) != ACL_SUCCESS || !current || current != owner_.context)
      return Support::No("HalfRows Copy requires its original context");
    return Support::Yes();
  }

  static Support supports(const Context &c, const Args &a, const Attrs &) {
    const auto &x = a.input;
    if (x.dtype() != DataType::kBFloat16 || x.ndim() != 4 ||
        x.shape() != a.out.shape() || !a.out.IsContiguous() ||
        x.size(0) != 1 || (x.size(1) != 4 && x.size(1) != 8) ||
        x.size(2) < 128 || x.size(2) > 1024 || x.size(3) != infini_half_rows::width ||
        x.stride(3) != 1 || x.stride(2) != Tensor::Stride(256 * x.size(1)) ||
        x.stride(1) != 256)
      return Support::No("HalfRows Copy requires a BF16 transposed half-head slice and dense output");
    if (!active(c) || infini::rt::runtime_device_type() != c.device.type())
      return Support::No("HalfRows Copy requires an active Ascend910B2C stream");
    namespace rt = infini::rt::runtime;
    const auto owner = rt::CurrentGraphContext(static_cast<rt::Stream>(c.stream));
    // RT Scope::Current alone cannot distinguish a foreign stream on this
    // device. On CANN 9.1 this read-only query checks context compatibility.
    // Ignore the switch value and never modify stream state.
    uint32_t ignored = 0;
    if (!owner.valid() || !owner.context || owner.device != c.device ||
        aclrtGetStreamOverflowSwitch(c.stream, &ignored) != ACL_SUCCESS)
      return Support::No("HalfRows Copy requires a compatible InfiniRT stream");
    return Support::Yes();
  }

  void execute(const Context &c, const Args &a, const Attrs &) override {
    constexpr auto tile = infini_half_rows::tile;
    const uint32_t heads = a.input.size(1), tokens = a.input.size(2);
    const auto blocks = heads * ((tokens + tile - 1) / tile);
    check(aclrtlaunch_infini_copy_half_rows(blocks, static_cast<aclrtStream>(c.stream),
                                           ptr(a.input), ptr(a.out), heads, tokens));
  }

private:
  const infini::rt::runtime::GraphContext owner_;
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(VARIANT, HalfRows)

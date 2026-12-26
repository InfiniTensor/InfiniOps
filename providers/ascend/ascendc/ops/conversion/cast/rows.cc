namespace infini_cast_rows {
constexpr unsigned rows = 8;
constexpr unsigned tile = 8192;
} // namespace infini_cast_rows

#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_cast_shard_rows(
    GM_ADDR input, GM_ADDR output, uint32_t width, uint32_t pitch,
    uint32_t tiles, uint32_t aligned) {
  using namespace AscendC;
  using namespace infini_cast_rows;
  GlobalTensor<bfloat16_t> x;
  GlobalTensor<float> y;
  x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
  y.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> loads;
  TQue<QuePosition::VECOUT, 2> stores;
  pipe.InitBuffer(loads, 2, tile * sizeof(bfloat16_t));
  pipe.InitBuffer(stores, 2, tile * sizeof(float));
  for (uint32_t job = GetBlockIdx(); job < rows * tiles; job += GetBlockNum()) {
    const uint32_t row = job / tiles;
    const uint32_t col = (job % tiles) * tile;
    const uint32_t n = width - col < tile ? width - col : tile;
    auto raw = loads.AllocTensor<bfloat16_t>();
    if (aligned) {
      DataCopy(raw, x[row * width + col], n);
    } else {
      DataCopyExtParams read{1, 2 * n, 0, 0, 0};
      DataCopyPad(raw, x[row * width + col], read,
                  DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
    }
    loads.EnQue(raw);
    auto src = loads.DeQue<bfloat16_t>();
    auto dst = stores.AllocTensor<float>();
    Cast(dst, src, RoundMode::CAST_NONE, n);
    stores.EnQue(dst);
    loads.FreeTensor(src);
    auto ready = stores.DeQue<float>();
    if (aligned) {
      DataCopy(y[row * pitch + col], ready, n);
    } else {
      DataCopyExtParams write{1, 4 * n, 0, 0, 0};
      DataCopyPad(y[row * pitch + col], ready, write);
    }
    stores.FreeTensor(ready);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/cast.h>
#include <infini/rt/extensions.h>
#include "aclrtlaunch_infini_cast_shard_rows.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
using namespace infini_cast_rows;

// A slice of a rank-major FP32 gradient buffer. No temporary dense copy,
// cached address or stream state. Existing dense and transpose paths stay disjoint.
struct ShardRows final : sdk::Implementation<contracts::Cast> {
  const uint32_t width, pitch, tiles;

  static Support supports(const Context &c, const Args &a, const Attrs &) {
    const auto &x = a.input;
    const auto &y = a.out;
    if (x.dtype() != DataType::kBFloat16 || y.dtype() != DataType::kFloat32 ||
        x.ndim() != 2 || x.size(0) != rows || !x.size(1) || x.shape() != y.shape() ||
        !dense(x) || y.stride(1) != 1 || y.stride(0) <= 0 ||
        size_t(y.stride(0)) <= x.size(1) || size_t(y.stride(0)) > UINT32_MAX / rows ||
        reinterpret_cast<uintptr_t>(x.data()) % 2 || reinterpret_cast<uintptr_t>(y.data()) % 4)
      return Support::No("AscendC row Cast needs dense BF16 and eight separate pitched FP32 rows");
    if (!active(c) || infini::rt::runtime_device_type() != c.device.type())
      return Support::No("AscendC row Cast requires an active Ascend910B2C stream");
    namespace rt = infini::rt::runtime;
    const auto owner = rt::CurrentGraphContext(static_cast<rt::Stream>(c.stream));
    // CurrentGraphContext may report just the thread's context. Check that
    // the stream is usable there without changing its overflow policy.
    uint32_t ignored = 0;
    if (!owner.valid() || owner.device != c.device ||
        aclrtGetStreamOverflowSwitch(c.stream, &ignored) != ACL_SUCCESS)
      return Support::No("AscendC row Cast needs a matching stream context");
    return Support::Yes();
  }

  ShardRows(const Context &, const Args &a, const Attrs &)
      : width(a.input.size(1)), pitch(a.out.stride(0)), tiles((width + tile - 1) / tile) {}

  void execute(const Context &c, const Args &a, const Attrs &) override {
    // Both the base addresses and every row start must be DMA block aligned.
    const bool aligned = width % 16 == 0 && pitch % 8 == 0 &&
                         reinterpret_cast<uintptr_t>(a.input.data()) % 32 == 0 &&
                         reinterpret_cast<uintptr_t>(a.out.data()) % 32 == 0;
    check(aclrtlaunch_infini_cast_shard_rows(std::min(40u, rows * tiles),
        static_cast<aclrtStream>(c.stream), ptr(a.input), ptr(a.out), width, pitch, tiles, aligned));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, ShardRows)

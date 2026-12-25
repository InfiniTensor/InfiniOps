#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_per_channel_quant_i8(
    GM_ADDR x, GM_ADDR packed, GM_ADDR scale, int64_t rows, int64_t width, int dtype) {
  using namespace infini_vector;
  for (int64_t i = 0; i < rows; ++i) {
    float high = 0.f;
    for (int64_t j = 0; j < width; ++j) {
      float v = absf(read(x, i * width + j, dtype));
      high = high > v ? high : v;
    }
    float s = high / 127.f;
    if (s < 1e-8f) s = 1e-8f;
    put<float>(scale, i, s);
    float inverse = 1.f / s;
    for (int64_t j = 0; j < width; ++j)
      put<int8_t>(packed, i * width + j, quant(read(x, i * width + j, dtype) * inverse));
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/per_channel_quant_i8.h>
#include "aclrtlaunch_infini_per_channel_quant_i8.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::PerChannelQuantI8> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.x.IsContiguous() && a.packed.IsContiguous() && a.scale.IsContiguous())
        ? Support::Yes() : Support::No("AscendC PerChannelQuantI8 requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_per_channel_quant_i8(1, static_cast<aclrtStream>(c.stream),
        ptr(a.x), ptr(a.packed), ptr(a.scale), a.x.size(0), a.x.size(1), type(a.x)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)

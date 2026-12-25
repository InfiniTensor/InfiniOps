#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_per_tensor_quant_i8(
    GM_ADDR x, GM_ADDR packed, GM_ADDR scale, int64_t rows, int64_t width,
    int64_t xs, int64_t ps, int dtype, int fixed) {
  using namespace infini_vector;
  float s;
  if (fixed) {
    s = get<float>(scale, 0);
  } else {
    float high = 0.f;
    for (int64_t i = 0; i < rows; ++i) {
      for (int64_t j = 0; j < width; ++j) {
        float v = absf(read(x, i * xs + j, dtype));
        high = high > v ? high : v;
      }
    }
    // Publish exactly one FP32 value using the MTE3 atomic maximum.
    // Reload via MTE2, bypassing any stale scalar cache line for scale.
    using namespace AscendC;
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, 64);
    auto candidate = scratch.Get<float>();
    auto updated = candidate[8];
    GlobalTensor<float> target;
    target.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scale), 1);
    candidate.SetValue(0, high / 127.f);
    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams scalar{1, sizeof(float), 0, 0, 0};
    SetAtomicMax<float>();
    DataCopyPad(target, candidate, scalar);
    PipeBarrier<PIPE_ALL>();
    SetAtomicNone();
    DataCopyPadExtParams<float> no_pad{false, 0, 0, 0};
    DataCopyPad(updated, target, scalar, no_pad);
    PipeBarrier<PIPE_ALL>();
    s = updated.GetValue(0);
  }
  float inv = 1.f / s;
  for (int64_t i = 0; i < rows; ++i)
    for (int64_t j = 0; j < width; ++j)
      put<int8_t>(packed, i * ps + j, quant(read(x, i * xs + j, dtype) * inv));
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/per_tensor_quant_i8.h>
#include "aclrtlaunch_infini_per_tensor_quant_i8.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::PerTensorQuantI8> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && ((a.x.IsContiguous() && a.packed.IsContiguous()) ||
                        (a.x.ndim() == 2 && a.x.strides()[1] == 1 && a.packed.strides()[1] == 1))
        ? Support::Yes() : Support::No("AscendC PerTensorQuantI8 requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    bool matrix = a.x.ndim() == 2;
    check(aclrtlaunch_infini_per_tensor_quant_i8(1, static_cast<aclrtStream>(c.stream),
        ptr(a.x), ptr(a.packed), ptr(a.scale), matrix ? a.x.size(0) : 1,
        matrix ? a.x.size(1) : a.x.numel(), matrix ? a.x.strides()[0] : 0,
        matrix ? a.packed.strides()[0] : 0, type(a.x), v.is_static));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)

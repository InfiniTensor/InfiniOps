#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_rms_norm_gate_mul(
    GM_ADDR x, GM_ADDR w, GM_ADDR gate, GM_ADDR out, int64_t rows, int64_t width,
    int64_t heads, int64_t g0, int64_t g1, float eps, int dtype, int wt, int sigmoid) {
  using namespace infini_vector;
  Math math;
  for (int64_t row = 0; row < rows; ++row) {
    float sum = 0.f;
    for (int64_t j = 0; j < width; ++j) {
      float v = read(x, row * width + j, dtype);
      sum += v * v;
    }
    float inv = 1.f / math.sqrt(sum / float(width) + eps);
    for (int64_t j = 0; j < width; ++j) {
      float g = read(gate, (row / heads) * g0 + (row % heads) * g1 + j, dtype);
      float mul = rounded(math.sigmoid(g) * (sigmoid ? 1.f : g), dtype);
      float norm = rounded(read(x, row * width + j, dtype) * inv * read(w, j, wt), dtype);
      write(out, row * width + j, dtype, norm * mul);
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/rms_norm_gate_mul.h>
#include "aclrtlaunch_infini_rms_norm_gate_mul.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::RmsNormGateMul> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.input.IsContiguous() && a.weight.IsContiguous() && a.out.IsContiguous())
        ? Support::Yes() : Support::No("AscendC RmsNormGateMul requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_rms_norm_gate_mul(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.weight), ptr(a.gate), ptr(a.out), a.input.size(0), a.input.size(1),
        a.gate.size(1), a.gate.strides()[0], a.gate.strides()[1], v.eps, type(a.input),
        type(a.weight), v.sigmoid_gate));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)

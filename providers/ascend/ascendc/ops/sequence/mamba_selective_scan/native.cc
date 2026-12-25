#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_mamba_selective_scan(
    GM_ADDR out, GM_ADDR x, GM_ADDR dt, GM_ADDR b, GM_ADDR c, GM_ADDR al,
    GM_ADDR d, GM_ADDR gate, GM_ADDR bias, GM_ADDR state, int64_t batch, int64_t tokens,
    int64_t channels, int64_t width, int dtype, int at, int dtp,
    int64_t xs0, int64_t xs1, int64_t xs2,
    int64_t ts0, int64_t ts1, int64_t ts2,
    int64_t gs0, int64_t gs1, int64_t gs2,
    int64_t ys0, int64_t ys1, int64_t ys2,
    int64_t ss0, int64_t ss1, int64_t ss2) {
  using namespace infini_vector;
  Math math;
  for (int64_t i = 0; i < batch; ++i) {
    for (int64_t j = 0; j < tokens; ++j) {
      for (int64_t h = 0; h < channels; ++h) {
        float value = read(x, i*xs0 + j*xs1 + h*xs2, dtype);
        float z = read(dt, i*ts0 + j*ts1 + h*ts2, dtype) + read(bias, h, dtype);
        float step = z > 20.f ? z : z < -10.f ? math.exp(z) : math.log(1.f + math.exp(z));
        float sum = 0;
        for (int64_t r = 0; r < width; ++r) {
          int64_t pos = i*ss0 + h*ss1 + r*ss2;
          int64_t p = (i * tokens + j) * width + r;
          float rate = -math.exp(read(al, h * width + r, at));
          float next = math.exp(rate * step) * get<float>(state, pos) + step * read(b, p, dtype) * value;
          put<float>(state, pos, next);
          sum += next * read(c, p, dtype);
        }
        float g = read(gate, i*gs0 + j*gs1 + h*gs2, dtype);
        write(out, i*ys0 + j*ys1 + h*ys2, dtype, (sum + read(d, h, dtp) * value) * (g * math.sigmoid(g)));
      }
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/mamba_selective_scan.h>
#include "aclrtlaunch_infini_mamba_selective_scan.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::MambaSelectiveScan> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.b.IsContiguous() &&
                        a.c.IsContiguous() &&
                        a.a_log.IsContiguous() &&
                        a.d.IsContiguous() &&
                        a.dt_bias.IsContiguous())
        ? Support::Yes() : Support::No("AscendC MambaSelectiveScan requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_mamba_selective_scan(1, static_cast<aclrtStream>(c.stream),
        ptr(a.output), ptr(a.x), ptr(a.dt), ptr(a.b), ptr(a.c), ptr(a.a_log), ptr(a.d),
        ptr(a.gate), ptr(a.dt_bias), ptr(a.state), a.x.size(0), a.x.size(1), a.x.size(2),
        a.b.size(2), type(a.x), type(a.a_log), type(a.d),
        a.x.strides()[0], a.x.strides()[1], a.x.strides()[2],
        a.dt.strides()[0], a.dt.strides()[1], a.dt.strides()[2],
        a.gate.strides()[0], a.gate.strides()[1], a.gate.strides()[2],
        a.output.strides()[0], a.output.strides()[1], a.output.strides()[2],
        a.state.strides()[0], a.state.strides()[1], a.state.strides()[2]));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)

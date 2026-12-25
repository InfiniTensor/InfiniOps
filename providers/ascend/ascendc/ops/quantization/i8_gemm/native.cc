#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_i8_gemm(
    GM_ADDR out, GM_ADDR a, GM_ADDR b, GM_ADDR sa, GM_ADDR sb, GM_ADDR bias,
    int64_t m, int64_t n, int64_t k, int64_t as0, int64_t bs1, int64_t cs0,
    int64_t sas, int64_t sbs, int64_t bias0, int dtype) {
  using namespace infini_vector;
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      int32_t sum = 0;
      for (int64_t p = 0; p < k; ++p)
        sum += int32_t(get<int8_t>(a, i * as0 + p)) * int32_t(get<int8_t>(b, j * bs1 + p));
      float result = float(sum) * (get<float>(sa, i * sas) * get<float>(sb, j * sbs));
      if (bias) result += read(bias, i * bias0 + j, dtype);
      write(out, i * cs0 + j, dtype, result);
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/i8_gemm.h>
#include "aclrtlaunch_infini_i8_gemm.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::I8Gemm> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.a.strides()[1] == 1 && a.b.strides()[0] == 1 &&
                        a.c.strides()[1] == 1 && (!a.bias || a.bias->strides()[1] == 1))
        ? Support::Yes() : Support::No("AscendC I8Gemm requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_i8_gemm(1, static_cast<aclrtStream>(c.stream),
        ptr(a.c), ptr(a.a), ptr(a.b), ptr(a.a_scale), ptr(a.b_scale),
        a.bias ? ptr(*a.bias) : nullptr, a.c.size(0), a.c.size(1), a.a.size(1),
        a.a.strides()[0], a.b.strides()[1], a.c.strides()[0], a.a_scale.strides()[0],
        a.b_scale.strides()[0], a.bias ? a.bias->strides()[0] : 0, type(a.c)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)

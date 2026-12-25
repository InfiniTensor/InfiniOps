#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_silu_and_mul(
    GM_ADDR x, GM_ADDR y, int64_t rows, int64_t width,
    int64_t xr, int64_t xs, int64_t yr, int64_t ys) {
  using namespace infini_vector;
  for (int64_t i = 0; i < rows; ++i)
    for (int64_t j = 0; j < width; ++j) {
      int64_t base = i * xr + j * xs;
      uint64_t a = get<uint64_t>(x, base);
      uint64_t z = f64::mul(f64::mul(a, f64::sigmoid(a)), get<uint64_t>(x, base + width * xs));
      put<uint64_t>(y, i * yr + j * ys, z);
    }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/silu_and_mul.h>
#include "aclrtlaunch_infini_storage_silu_and_mul.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::SiluAndMul> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (wide(a.out) && a.out.ndim() >= 1 && a.out.ndim() <= 2)
        ? Support::Yes() : Support::No("AscendC SiluAndMul requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_silu_and_mul(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.out), a.out.ndim() == 1 ? 1 : a.out.size(0), a.out.size(-1),
        a.input.ndim() == 1 ? 0 : a.input.strides()[0], a.input.strides().back(),
        a.out.ndim() == 1 ? 0 : a.out.strides()[0], a.out.strides().back()));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)

#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_per_tensor_dequant_i8(
    GM_ADDR x, GM_ADDR packed, GM_ADDR scale, int64_t rows, int64_t width,
    int64_t xs, int64_t ps, int dtype, int fixed) {
  using namespace infini_vector;
  float s = get<float>(scale, 0);
  for (int64_t i = 0; i < rows; ++i)
    for (int64_t j = 0; j < width; ++j)
      write(x, i * xs + j, dtype, float(get<int8_t>(packed, i * ps + j)) * s);
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/per_tensor_dequant_i8.h>
#include "aclrtlaunch_infini_per_tensor_dequant_i8.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::PerTensorDequantI8> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && ((a.x.IsContiguous() && a.packed.IsContiguous()) ||
                        (a.x.ndim() == 2 && a.x.strides()[1] == 1 && a.packed.strides()[1] == 1))
        ? Support::Yes() : Support::No("AscendC PerTensorDequantI8 requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    bool matrix = a.x.ndim() == 2;
    check(aclrtlaunch_infini_per_tensor_dequant_i8(1, static_cast<aclrtStream>(c.stream),
        ptr(a.x), ptr(a.packed), ptr(a.scale), matrix ? a.x.size(0) : 1,
        matrix ? a.x.size(1) : a.x.numel(), matrix ? a.x.strides()[0] : 0,
        matrix ? a.packed.strides()[0] : 0, type(a.x), 1));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)

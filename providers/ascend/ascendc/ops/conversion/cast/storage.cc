#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_cast(
    GM_ADDR x, GM_ADDR y, int64_t count, int bytes, int boolean) {
  using namespace infini_vector;
  // Exponent arithmetic truncates toward zero even beyond the signed I64 range.
  for (int64_t i = 0; i < count; ++i) {
    uint32_t bits = get<uint32_t>(x, i);
    int power = int((bits >> 23) & 255U) - 127;
    uint64_t mantissa = (bits & 0x7fffffU) | 0x800000U;
    uint64_t value = 0;
    if (boolean) value = (bits & 0x7fffffffU) != 0;
    else if (power >= 0 && power < 64) {
      value = power >= 23 ? mantissa << (power - 23) : mantissa >> (23 - power);
      if (bits >> 31) value = uint64_t(0) - value;
    }
    store_word(y, i, bytes, value);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/cast.h>
#include "aclrtlaunch_infini_storage_cast.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::Cast> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.input.dtype() == DataType::kFloat32 && (integral(a.out) || a.out.dtype() == DataType::kBool) &&
                        dense(a.input) && dense(a.out))
        ? Support::Yes() : Support::No("AscendC Cast requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_cast(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.out), a.out.numel(), a.out.element_size(), a.out.dtype() == DataType::kBool));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)

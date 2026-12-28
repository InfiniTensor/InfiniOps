#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_relu(
    GM_ADDR x, GM_ADDR y, int64_t count, int bytes, int sign, int fp64, int backwards) {
  using namespace infini_vector;
  uint64_t high_bit = uint64_t(1) << (8 * bytes - 1);
  // Overlapping dense tensors follow the same traversal rule as memmove.
  for (int64_t j = 0; j < count; ++j) {
    int64_t i = backwards ? count - 1 - j : j;
    uint64_t bits = load_word(x, i, bytes);
    uint64_t magnitude = bits & (high_bit - 1);
    bool negative = sign && (bits & high_bit);
    if (fp64 && (!magnitude || magnitude > 0x7ff0000000000000ULL)) negative = false;
    store_word(y, i, bytes, negative ? 0 : bits);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/relu.h>
#include "aclrtlaunch_infini_storage_relu.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::Relu> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!raw_storage(a.out)) return Support::No("domain.dtype: out requires integer or FP64 storage");
    if (!dense(a.input)) return Support::No("domain.layout: input must be dense");
    if (!dense(a.out)) return Support::No("domain.layout: out must be dense");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_relu(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.out), a.out.numel(), a.out.element_size(),
        a.out.dtype() != DataType::kUInt8, wide(a.out), uintptr_t(ptr(a.out)) > uintptr_t(ptr(a.input))));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)

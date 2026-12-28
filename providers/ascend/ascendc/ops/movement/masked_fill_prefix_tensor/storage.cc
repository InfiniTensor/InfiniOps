#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_masked_fill_prefix_tensor(
    GM_ADDR x, GM_ADDR mask, GM_ADDR value, GM_ADDR y, int64_t count, int64_t block, int bytes) {
  using namespace infini_vector;
  if (!count) return;
  uint64_t fill = load_word(value, 0, bytes);
  for (int64_t i = 0; i < count; ++i)
    store_word(y, i, bytes, get<uint8_t>(mask, i / block) ? fill : load_word(x, i, bytes));
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/masked_fill_prefix_tensor.h>
#include "aclrtlaunch_infini_storage_masked_fill_prefix_tensor.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::MaskedFillPrefixTensor> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (a.input.dtype() != DataType::kFloat16) return Support::No("domain.dtype: input requires FP16");
    if (!all_dense({&a.input, &a.mask, &a.value, &a.out}))
      return Support::No("domain.layout: requires dense tensor arguments");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_masked_fill_prefix_tensor(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.mask), ptr(a.value), ptr(a.out), a.out.numel(),
        a.mask.numel() ? a.out.numel() / a.mask.numel() : 0, a.out.element_size()));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)

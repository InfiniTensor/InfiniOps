#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_embedding(
    GM_ADDR ids, GM_ADDR table, GM_ADDR out, int64_t count, int64_t rows, int64_t width, int bytes) {
  using namespace infini_vector;
  for (int64_t i = 0; i < count; ++i) {
    uint64_t row = get<uint64_t>(ids, i);
    if (row >= uint64_t(rows)) continue;
    for (int64_t j = 0; j < width; ++j)
      store_word(out, i * width + j, bytes, load_word(table, row * width + j, bytes));
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/embedding.h>
#include "aclrtlaunch_infini_storage_embedding.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::Embedding> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (!v.max_norm && a.input.dtype() == DataType::kUInt64 && all_dense({&a.input, &a.weight, &a.out}))
        ? Support::Yes() : Support::No("AscendC Embedding requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_embedding(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.weight), ptr(a.out), a.input.numel(), a.weight.size(0),
        a.weight.size(1), a.out.element_size()));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)

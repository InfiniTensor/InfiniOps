#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_ple_embedding_lookup(
    GM_ADDR ids, GM_ADDR table, GM_ADDR out, int64_t count, int64_t width,
    int64_t rows, int64_t shard, int first, int dtype) {
  using namespace infini_vector;
  for (int64_t i = 0; i < count; ++i) {
    int64_t id = get<int64_t>(ids, i);
    bool match = id >= 0 && id / rows == shard;
    if (!match && !first) continue;
    for (int64_t j = 0; j < width; ++j) {
      int64_t pos = id % rows * width + j;
      if (dtype == 0) put<uint32_t>(out, i * width + j, match ? get<uint32_t>(table, pos) : 0);
      else put<uint16_t>(out, i * width + j, match ? get<uint16_t>(table, pos) : 0);
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/ple_embedding_lookup.h>
#include "aclrtlaunch_infini_ple_embedding_lookup.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::PleEmbeddingLookup> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (true)
        ? Support::Yes() : Support::No("AscendC PleEmbeddingLookup requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    for (std::size_t i = 0; i < a.shards.size(); ++i)
      check(aclrtlaunch_infini_ple_embedding_lookup(1, static_cast<aclrtStream>(c.stream),
        ptr(a.ids), ptr(a.shards[i]), ptr(a.out), a.ids.numel(), a.shards[i].size(1),
        v.rows_per_shard, v.first_shard + i, i == 0, type(a.out)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)

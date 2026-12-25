#include "../../inference.h"

struct BangPleEmbeddingLookup {
  BangArray ids, out;
  BangArray shards[8];
  int count, first, width, rows, tables;
};
void launch_bang_ple_embedding_lookup_strided(BangPleEmbeddingLookup, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangPleEmbeddingLookup a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int id = read_index(a.ids, i / a.width, INT32_MAX);
    const int table = id < 0 ? -1 : id/a.rows - a.first;
    store(a.out, i, table < 0 || table >= a.tables ? 0.f :
        load(a.shards[table], (id%a.rows)*a.width + i%a.width));
  }
}
} // namespace
void launch_bang_ple_embedding_lookup_strided(BangPleEmbeddingLookup a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/ple_embedding_lookup.h>
namespace {
struct Native final : Numeric<contracts::PleEmbeddingLookup> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU PleEmbeddingLookup exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.shards.size() <= 8 && v.rows_per_shard > 0 &&
           v.rows_per_shard <= INT32_MAX && v.first_shard <= INT32_MAX / v.rows_per_shard - 8;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    BangPleEmbeddingLookup desc{
        array_of(a.ids), array_of(a.out), {}, int(a.out.numel()), int(v.first_shard), int(a.shards[0].size(1)),
        int(v.rows_per_shard), int(a.shards.size())};
    for (std::size_t i = 0; i < a.shards.size(); ++i) desc.shards[i] = array_of(a.shards[i]);
    launch_bang_ple_embedding_lookup_strided(desc, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)

#include "test-paged/attention_with_kv_cache_v2.h"
#include "test-paged/flash_attn_varlen_func_v2.h"
#include "test-paged/reshape_and_cache_flash_v2.h"

#include <array>
#include <stdexcept>

using namespace infini::ops;
namespace {
void check(bool ok) {
  if (!ok) throw std::runtime_error("paged attention contract regression");
}
} // namespace

int main() {
  using Write = contracts::ReshapeAndCacheFlashV2;
  using Prefill = contracts::FlashAttnVarlenFuncV2;
  using Decode = contracts::FlashAttnWithKvcacheV2;
  const Device device(Device::Type::kCpu, 0);
  const Context ctx(device);
  constexpr auto f = DataType::kFloat32, i = DataType::kInt32;
  std::array<float, 32> cache{}, keys{}, values{}, queries{}, outputs{};
  std::int64_t slots[] = {0, 3};
  int cu[] = {0, 2}, blocks[] = {0, 1}, lengths[] = {2};
  Tensor k(keys.data(), {2, 1, 4}, f, device), v(values.data(), {2, 1, 2}, f, device);
  Tensor kc(cache.data(), {2, 2, 1, 4}, f, device, {12, 6, 6, 1});
  Tensor vc(cache.data() + 4, {2, 2, 1, 2}, f, device, {12, 6, 6, 1});
  Tensor idx(slots, {2}, DataType::kInt64, device);
  const Write::Args write{k, v, idx, kc, vc};
  check(bool(Write::validate(ctx, write, {}, true)));
  Tensor overlap(cache.data() + 3, vc.shape(), f, device, vc.strides());
  check(!Write::validate(ctx, {k, v, idx, kc, overlap}, {}, true)); // intersects K
  Tensor short_v(values.data(), {1, 1, 2}, f, device);
  check(!Write::validate(ctx, {k, short_v, idx, kc, vc}, {}, false));
  Tensor cq(cu, {2}, i, device), table(blocks, {1, 2}, i, device);
  Tensor q(queries.data(), {2, 2, 4}, f, device), out(outputs.data(), {2, 2, 2}, f, device);
  Prefill::Args pre{q, kc, vc, cq, cq, table, out};
  check(bool(Prefill::validate(ctx, pre, {2, 4, {}}, true)));
  check(!Prefill::validate(ctx, pre, {2, 5, {}}, true));
  check(!Prefill::validate(ctx, {q, kc, vc, cq, cq, table, q}, {2, 4, {}}, true));
  Tensor query(queries.data(), {1, 1, 2, 4}, f, device);
  Tensor result(outputs.data(), {1, 1, 2, 2}, f, device);
  Decode::Args dec{query, kc, vc, Tensor(lengths, {1}, i, device), table, result};
  check(bool(Decode::validate(ctx, dec, {4, {}}, true)));
  check(!Decode::validate(ctx, dec, {5, {}}, true));
  auto meta = Decode::metadata(dec);
  Tensor rebound(values.data(), result.shape(), f, device);
  check(Decode::matches_metadata({query, kc, vc, dec.cache_seqlens, table, rebound}, meta));
  Tensor wider(values.data(), {2, 2, 1, 3}, f, device);
  const Decode::Args changed{query, kc, wider, dec.cache_seqlens, table, result};
  check(!Decode::matches_metadata(changed, meta) && !Decode::validate(ctx, changed, {}, true));
  Tensor wrong_table(blocks, {2, 1}, i, device);
  check(!Decode::validate(ctx, {query, kc, vc, dec.cache_seqlens, wrong_table, result}, {}, true));
  Tensor aliased(queries.data(), result.shape(), f, device);
  check(!Decode::validate(ctx, {query, kc, vc, dec.cache_seqlens, table, aliased}, {}, true));
  for (auto x : cache) check(x == 0);
}

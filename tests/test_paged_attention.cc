#include "test-paged/paged_causal_decode.h"
#include "test-paged/paged_causal_prefill.h"
#include "test-paged/write_paged_kv.h"
#ifdef TEST_KV_CACHE
#include "test-paged/attention_with_kv_cache.h"
#endif

#include <array>
#include <stdexcept>
#include <string>

using namespace infini::ops;
namespace {
void check(bool ok) {
  if (!ok) throw std::runtime_error("paged attention contract regression");
}
#ifdef TEST_KV_CACHE
void check_kv_bounds(const Context &ctx) {
  using Kv = contracts::FlashAttnWithKvcache;
  constexpr auto f = DataType::kFloat32, i = DataType::kInt32;
  float q[16]{}, out[16]{}, keys[16]{}, values[16]{}, k[12]{}, v[12]{}, table[8]{};
  std::int32_t lengths[] = {0}, pages[] = {0, 1};
  Kv::Args args{Tensor(q, {1, 4, 1, 4}, f, ctx.device),
                Tensor(keys, {2, 2, 1, 4}, f, ctx.device),
                Tensor(values, {2, 2, 1, 4}, f, ctx.device),
                Tensor(out, {1, 4, 1, 4}, f, ctx.device)};
  const auto expect = [&](std::int64_t bound, bool ok, bool causal = false, bool local = false) {
    Kv::Attrs attrs;
    attrs.logical_kv_upper_bound = bound;
    attrs.causal = causal;
    if (local) attrs.window_size = {2, 0};
    for (bool storage : {false, true}) {
      auto support = Kv::validate(ctx, args, attrs, storage);
      if (bool(support) != ok)
        throw std::runtime_error("unexpected KV support at bound " + std::to_string(bound) +
                                 (support ? " (accepted)" : " (rejected)"));
    }
  };
  expect(0, true);
  expect(-1, false);
  expect(1, false); // implicit length consumes the entire dense row
  expect(2, true);
  args.cache_seqlens.emplace(lengths, Tensor::Shape{1}, i, ctx.device);
  expect(1, true);
  expect(3, false);
  args.k.emplace(k, Tensor::Shape{1, 3, 1, 4}, f, ctx.device);
  args.v.emplace(v, Tensor::Shape{1, 3, 1, 4}, f, ctx.device);
  expect(0, false); // even an empty dense row cannot hold the append
  args.block_table.emplace(pages, Tensor::Shape{1, 2}, i, ctx.device);
  expect(0, true); // two pages instead of a single row
  expect(2, false);
  expect(3, true);
  expect(4, true);
  expect(5, false);

  // At length zero each appended key needs its own row. A global query
  // reuses one row, while causal queries advance through the table.
  args.rotary_cos.emplace(table, Tensor::Shape{2, 2}, f, ctx.device);
  args.rotary_sin.emplace(table, Tensor::Shape{2, 2}, f, ctx.device);
  expect(4, false);
  args.rotary_cos.emplace(table, Tensor::Shape{3, 2}, f, ctx.device);
  args.rotary_sin.emplace(table, Tensor::Shape{3, 2}, f, ctx.device);
  expect(4, true);
  expect(4, false, true);
  expect(4, false, false, true);
  args.rotary_cos.emplace(table, Tensor::Shape{4, 2}, f, ctx.device);
  args.rotary_sin.emplace(table, Tensor::Shape{4, 2}, f, ctx.device);
  expect(4, true, true);
  expect(4, true, false, true);
}
#endif
} // namespace

int main() {
  using Write = contracts::WritePagedKv;
  using Prefill = contracts::PagedCausalPrefill;
  using Decode = contracts::PagedCausalDecode;
  const Device device(Device::Type::kCpu, 0);
  const Context ctx(device);
#ifdef TEST_KV_CACHE
  check_kv_bounds(ctx);
#endif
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

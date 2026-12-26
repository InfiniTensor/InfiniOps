#include <infini/ops/contracts/paged_causal_decode.h>
#include "../ascend_common/device_fixture.h"

#include <chrono>
#include <algorithm>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using C = contracts::PagedCausalDecode;
const Policy variant{"ascend_vector.ascend.attention.paged_causal_decode.heads"};
constexpr auto bf = DataType::kBFloat16;
constexpr auto index_type = DataType::kInt32;

void exercise(Context ctx, int length, size_t page, size_t heads, size_t kv,
              bool special = false, bool shifted = false) {
  const auto stream = static_cast<rt::Stream>(ctx.stream);
  const size_t columns = 4, rows = heads * 128, cache = columns * page * kv * 128;
  const size_t offset = shifted;
  std::vector<uint16_t> q(rows + 128), k(cache + 1), v(cache + 1);
  uint32_t seed = 901;
  for (auto *data : {&q, &k, &v}) {
    for (auto &word : *data) {
      seed = seed * 1664525u + 1013904223u;
      float f = (int(seed >> 16) - 32768) / 32768.f;
      uint32_t bits;
      std::memcpy(&bits, &f, 4);
      word = bits >> 16;
    }
  }
  std::vector<int32_t> lengths{length}, ids{3, 0, 2, 1};
  require(length >= 0 && size_t(length) <= columns * page, "invalid test length");
  for (size_t i = (length + page - 1) / page; i < columns; ++i) ids[i] = -1;
  if (special) {
    const uint16_t values[] = {0, 0x8000, 0x7f80, 0xff80, 0x7fc1, 1, 0x7f7f};
    for (size_t i = 0; i < 7; ++i) {
      q[offset + i * 128] = values[i];
      v[offset + 3 * page * kv * 128 + i] = values[i];
    }
    k[offset + (3 * page * kv + kv - 1) * 128] = 0x7fc2;
  }
  Buffer<uint16_t> qb(stream, q), kb(stream, k), vb(stream, v);
  Buffer<int32_t> lb(stream, lengths), tb(stream, ids);
  std::vector<uint16_t> initial(rows + 128, 0x5a5a);
  Buffer<uint16_t> old(stream, initial), fresh(stream, initial);
  auto view = [&](auto &buf, Tensor::Shape shape, size_t skip) {
    auto *data = static_cast<uint16_t *>(buf.view(ctx.device, shape, bf).data());
    return Tensor(data + skip, shape, bf, ctx.device);
  };
  Tensor::Shape shape{1, 1, heads, 128}, layout{columns, page, kv, 128};
  auto x = view(qb, shape, offset), keys = view(kb, layout, offset);
  auto values = view(vb, layout, offset), y = view(old, shape, 0), z = view(fresh, shape, 0);
  auto l = lb.view(ctx.device, {1}, index_type), table = tb.view(ctx.device, {1, columns}, index_type);
  C::Args a{x, keys, values, l, table, y}, b{x, keys, values, l, table, z};
  C::Attrs attrs{};
  attrs.logical_kv_upper_bound = columns * page;
  if (shifted) attrs.softmax_scale = -0.125;
  auto base = functional::prepare_paged_causal_decode_args(ctx, a, attrs, {});
  auto test = functional::prepare_paged_causal_decode_args(ctx, b, attrs, variant);
  require(base.provider_id() == "ascend_vector.ascend.attention.paged_causal_decode.native" &&
          test.provider_id() == variant.provider_id, "wrong provider");
  std::cout << "CASE " << length << ' ' << page << ' ' << heads << ' ' << kv << ' '
            << special << ' ' << shifted << ' ' << base.provider_id() << ' ' << test.provider_id() << std::endl;
  auto measure = [&](auto &plan, const C::Args &args) {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    plan.run(ctx, args);
    check(rt::StreamSynchronize(stream), "wait for decode");
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
  };
  measure(base, a);
  measure(test, b);
  const auto ref = old.read();
  fresh.compare(ref);
  for (size_t i = 0; i < ref.size(); ++i) {
    if (i >= rows) require(ref[i] == 0x5a5a, "guard overwritten");
    else if (!length) require(!ref[i], "empty row");
    else if (length == 1)
      require(ref[i] == v[offset + 3 * page * kv * 128 + (i / 128 / (heads / kv)) * 128 + i % 128],
              "single token GQA mismatch");
  }
  if (!special && !shifted) {
    for (int i = 0; i < 5; ++i) {
      measure(base, a);
      measure(test, b);
    }
    for (int i = 0; i < 24; ++i) {
      double before, after;
      if (i % 2) {
        after = measure(test, b);
        before = measure(base, a);
      } else {
        before = measure(base, a);
        after = measure(test, b);
      }
      std::cout << "PAIR_US " << i << ' ' << before << ' ' << after << '\n';
    }
    old.compare(ref);
    fresh.compare(ref);
  }
  auto reject = [&](const Tensor &out) {
    C::Args bad{x, keys, values, l, table, out};
    require(!functional::can_prepare_paged_causal_decode(ctx, bad, attrs, variant), "bad prepare");
    try { test.run(ctx, bad); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("bad rebind accepted");
  };
  require(!functional::can_prepare_paged_causal_decode(Context(ctx.device), b, attrs, variant),
          "missing stream accepted");
  reject(x);
  reject(view(qb, shape, 64));
  if (heads > 1) reject(view(qb, shape, 128));
  reject(view(kb, shape, 0));
  reject(view(vb, shape, 0));
  reject(view(fresh, shape, 1));
  reject(Tensor(z.data(), shape, bf, ctx.device, {1, 1, 128, 0}));
  Stream second;
  Context other(ctx.device);
  other.stream = second.value;
  Buffer<int32_t> empty(stream, {0});
  auto zero = empty.view(ctx.device, {1}, index_type);
  test.run(other, {x, keys, values, zero, table, y});
  check(rt::StreamSynchronize(second.value), "wait for rebound stream");
  std::fill_n(initial.begin(), rows, 0);
  old.compare(initial);
  // Rebind every input. A zero query gives uniform weights over two
  // identical rows, so each result is exactly its group's BF16 value.
  std::vector<uint16_t> zeros(rows, 0), shared(cache, 0x7fc1);
  for (size_t i = 0; i < kv * 128; ++i)
    shared[i] = shared[i + kv * 128] = uint16_t(0x3c00 + i % 1024);
  Buffer<uint16_t> blank(stream, zeros), both(stream, shared);
  Buffer<int32_t> two(stream, {2}), first(stream, {0, -1, -1, -1});
  auto same = view(both, layout, 0);
  test.run(other, {view(blank, shape, 0), same, same, two.view(ctx.device, {1}, index_type),
                   first.view(ctx.device, {1, columns}, index_type), y});
  check(rt::StreamSynchronize(second.value), "wait for shared KV");
  for (size_t i = 0; i < rows; ++i)
    initial[i] = shared[i / 128 / (heads / kv) * 128 + i % 128];
  old.compare(initial);
  blank.compare(zeros);
  both.compare(shared);
  two.compare({2});
  first.compare({0, -1, -1, -1});
  fresh.compare(ref);
  qb.compare(q);
  kb.compare(k);
  vb.compare(v);
  lb.compare(lengths);
  tb.compare(ids);
  empty.compare({0});
  std::cout << "PASS full buffers, guards, alias, stream, rebind" << std::endl;
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "expected isolated device index");
    Context ctx(select_device(std::stoi(argv[1])));
    Stream stream;
    ctx.stream = stream.value;
    for (int length : {23, 55, 87, 0, 1, 257}) exercise(ctx, length, 256, 40, 8);
    exercise(ctx, 87, 32, 40, 8);
    exercise(ctx, 16, 16, 8, 8);
    exercise(ctx, 23, 256, 1, 1);
    exercise(ctx, 256, 256, 40, 8);
    exercise(ctx, 33, 16, 40, 8, true);
    exercise(ctx, 65, 32, 40, 8, false, true);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

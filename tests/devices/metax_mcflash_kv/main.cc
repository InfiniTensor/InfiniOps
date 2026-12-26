#include <infini/ops/build_config.h>
#include <infini/ops/contracts/attention_with_kv_cache.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>

#if INFINIOPS_ENABLE_LEGACY
#error "Use a typed-only MACA SDK"
#endif

namespace {
using namespace infini::ops;
using namespace verification::metax_fixture;
using KV = contracts::FlashAttnWithKvcache;
using Word = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
constexpr std::size_t width = 128, page = 16, groups = 8;
constexpr Word sentinel = 0x55aa;

template<class T> struct BufferView {
  static constexpr std::size_t pad = 128;
  std::vector<T> host;
  std::unique_ptr<void, decltype(&mcFree)> ptr{nullptr, mcFree};
  explicit BufferView(std::size_t size, T fill = 0) : host(size + 2 * pad, fill) {
    void *p = nullptr;
    check(mcMalloc(&p, bytes()));
    ptr.reset(p);
  }
  std::size_t bytes() const { return host.size() * sizeof(T); }
  T *data() const { return static_cast<T *>(ptr.get()) + pad; }
  T &operator[](std::size_t i) { return host[i + pad]; }
  void upload() { check(mcMemcpy(ptr.get(), host.data(), bytes(), mcMemcpyHostToDevice)); }
  void verify() const {
    std::vector<T> actual(host.size());
    check(mcMemcpy(actual.data(), ptr.get(), bytes(), mcMemcpyDeviceToHost));
    require(actual == host, "mcFlash KV input, output or red zone mismatch");
  }
};

struct Sample {
  const std::size_t heads;
  BufferView<Word> q, k, v, out;
  BufferView<int> lengths{1}, table{5};
  explicit Sample(std::size_t h) : heads(h), q(h * width), k(6 * page * groups * width),
                                   v(6 * page * groups * width, 0x7fc1), out(h * width, sentinel) {}

  void load(int n, bool reversed) {
    lengths[0] = n;
    for (int j = 0; j < 5; ++j) table[j] = reversed ? 5 - j : j;
    const auto row = [&](int t) { return page * table[t / page] + t % page; };
    for (int t = 0; t < n; ++t) {
      for (std::size_t g = 0; g < groups; ++g) {
        auto start = (row(t) * groups + g) * width;
        k[start + row(t)] = 0x3f80;
        for (std::size_t d = 0; d < width; ++d)
          v[start + d] = Word(0x3800 + (t * 67 + g * 13 + d) % 2048);
      }
    }
    out.upload();
    // A 64-point logit gap leaves exactly the selected BF16 row after rounding.
    // Each query head independently selects a token in its KV group.
    for (std::size_t h = 0; h < heads; ++h) {
      auto selected = row(n - 1 - int((7 * h) % n));
      q[h * width + selected] = 0x4280;
      auto g = h / (heads / groups);
      for (std::size_t d = 0; d < width; ++d)
        out[h * width + d] = v[(selected * groups + g) * width + d];
    }
    q.upload();
    k.upload();
    v.upload();
    lengths.upload();
    table.upload();
  }

  KV::Args args(Device dev) const {
    const Tensor::Shape cache{6, page, groups, width}, query{1, 1, heads, width};
    return {Tensor(q.data(), query, bf, dev), Tensor(k.data(), cache, bf, dev),
            Tensor(v.data(), cache, bf, dev), Tensor(out.data(), query, bf, dev),
            Tensor(lengths.data(), {1}, DataType::kInt32, dev),
            Tensor(table.data(), {1, 5}, DataType::kInt32, dev)};
  }

  void verify() const {
    q.verify();
    k.verify();
    v.verify();
    lengths.verify();
    table.verify();
    out.verify();
  }
};

void run(std::size_t heads) {
  Device dev(Device::Type::kMetax, 0);
  Stream first, second;
  Context ctx(dev);
  ctx.stream = first.value;
  Sample a(heads), b(heads);
  a.load(12, false);
  b.load(74, true);
  const auto &registry = sdk::global_registry();
  const Policy native{std::string("metax.mcflash.kv:") + KV::hash};
  KV::Attrs attrs;
  attrs.logical_kv_upper_bound = 80;
  attrs.softmax_scale = 1.0;
  const auto x = a.args(dev), y = b.args(dev);
  auto plan = registry.prepare<KV>(ctx, x, attrs, native);
  require(plan.provider_id() == native.provider_id && !plan.capture_safe(), "unexpected KV provider");
  BufferView<unsigned char> scratch(plan.workspace_size_in_bytes());
  ctx.workspace = scratch.data();
  ctx.workspace_size_in_bytes = plan.workspace_size_in_bytes();
  auto invalid = attrs;
  invalid.logical_kv_upper_bound = 81;
  require(!registry.can_prepare<KV>(ctx, x, invalid, native), "page capacity exceeded");
  require(!registry.can_prepare<KV>(Context(dev), x, attrs, native), "missing stream accepted");
  const KV::Args alias{x.q, x.k_cache, x.v_cache, x.q, x.cache_seqlens, x.block_table};
  require(!plan.run_if_supported(ctx, alias, attrs), "output overlaps query");
  const KV::Args strided{x.q, x.k_cache, x.v_cache, x.out, x.cache_seqlens,
                         Tensor(b.table.data(), {1, 5}, DataType::kInt32, dev, {10, 2})};
  require(!registry.can_prepare<KV>(ctx, strided, attrs, native), "strided page table accepted");
  plan.run(ctx, x);
  check(mcStreamSynchronize(first.value));
  a.verify();
  ctx.stream = second.value;
  plan.run(ctx, y);
  check(mcStreamSynchronize(second.value));
  a.verify();
  b.verify();
  std::cout << "PASS " << plan.provider_id() << " BF16 D128 Hq=" << heads << " Hkv=8\n";
}
} // namespace

int main() try {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "expose exactly one MACA device");
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  for (int h : {16, 24, 32, 40}) run(h);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}

#include <infini/ops/contracts/paged_causal_decode.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Decode = contracts::PagedCausalDecode;
using Word = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
constexpr std::size_t width = 128, kv_heads = 8, page = 16, pages = 6;
constexpr Word guard = 0x51a5;

template<class T>
struct Storage {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&mcFree)> device{nullptr, mcFree};

  Storage(std::size_t n, T initial) : host(n + 2, initial) {
    void *ptr = nullptr;
    check(mcMalloc(&ptr, bytes()));
    device.reset(ptr);
  }
  T *at(std::size_t offset) { return static_cast<T *>(device.get()) + offset; }
  std::size_t bytes() const { return host.size() * sizeof(T); }
  void upload() { check(mcMemcpy(at(0), host.data(), bytes(), mcMemcpyHostToDevice)); }
  void verify() {
    std::vector<T> actual(host.size());
    check(mcMemcpy(actual.data(), at(0), bytes(), mcMemcpyDeviceToHost));
    require(actual == host, "paged decode content or guard changed");
  }
};

void exercise(const Context &prepare, const Context &other, std::size_t heads) {
  const Tensor::Shape query{1, 1, heads, width}, cache{pages, page, kv_heads, width};
  const auto device = prepare.device;
  Storage<Word> q(heads * width, 0), k(pages * page * kv_heads * width, 0);
  Storage<Word> v(k.host.size() - 2, 0), out(heads * width, guard);
  Storage<int> lengths(1, 0), table(5, 0);
  auto args = [&](std::size_t offset) {
    return Decode::Args{Tensor(q.at(offset), query, bf, device), Tensor(k.at(offset), cache, bf, device),
                        Tensor(v.at(offset), cache, bf, device),
                        Tensor(lengths.at(offset), {1}, DataType::kInt32, device),
                        Tensor(table.at(offset), {1, 5}, DataType::kInt32, device),
                        Tensor(out.at(offset), query, bf, device)};
  };
  const Decode::Attrs attrs{80, 1.0};
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Decode>(prepare, args(0), attrs);
  require(plan.provider_id() == "metax.maca.paged_decode", "unexpected decode provider");
  for (int n : {0, 1, 12, 15, 16, 17, 31, 32, 43, 74}) {
    const std::size_t offset = n % 2;
    const auto &ctx = offset ? other : prepare;
    auto a = args(offset);
    lengths.host[offset] = n;
    // Reverse the page order on rebind and leave one page unreferenced.
    for (int j = 0; j < 5; ++j)
      table.host[offset + j] = offset ? 5 - j : j;
    std::fill(q.host.begin(), q.host.end(), 0);
    std::fill(k.host.begin(), k.host.end(), 0);
    std::fill(v.host.begin(), v.host.end(), 0x7fc1); // Poison invisible positions.
    std::fill(out.host.begin(), out.host.end(), guard);
    auto physical = [&](int j) { return table.host[offset + j / page] * page + j % page; };
    for (int j = 0; j < n; ++j) {
      for (std::size_t group = 0; group < kv_heads; ++group) {
        const auto base = offset + (physical(j) * kv_heads + group) * width;
        k.host[base + physical(j)] = 0x3f80; // 1
        for (std::size_t d = 0; d < width; ++d)
          v.host[base + d] = Word(0x3800 + (j * 127 + group * 31 + d) % 2048);
      }
    }
    // Distinct one-hot queries select different tokens within the same KV
    // group. A gap of 64 makes the BF16 result exactly the selected row.
    auto selected = [&](std::size_t h) { return physical(n - 1 - int((h * 7) % n)); };
    for (std::size_t h = 0; n && h < heads; ++h)
      q.host[offset + h * width + selected(h)] = 0x4280;
    q.upload();
    k.upload();
    v.upload();
    lengths.upload();
    table.upload();
    out.upload();
    const Decode::Args alias{a.q, a.k_cache, a.v_cache, a.cache_seqlens, a.block_table, a.q};
    require(!plan.run_if_supported(ctx, alias, attrs), "decode accepted Q/output alias");
    plan.run(ctx, a);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    for (std::size_t h = 0; h < heads; ++h) {
      const auto group = h / (heads / kv_heads);
      for (std::size_t d = 0; d < width; ++d) {
        const auto dst = offset + h * width + d;
        out.host[dst] = n ? v.host[offset + (selected(h) * kv_heads + group) * width + d] : 0;
      }
    }
    q.verify();
    k.verify();
    v.verify();
    lengths.verify();
    table.verify();
    out.verify();
  }
  std::cout << "PASS " << plan.provider_id() << " BF16 D128 " << heads << "/8\n";
}
} // namespace

int main() try {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "expose exactly one MACA device");
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Stream first, second;
  Context a(Device(Device::Type::kMetax, 0)), b(a.device);
  a.stream = first.value;
  b.stream = second.value;
  for (auto heads : {16, 40}) exercise(a, b, heads);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}

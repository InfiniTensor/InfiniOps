#include <infini/ops/contracts/write_paged_kv.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Write = contracts::WritePagedKv;

// Keep the oracle in integer storage. In particular never round-trip a NaN
// through a floating-point conversion or compare signed zero numerically.
template<class T> struct Image {
  std::vector<T> expected;
  std::unique_ptr<void, decltype(&mcFree)> memory{nullptr, mcFree};

  explicit Image(size_t count) : expected(count) {
    void *p = nullptr;
    check(mcMalloc(&p, count * sizeof(T)));
    memory.reset(p);
  }
  T *data() const { return static_cast<T *>(memory.get()); }
  void upload() const {
    check(mcMemcpy(data(), expected.data(), expected.size() * sizeof(T), mcMemcpyHostToDevice));
  }
  void verify(const char *name) const {
    std::vector<T> actual(expected.size());
    check(mcMemcpy(actual.data(), data(), actual.size() * sizeof(T), mcMemcpyDeviceToHost));
    const auto it = std::mismatch(actual.begin(), actual.end(), expected.begin()).first;
    if (it != actual.end())
      throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(it - actual.begin()));
  }
};

struct Layout {
  size_t n, dk, dv;
  bool interleaved;
  static constexpr size_t heads = 8, pages = 7, block = 16;
  size_t src_row(size_t width) const { return heads * width + (interleaved ? 9 : 0); }
  size_t head(size_t width) const { return interleaved ? dk + dv + 3 : width; }
  size_t row(size_t width) const { return heads * head(width) + (interleaved ? 7 : 0); }
  size_t page(size_t width) const { return block * row(width) + (interleaved ? 11 : 0); }
};

template<class T> struct Sample {
  Layout g;
  size_t offset;
  Image<T> k, v, cache;
  Image<int64_t> slots;
  size_t vbase;

  Sample(Layout layout, size_t shift, unsigned seed)
      : g(layout), offset(16 + shift), k((g.n + 1) * g.src_row(g.dk) + 32),
        v((g.n + 2) * g.src_row(g.dv) + 32),
        cache(g.pages * (g.page(g.dk) + (g.interleaved ? 0 : g.page(g.dv))) + 64),
        slots(g.n + 2), vbase(offset + (g.interleaved ? g.dk + 1 : g.pages * g.page(g.dk) + 16)) {
    for (auto *buf : {&k, &v, &cache}) {
      for (auto &word : buf->expected) {
        seed = seed * 1664525u + 1013904223u;
        word = static_cast<T>(seed >> (32 - 8 * sizeof(T)));
      }
      if constexpr (sizeof(T) == 2) {
        const uint16_t special[]{0, 0x8000, 1, 0x7c00, 0xfc00, 0x7e15, 0x7f80, 0xff80, 0x7fc1};
        std::copy_n(special, 9, buf->expected.begin() + offset);
      } else {
        const uint32_t special[]{0, 0x80000000, 1, 0x7f800000, 0xff800000, 0x7fc01234};
        std::copy_n(special, 6, buf->expected.begin() + offset);
      }
      buf->upload();
    }
    // Begin at the very last slot. Do not touch reserved page zero.
    const int order[]{6, 2, 5, 1, 4, 3};
    for (size_t i = 0; i < g.n; ++i) {
      const size_t j = i + 15;
      slots.expected[i + 1] = order[j / g.block] * g.block + j % g.block;
      if (i == 2) slots.expected[i + 1] = -1;
      if (i == 7) slots.expected[i + 1] = std::numeric_limits<int64_t>::min();
    }
    if (shift && g.n > 1) std::swap(slots.expected[1], slots.expected[2]);
    slots.upload();
  }

  Write::Args args(const Device &device, DataType dtype) const {
    const auto input = [&](const Image<T> &buf, size_t rows, size_t width) {
      return Tensor(buf.data() + offset, {rows, g.heads, width}, dtype, device,
                    {ptrdiff_t(g.src_row(width)), ptrdiff_t(width), 1});
    };
    const auto output = [&](size_t base, size_t width) {
      return Tensor(cache.data() + base, {g.pages, g.block, g.heads, width}, dtype, device,
                    {ptrdiff_t(g.page(width)), ptrdiff_t(g.row(width)), ptrdiff_t(g.head(width)), 1});
    };
    return {input(k, g.n + 1, g.dk), input(v, g.n + 2, g.dv),
            Tensor(slots.data() + 1, {g.n}, DataType::kInt64, device),
            output(offset, g.dk), output(vbase, g.dv)};
  }

  void apply() {
    for (size_t t = 0; t < g.n; ++t) {
      const int64_t slot = slots.expected[t + 1];
      if (slot < 0) continue;
      for (size_t h = 0; h < g.heads; ++h) {
        const auto put = [&](const Image<T> &src, size_t width, size_t base) {
          const size_t in = offset + t * g.src_row(width) + h * width;
          const size_t out = base + slot / g.block * g.page(width) +
                             slot % g.block * g.row(width) + h * g.head(width);
          std::copy_n(src.expected.data() + in, width, cache.expected.data() + out);
        };
        put(k, g.dk, offset);
        put(v, g.dv, vbase);
      }
    }
  }

  void verify() const {
    k.verify("key");
    v.verify("value");
    slots.verify("slots");
    cache.verify("entire cache including padding");
  }
};

template<class T>
void exercise(Context ctx, mcStream_t other, Layout g, DataType dtype) {
  Sample<T> original(g, 0, 101), rebound(g, 1, 303);
  auto a = original.args(ctx.device, dtype), b = rebound.args(ctx.device, dtype);
  auto plan = sdk::global_registry().prepare<Write>(ctx, a, {});
  require(plan.provider_id() == "metax.maca.paged_write", "unexpected provider");
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");
  const auto reject = [&](const Write::Args &bad) {
    require(!plan.run_if_supported(ctx, bad, {}), "invalid binding accepted");
  };
  const auto &kc = a.key_cache, &vc = a.value_cache;
  reject({a.key, a.value, a.slot_mapping, kc,
          Tensor(original.cache.data() + original.offset + g.dk - 1, vc.shape(), dtype,
                 ctx.device, vc.strides())});
  reject({Tensor(original.cache.data() + original.offset, a.key.shape(), dtype, ctx.device, a.key.strides()),
          a.value, a.slot_mapping, kc, vc});
  reject({a.key, a.value, a.slot_mapping,
          Tensor(reinterpret_cast<char *>(original.cache.data()) + 1, kc.shape(), dtype,
                 ctx.device, kc.strides()), vc});

  const auto first = static_cast<mcStream_t>(ctx.stream);
  ctx.stream = other;
  plan.run(ctx, b);
  check(mcStreamSynchronize(other));
  rebound.apply();
  rebound.verify();
  original.verify();

  ctx.stream = first;
  plan.run(ctx, a);
  check(mcStreamSynchronize(first));
  original.apply();
  original.verify();
  rebound.verify();
  std::cout << "PASS " << plan.provider_id() << " dtype=" << int(dtype) << " n=" << g.n
            << " dk=" << g.dk << " dv=" << g.dv << " interleaved=" << g.interleaved << '\n';
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "pass the MACA device index");
  const int index = std::stoi(argv[1]);
  const Device device(Device::Type::kMetax, index);
  infini::rt::set_runtime_device_type(device.type());
  check(mcSetDevice(index));
  Stream first, other;
  Context ctx(device);
  ctx.stream = first.value;
  for (size_t n : {0, 1, 15, 16, 17, 31, 32, 33, 64})
    exercise<uint16_t>(ctx, other.value, {n, 128, 128, false}, DataType::kBFloat16);
  for (Layout g : {Layout{19, 127, 65, true}, Layout{5, 64, 32, false}, Layout{17, 257, 129, true}}) {
    exercise<uint16_t>(ctx, other.value, g, DataType::kFloat16);
    exercise<uint16_t>(ctx, other.value, g, DataType::kBFloat16);
    exercise<uint32_t>(ctx, other.value, g, DataType::kFloat32);
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}

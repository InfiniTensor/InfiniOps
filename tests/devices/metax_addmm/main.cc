#include <infini/ops/contracts/addmm.h>
#include <infini/ops/local_providers.h>

#include "../metax_device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Addmm = contracts::Addmm;
using Bits = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr std::size_t k = 17408, n = 8;
constexpr Bits one = 0x3f80, minus_one = 0xbf80, tiny = 0x3b80, nan_bits = 0x7fc1;

struct Storage {
  std::vector<Bits> host;
  std::unique_ptr<void, decltype(&mcFree)> device{nullptr, mcFree};
  explicit Storage(std::size_t count) : host(count + 16, 0x55aa) {
    void *ptr = nullptr;
    check(mcMalloc(&ptr, host.size() * sizeof(Bits)));
    device.reset(ptr);
  }
  Bits *data(std::size_t offset) const { return static_cast<Bits *>(device.get()) + offset; }
  void upload() const {
    check(mcMemcpy(device.get(), host.data(), host.size() * sizeof(Bits), mcMemcpyHostToDevice));
  }
  void verify() const {
    std::vector<Bits> actual(host.size());
    check(mcMemcpy(actual.data(), device.get(), host.size() * sizeof(Bits), mcMemcpyDeviceToHost));
    require(actual == host, "storage mismatch (including guards)");
  }
};

struct Projection {
  std::size_t m, offset;
  bool column;
  Storage x, w, bias, y;
  Projection(std::size_t rows, std::size_t start, bool transposed)
      : m(rows), offset(start), column(transposed), x(m * k), w(k * n), bias(m * n), y(m * n) {}

  Addmm::Args args(Device d) const {
    const Tensor::Stride rs = column ? 1 : n, cs = column ? k : 1;
    return {Tensor(bias.data(offset), {n}, bf16, d),
            Tensor(x.data(offset), {m, k}, bf16, d),
            Tensor(w.data(offset), {k, n}, bf16, d, {rs, cs}),
            Tensor(y.data(offset), {m, n}, bf16, d)};
  }

  // Change both the residual rows and signs on rebind so stale input
  // addresses cannot pass by reproducing the previous result.
  bool negative(std::size_t c) const { return (c % 2 != 0) != (offset == 1); }
  bool residual(std::size_t r) const { return r % 2 == offset % 2; }

  void initialize(Addmm::Attrs attr) {
    // 2^25 - 2^25 + 1 + 2^-8. Rounding the dot to BF16 before
    // subtracting one would give zero instead of the exact residual.
    for (std::size_t r = 0; r < m; ++r) {
      Bits *row = x.host.data() + offset + r * k;
      std::fill_n(row, k, 0);
      row[0] = 0x4c00;
      row[1] = 0xcc00;
      row[2] = one;
      row[k - 1] = residual(r) ? tiny : 0;
    }
    if (!attr.alpha) std::fill_n(x.host.data() + offset, m * k, nan_bits);
    for (std::size_t j = 0; j < k; ++j)
      for (std::size_t c = 0; c < n; ++c)
        w.host[offset + (column ? c * k + j : j * n + c)] =
            !attr.alpha ? nan_bits : negative(c) ? minus_one : one;
    for (std::size_t c = 0; c < n; ++c)
      bias.host[offset + c] = !attr.beta ? nan_bits : negative(c) ? one : minus_one;
    for (auto *s : {&x, &w, &bias, &y}) s->upload();
    for (std::size_t i = 0; i < m * n; ++i) {
      const Bits sign = negative(i % n) ? 0x8000 : 0;
      if (!attr.alpha)
        y.host[offset + i] = attr.beta ? (sign ^ minus_one) : 0;
      else if (!attr.beta)
        y.host[offset + i] = sign | one;
      else
        y.host[offset + i] = residual(i / n) ? sign | tiny : 0;
    }
  }

  void verify() const {
    for (const auto *s : {&x, &w, &bias, &y}) s->verify();
  }
};

void exercise(const sdk::Registry &registry, Context ctx, std::size_t m, bool column,
              Addmm::Attrs attrs) {
  Projection a(m, 8, column), b(m, 1, column);
  a.initialize(attrs);
  b.initialize(attrs);
  const auto first = a.args(ctx.device), second = b.args(ctx.device);
  auto plan = registry.prepare<Addmm>(ctx, first, attrs);
  require(plan.provider_id() == "metax_maca.metax.linear_algebra.addmm.strided" &&
              !plan.workspace_size_in_bytes(), "unexpected Addmm provider or workspace");
  for (auto *ptr : {b.x.data(b.offset), b.w.data(b.offset), b.bias.data(b.offset),
                    b.x.data(b.offset + 1)}) {
    const Addmm::Args alias{second.bias, second.input, second.other,
                            Tensor(ptr, {m, n}, bf16, ctx.device)};
    require(!registry.can_prepare<Addmm>(ctx, alias, attrs), "accepted aliased output");
    require(!plan.run_if_supported(ctx, alias, attrs), "accepted aliased rebind");
  }
  auto changed = attrs;
  changed.beta += 1;
  require(!plan.run_if_supported(ctx, second, changed), "accepted changed beta");
  changed = attrs;
  changed.full_fp32 = true;
  require(!registry.can_prepare<Addmm>(ctx, first, changed), "accepted BF16 full_fp32");

  Stream other;
  plan.call(ctx, first);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  ctx.stream = other.value;
  plan.call(ctx, second);
  check(mcStreamSynchronize(other.value));
  a.verify();
  b.verify();
  a.initialize(attrs);
  ctx.stream = nullptr;
  plan.call(ctx, first);
  check(mcStreamSynchronize(nullptr));
  a.verify();
  std::cout << "PASS rows=" << m << " column=" << column << " alpha=" << attrs.alpha
            << " beta=" << attrs.beta << '\n';
}
} // namespace

int main() try {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "isolate one MetaX device before testing");
  check(mcSetDevice(0));
  Device d(Device::Type::kMetax, 0);
  infini::rt::set_runtime_device_type(d.type());
  Stream stream;
  Context ctx(d);
  ctx.stream = stream.value;
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
  for (bool column : {true, false}) {
    exercise(registry, ctx, 119, column, {});
    exercise(registry, ctx, 120, column, {});
    exercise(registry, ctx, 3, column, {1, 0});
    exercise(registry, ctx, 121, column, {0, 1});
    exercise(registry, ctx, 3, column, {0, 0});
  }
  Projection beyond(121, 8, true);
  require(!registry.can_prepare<Addmm>(ctx, beyond.args(d), {}),
          "strided Addmm exceeded its small-product bound");
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}

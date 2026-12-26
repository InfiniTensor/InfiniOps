// Standalone next regression for the two-plan BF16 Addmm decomposition.
// The product is rounded to BF16 before column bias is applied. This tests
// that specific path, without imposing two roundings on other Addmm kernels.
#include "device.h"
#include <infini/ops/contracts/add.h>
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Gemm = contracts::Gemm;
using Add = contracts::Add;
using Word = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
constexpr Word guard = 0xdead, one = 0x3f80, two = 0x4000, half_ulp = 0x3b80, sign = 0x8000;

void projection(Device device, std::size_t m, std::size_t k, std::size_t n) {
  Buffer x((m * k + 2) * sizeof(Word)), weight((k * n + 2) * sizeof(Word)),
      bias((n + 2) * sizeof(Word)), product((m * n + 2) * sizeof(Word)), out(product.bytes);
  auto matrix = [&](Buffer &buffer, std::size_t offset) {
    return Tensor(static_cast<Word *>(buffer.data) + offset, {m, n}, bf16, device);
  };
  auto gemm_args = [&](std::size_t offset) -> Gemm::Args {
    return {Tensor(static_cast<Word *>(x.data) + offset, {m, k}, bf16, device),
            Tensor(static_cast<Word *>(weight.data) + offset, {k, n}, bf16, device,
                   {1, static_cast<long>(k)}),
            matrix(product, offset)};
  };
  auto add_args = [&](std::size_t offset) -> Add::Args {
    return {matrix(product, offset),
            Tensor(static_cast<Word *>(bias.data) + offset, {n}, bf16, device),
            matrix(out, offset)};
  };
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  const auto &registry = sdk::global_registry();
  auto gemm = registry.prepare<Gemm>(ctx, gemm_args(0), {});
  auto add = registry.prepare<Add>(ctx, add_args(0), {});
  Buffer workspace(std::max(gemm.workspace_size_in_bytes(), add.workspace_size_in_bytes()));
  ctx.workspace = workspace.data;
  ctx.workspace_size_in_bytes = workspace.bytes;

  for (std::size_t offset : {0, 1}) {
    auto queue = offset ? second.value : first.value;
    ctx.stream = queue;
    std::vector<Word> a(m * k + 2, guard), b(n * k + 2, guard), c(n + 2, guard);
    std::vector<Word> p(m * n + 2, guard), y(p);
    product.put(p);
    out.put(y);
    std::fill_n(a.data() + offset, m * k, Word{0});
    std::fill_n(b.data() + offset, n * k, Word{0});
    for (std::size_t i = 0; i < m; ++i) {
      const Word s = (i + offset) % 2 ? sign : 0;
      a[offset + i * k] = a[offset + (i + 1) * k - 1] = one | s;
    }
    for (std::size_t j = 0; j < n; ++j) {
      const Word s = (7 * j + offset) % 17 < 8 ? sign : 0;
      const Word t = (3 * j + offset) % 13 < 7 ? sign : 0;
      b[offset + j * k] = one | s;
      b[offset + (j + 1) * k - 1] = half_ulp | s;
      c[offset + j] = one | t;
      for (std::size_t i = 0; i < m; ++i) {
        const Word u = s ^ (a[offset + i * k] & sign);
        // ±(1 + 2^-8) ties to ±1. Opposite bias must cancel exactly.
        p[offset + i * n + j] = one | u;
        y[offset + i * n + j] = u == t ? (two | u) : 0;
      }
    }
    x.put(a);
    weight.put(b);
    bias.put(c);
    gemm.run(ctx, gemm_args(offset));
    add.run(ctx, add_args(offset));
    check(cnrtQueueSync(queue));
    require(product.get<Word>() == p, "projection product or guard changed");
    require(out.get<Word>() == y, "bias column, intermediate rounding or guard changed");
    require(x.get<Word>() == a && weight.get<Word>() == b && bias.get<Word>() == c,
            "projection modified an input");
  }
  std::cout << m << " " << k << " " << n << " " << gemm.provider_id() << " "
            << add.provider_id() << " passed\n";
}
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  const Device device(Device::Type::kCambricon, 0);
  for (auto m : {252, 256, 1008, 1024}) {
    projection(device, m, 1152, 1152);
    projection(device, m, 1152, 4304);
    projection(device, m, 4304, 1152);
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}

// Standalone next SDK test. The contraction is serial in K for each output.
#include "device.h"
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Gemm = contracts::Gemm;
using Word = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
constexpr Word poison = 0xdead;

float unpack(Word w) {
  std::uint32_t v = std::uint32_t(w) << 16;
  float f;
  std::memcpy(&f, &v, sizeof(f));
  return f;
}

Word pack(float f) {
  std::uint32_t v;
  std::memcpy(&v, &f, sizeof(v));
  if ((v & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  return static_cast<Word>((v + 0x7fffU + ((v >> 16) & 1U)) >> 16);
}

void check_product(Device dev, std::size_t m, std::size_t n, std::size_t k, bool flag) {
  Buffer a((m*k+2)*2), b((k*n+2)*2), out((m*n+2)*2);
  auto binding = [&](int offset) -> Gemm::Args {
    Word *p = static_cast<Word *>(a.data) + offset;
    return {flag ? Tensor(p, {k, m}, bf, dev)
                 : Tensor(p, {m, k}, bf, dev, {1, static_cast<long>(m)}),
            Tensor(static_cast<Word *>(b.data)+offset, {k, n}, bf, dev),
            Tensor(static_cast<Word *>(out.data)+offset, {m, n}, bf, dev)};
  };
  Queue first, second;
  Context ctx(dev);
  ctx.stream = first.value;
  Gemm::Attrs attrs{};
  if (flag) attrs.trans_a = 1;
  attrs.allow_split_k = false;
  auto plan = sdk::global_registry().prepare<Gemm>(ctx, binding(0), attrs);
  require(plan.provider_id() == "cambricon_bang.cambricon.linear_algebra.gemm.reduced" &&
          plan.workspace_size_in_bytes() == 0, "unexpected GEMM provider");
  for (int off : {0, 1}) {
    std::vector<Word> x(m*k+2, poison), w(k*n+2, poison);
    std::vector<Word> ref(m*n+2, poison), fill(ref);
    std::mt19937 rng(1289 + off);
    auto next = [&] { return Word((rng() & 0x8000) | (0x3800 + rng()%4096)); };
    std::generate_n(x.begin()+off, m*k, next);
    std::generate_n(w.begin()+off, k*n, next);
    // Rounding must discard the middle 1. A changed reduction tree can retain it.
    for (std::size_t d = 0; d < k; ++d) {
      x[off+d*m] = d == 0 ? 0x4c00 : d == 1 ? 0x3f80 : d == 2 ? 0xcc00 : 0;
      w[off+d*n] = 0x3f80;
    }
    w[off+1] = 0x7fc3;
    w[off+2] = 0x7f80;
    w[off+3] = 0xff80;
    w[off+4] = 0x8000;
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        float sum = 0.f;
        for (std::size_t d = 0; d < k; ++d)
          sum += unpack(x[off + d*m + i]) * unpack(w[off + d*n + j]);
        ref[off+i*n+j] = pack(sum);
      }
    }
    a.put(x);
    b.put(w);
    out.put(fill);
    auto stream = off ? second.value : first.value;
    ctx.stream = stream;
    plan.run(ctx, binding(off));
    check(cnrtQueueSync(stream));
    require(out.get<Word>() == ref, "wrong GEMM element or sentinel");
    require(a.get<Word>() == x && b.get<Word>() == w, "input modified");
  }
}
} // namespace

int main() try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Device dev(Device::Type::kCambricon, 0);
  for (bool flag : {false, true}) {
    for (auto k : {8, 99, 129, 201, 214, 256})
      check_product(dev, 16, 1024, k, flag);
    check_product(dev, 8, 512, 97, flag);
    check_product(dev, 32, 256, 135, flag);
    check_product(dev, 24, 2048, 73, flag);
    check_product(dev, 8, 4096, 64, flag);
    check_product(dev, 8, 384, 121, flag);  // non-dividing column tiles
    for (auto k : {115, 131, 143, 146})
      check_product(dev, 8, 3584, k, flag); // 28 strips, one complete team
    check_product(dev, 8, 3968, 99, flag);  // 31 strips, one spare task
    check_product(dev, 16, 512, 257, flag); // depth exceeds staged storage
    check_product(dev, 40, 512, 123, flag); // row panel too large
  }
  std::cout << "ordered BF16 GEMM: 72 bindings passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}

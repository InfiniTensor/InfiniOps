#include "device.h"
#include <infini/ops/contracts/frozen_rms_norm.h>
#include <infini/ops/contracts/frozen_rms_norm_backward.h>
#include <algorithm>
#include <cstring>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using F = contracts::FrozenRmsNorm;
using B = contracts::FrozenRmsNormBackward;
using Word = unsigned short;
using Words = std::vector<Word>;
constexpr auto bf = DataType::kBFloat16;
constexpr auto fp = DataType::kFloat32;

template<class Op> void rejected(Op op) {
  try { op(); } catch (const std::invalid_argument &) { return; }
  throw std::runtime_error("expected binding rejection");
}

void domain() {
  const auto &reg = sdk::global_registry();
  const Device dev(Device::Type::kCambricon, 0);
  Context c(dev);
  Queue q;
  c.stream = q.value;
  for (std::size_t n : {0, 1, 65536, 65537}) {
    for (std::size_t d : {127, 128, 129, 256, 2560, 4095, 4096, 4097}) {
      Tensor x(nullptr, {n, d}, bf, dev), w(nullptr, {d}, bf, dev), r(nullptr, {n}, fp, dev);
      const bool ok = n && n <= 65536 && (d == 128 || d == 4096);
      require(bool(reg.can_prepare<F>(c, {x, w, x, r}, {})) == ok, "forward domain");
      require(bool(reg.can_prepare<B>(c, {x, x, w, r, x}, {})) == ok, "backward domain");
    }
  }
  Tensor x(nullptr, {2, 128}, bf, dev), w(nullptr, {128}, bf, dev), r(nullptr, {2}, fp, dev);
  Tensor gap(nullptr, {2, 128}, bf, dev, {129, 1});
  require(!reg.can_prepare<F>(c, {gap, w, x, r}, {}), "padded x accepted");
  require(!reg.can_prepare<B>(c, {gap, x, w, r, x}, {}), "padded dy accepted");
  c.stream = nullptr;
  require(!reg.can_prepare<F>(c, {x, w, x, r}, {}), "missing queue accepted");
  require(!reg.can_prepare<B>(c, {x, x, w, r, x}, {}), "missing queue accepted");
}

void trial(std::size_t d, std::size_t n) {
  const auto &reg = sdk::global_registry();
  const Device dev(Device::Type::kCambricon, 0);
  Context c(dev);
  Queue first, second;
  c.stream = first.value;
  const auto len = n * d;
  Words ones(len, 0x3f80), grad(len, 0x3f87), weights(d, 0x3f87);
  Buffer x(2*len), dy(2*len), w(2*d), y(2*len), dx(2*len), r(4*n);
  x.put(ones); dy.put(grad); w.put(weights);
  auto mat = [&](Buffer &b) { return Tensor(b.data, {n, d}, bf, dev); };
  Tensor weight(w.data, {d}, bf, dev), stats(r.data, {n}, fp, dev);
  F::Args fa{mat(x), weight, mat(y), stats};
  B::Args ba{mat(dy), mat(x), weight, stats, mat(dx)};
  auto f = reg.prepare<F>(c, fa, {3.f});
  auto b = reg.prepare<B>(c, ba, {});
  require(!f.capture_safe() && !b.capture_safe(), "unexpected graph capture");
  auto size = std::max(f.workspace_size_in_bytes(), b.workspace_size_in_bytes());
  Buffer ws(size + 256);
  c.workspace = ws.data;
  c.workspace_size_in_bytes = f.workspace_size_in_bytes() - 1;
  rejected([&] { f.run(c, fa); });
  c.workspace_size_in_bytes = b.workspace_size_in_bytes() - 1;
  rejected([&] { b.run(c, ba); });
  c.workspace_size_in_bytes = size;
  c.workspace = static_cast<char *>(ws.data) + 128;
  rejected([&] { f.run(c, fa); });
  rejected([&] { b.run(c, ba); });
  c.workspace = x.data;
  rejected([&] { f.run(c, fa); });
  rejected([&] { b.run(c, ba); });
  c.workspace = ws.data;
  Buffer extra(2*len + 128);
  Tensor shifted(static_cast<char *>(extra.data) + 2, {n, d}, bf, dev);
  rejected([&] { f.run(c, {shifted, weight, mat(y), stats}); });
  rejected([&] { b.run(c, {shifted, mat(x), weight, stats, mat(dx)}); });
  rejected([&] { f.run(c, fa, {1.f}); });
  rejected([&] { f.run(c, {mat(x), weight, mat(x), stats}); });
  rejected([&] { b.run(c, {mat(dy), mat(x), weight, stats, mat(dy)}); });
  for (int i = 0; i < 2; ++i) {
    c.stream = i ? second.value : first.value;
    c.workspace = static_cast<char *>(ws.data) + i*256;
    Words sentinel(len + 64, 0x1234);
    if (i) extra.put(sentinel);
    f.run(c, fa);
    b.run(c, {mat(dy), mat(x), weight, stats, mat(i ? extra : dx)});
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(c.stream)));
    require(y.get<Word>() == Words(len, 0x3f07), "y mismatch");
    require(r.get<float>() == std::vector<float>(n, .5f), "r mismatch");
    const auto result = (i ? extra : dx).get<Word>();
    require(std::all_of(result.begin(), result.begin() + len, [](Word u) { return u == 0x3ed5; }),
            "round dy*w before the row reduction");
    if (i) require(std::equal(result.begin() + len, result.end(), sentinel.begin() + len),
                   "partial tile overwrote tail");
  }
  require(x.get<Word>() == ones && w.get<Word>() == weights && dy.get<Word>() == grad, "input write");
  if (n != 1) return;
  // BF16(BF16(1/3) * 1.015625) is 0x3eae. Delaying the first rounding gives 0x3ead.
  weights.assign(d, 0x3f82);
  w.put(weights);
  auto rounding = reg.prepare<F>(c, fa, {8.f});
  Buffer temp(rounding.workspace_size_in_bytes());
  c.workspace = temp.data;
  c.workspace_size_in_bytes = temp.bytes;
  rounding.run(c, fa);
  check(cnrtQueueSync(second.value));
  require(y.get<Word>() == Words(d, 0x3eae), "round before weighting");
  // Exact two-term sum. Compact projection gives zero at C=128 and
  // 0xb956 at C=4096 instead of the ordered adjoint.
  weights.assign(d, 0x3f80);
  grad.assign(d, 0);
  grad[0] = 0x3f80;
  grad[1] = d == 128 ? 0x42ff : 0x4590;
  std::vector<std::uint32_t> saved{d == 128 ? 0x3f7f8060u : 0x3f715befu};
  w.put(weights); dy.put(grad); r.put(saved);
  c.workspace = ws.data;
  c.workspace_size_in_bytes = size;
  b.run(c, ba);
  check(cnrtQueueSync(second.value));
  require(dx.get<Word>().front() == (d == 128 ? 0xb380 : 0xb957), "adjoint order changed");
}
} // namespace

int main() {
  cambricon_test::use_isolated_card();
  cnrtDeviceProp_t prop{};
  cambricon_test::check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (int i = 0; i < 16; ++i)
    std::snprintf(uuid + 2*i, 3, "%02x", unsigned(prop.uuid.uuid[i]) & 255);
  auto expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID");
  cambricon_test::require(expected && std::strcmp(uuid, expected) == 0, "unexpected UUID");
  infini::rt::set_runtime_device_type(infini::ops::Device::Type::kCambricon);
  domain();
  for (int n : {1, 31, 32, 33, 63, 64, 65, 2047, 2048, 2049, 65535, 65536}) trial(128, n);
  for (int n : {1, 2, 3, 63, 64, 65, 2049}) trial(4096, n);
  std::cout << "frozen RMSNorm device tests passed\n";
}

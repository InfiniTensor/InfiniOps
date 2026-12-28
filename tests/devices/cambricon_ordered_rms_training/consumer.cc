#include "device.h"
#include <infini/ops/contracts/ordered_rms_norm.h>
#include <infini/ops/contracts/ordered_rms_norm_backward.h>
#include <infini/rt/extensions.h>
#include <algorithm>
#include <cstring>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using F = contracts::OrderedRmsNorm;
using B = contracts::OrderedRmsNormBackward;
using Word = unsigned short;
using Words = std::vector<Word>;
constexpr auto bf = DataType::kBFloat16;
constexpr std::size_t d = 2560;

template<class Op> void rejected(Op op) {
  try { op(); } catch (const std::invalid_argument &) { return; }
  throw std::runtime_error("expected a binding rejection");
}

void provider_domain() {
  const auto &reg = sdk::global_registry();
  const Device dev(Device::Type::kCambricon, 0);
  Context c(dev);
  Queue q;
  c.stream = q.value;
  const Policy f{std::string("cambricon.bang.ordered.") + F::key};
  const Policy b{std::string("cambricon.bang.ordered.") + B::key};
  for (std::size_t n : {1, 1024, 1025, 4096, 4097}) {
    for (std::size_t width : {255, 256, 257, 2559, 2560, 2561}) {
      Tensor x(nullptr, {n, width}, bf, dev), w(nullptr, {width}, bf, dev);
      Tensor r(nullptr, {n}, DataType::kFloat32, dev);
      const bool ok = (n <= 1024 && width == d) || (n <= 4096 && width == 256);
      require(bool(reg.can_prepare<F>(c, {x, {}, w, {}, x, r}, {}, f)) == ok, "forward domain");
      require(bool(reg.can_prepare<B>(c, {x, {}, x, w, r, x, {}, {}}, {}, b)) == ok, "backward domain");
    }
  }
  Tensor head(nullptr, {2, 256}, bf, dev), wh(nullptr, {256}, bf, dev);
  Tensor rh(nullptr, {2}, DataType::kFloat32, dev);
  require(!reg.can_prepare<F>(c, {head, head, wh, head, head, rh}, {}, f), "head skip");
  require(!reg.can_prepare<B>(c, {head, {}, head, wh, rh, head, head, {}}, {}, b), "head dskip");
  Tensor x(nullptr, {2, d}, bf, dev), w(nullptr, {d}, bf, dev);
  Tensor r(nullptr, {2}, DataType::kFloat32, dev);
  Tensor padded(nullptr, {2, d}, bf, dev, {d + 1, 1});
  Tensor strided(nullptr, {d}, bf, dev, {2});
  require(!reg.can_prepare<F>(c, {x, padded, w, x, x, r}, {}, f), "padded skip");
  require(!reg.can_prepare<F>(c, {x, x, w, padded, x, r}, {}, f), "padded sum");
  require(!reg.can_prepare<B>(c, {x, padded, x, w, r, x, x, {}}, {}, b), "padded dsum");
  require(!reg.can_prepare<B>(c, {x, {}, x, w, r, x, padded, {}}, {}, b), "padded dskip");
  require(!reg.can_prepare<B>(c, {x, {}, x, w, r, x, {}, strided}, {}, b), "strided dw");
}

void trial(std::size_t d, std::size_t n, bool residual, bool weight_grad, bool sum_grad) {
  const auto &reg = sdk::global_registry();
  const Device dev(Device::Type::kCambricon, 0);
  Context c(dev);
  Queue first, second;
  c.stream = first.value;
  const auto len = n * d;
  const Words gold(len, 0x3f80);
  Words ones(gold), tiny(len, 0x3b80), ds(len, 0x3e80), weights(d, 0x3f80);
  Buffer x(2*len), skip(2*len), dy(2*len), dsum(2*len), w(2*d);
  Buffer sum(2*len), y(2*len), r(4*n), dx(2*len), dskip(2*len), dw(2*d);
  x.put(ones); skip.put(tiny); dy.put(ones); dsum.put(ds); w.put(weights);
  auto mat = [&](Buffer &b) { return Tensor(b.data, {n, d}, bf, dev); };
  Tensor weight(w.data, {d}, bf, dev), stats(r.data, {n}, DataType::kFloat32, dev);
  auto opt = [&](Buffer &buffer) -> std::optional<Tensor> {
    if (residual) return mat(buffer);
    return {};
  };
  auto forward = [&](Buffer &out) {
    return F::Args{mat(x), opt(skip), weight, opt(sum), mat(out), stats};
  };
  auto backward = [&](Buffer &out) {
    B::Args a{mat(dy), opt(dsum), mat(residual ? sum : x), weight, stats, mat(out), opt(dskip), {}};
    if (!sum_grad) a.dsum.reset();
    if (weight_grad) a.dw.emplace(Tensor(dw.data, {d}, bf, dev));
    return a;
  };
  auto fa = forward(y);
  auto ba = backward(dx);
  auto f = reg.prepare<F>(c, fa, {3.f});
  auto b = reg.prepare<B>(c, ba, {});
  require(!f.capture_safe() && !b.capture_safe(), "unexpected capture support");
  Buffer workspace(std::max(f.workspace_size_in_bytes(), b.workspace_size_in_bytes()) + 256);
  c.workspace = workspace.data;
  c.workspace_size_in_bytes = f.workspace_size_in_bytes() - 1;
  rejected([&] { f.run(c, fa); });
  c.workspace_size_in_bytes = workspace.bytes - 256;
  c.workspace = static_cast<char *>(workspace.data) + 1;
  rejected([&] { b.run(c, ba); });
  c.workspace = workspace.data;
  Context overlap = c;
  overlap.workspace = x.data;
  rejected([&] { f.run(overlap, fa); });
  overlap.workspace = residual ? sum.data : x.data;
  rejected([&] { b.run(overlap, ba); });
  auto changed = backward(dx);
  if (changed.dw) changed.dw.reset();
  else changed.dw.emplace(Tensor(dw.data, {d}, bf, dev));
  rejected([&] { b.run(c, changed); });
  auto alias = forward(x);
  rejected([&] { f.run(c, alias); });
  rejected([&] { f.run(c, fa, {1.f}); });
  Buffer y2(2*len), dx2(2*len);
  for (int i = 0; i < 2; ++i) {
    c.stream = i ? second.value : first.value;
    if (i) {
      c.workspace = static_cast<char *>(workspace.data) + 256;
    }
    f.run(c, forward(i ? y2 : y));
    b.run(c, backward(i ? dx2 : dx));
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(c.stream)));
    require((i ? y2 : y).get<Word>() == gold, "y mismatch");
    require(r.get<float>() == std::vector<float>(n, .5f), "r mismatch");
    const Words expected_dx(len, sum_grad ? 0x3f80 : 0x3f40);
    require((i ? dx2 : dx).get<Word>() == expected_dx, "dx mismatch");
    if (residual)
      require(sum.get<Word>() == gold && dskip.get<Word>() == expected_dx, "residual mismatch");
    if (weight_grad) {
      const float v = .5f * n;
      std::uint32_t bits;
      std::memcpy(&bits, &v, 4);
      require(dw.get<Word>() == Words(d, (bits + 0x7fff + ((bits >> 16) & 1)) >> 16), "dw mismatch");
    }
    require(x.get<Word>() == ones && dy.get<Word>() == ones && w.get<Word>() == weights &&
            dsum.get<Word>() == ds && skip.get<Word>() == tiny, "input write");
  }
  std::cout << n << ' ' << residual << ' ' << weight_grad << ' ' << sum_grad << ' ' << f.provider_id()
            << ' ' << b.provider_id() << std::endl;
}
// The compact projection gives 0xb9b1 at column zero. With only two
// nonzero factors, sum(p*x) is exactly 2817 for every reduction tree.
void cancellation() {
  Context c(Device(Device::Type::kCambricon, 0));
  Buffer x(2*d), dy(2*d), w(2*d), r(4), dx(2*d);
  Words ones(d, 0x3f80), zeros(d), grad(d);
  grad[0] = 0x3f80;
  grad[1] = 0x4530;
  std::vector<std::uint32_t> saved{0x3f741620};
  x.put(ones); dy.put(grad); w.put(zeros); r.put(saved);
  auto mat = [&](Buffer &b) { return Tensor(b.data, {1, d}, bf, c.device); };
  B::Args args{mat(dy), {}, mat(x), Tensor(w.data, {d}, bf, c.device),
               Tensor(r.data, {1}, DataType::kFloat32, c.device), mat(dx), {}, {}};
  auto &reg = sdk::global_registry();
  require(!reg.can_prepare<B>(c, args, {}), "missing queue accepted");
  Queue q;
  c.stream = q.value;
  auto plan = reg.prepare<B>(c, args, {});
  Buffer ws(plan.workspace_size_in_bytes());
  c.workspace = ws.data;
  c.workspace_size_in_bytes = ws.bytes;
  plan.run(c, args);
  check(cnrtQueueSync(q.value));
  require(dx.get<Word>().front() == 0xb9b2, "ordered cancellation changed");
  // A residual gradient opposite to rounded dx must cancel exactly.
  // Adding it to the unrounded FP32 result would leave a nonzero value.
  Buffer dsum(2*d), dskip(2*d);
  Words upstream(d);
  upstream.front() = 0x39b2;
  dsum.put(upstream);
  args.dsum.emplace(mat(dsum));
  args.dskip.emplace(mat(dskip));
  auto residual = reg.prepare<B>(c, args, {});
  Buffer ws2(residual.workspace_size_in_bytes());
  c.workspace = ws2.data;
  c.workspace_size_in_bytes = ws2.bytes;
  residual.run(c, args);
  check(cnrtQueueSync(q.value));
  require(dx.get<Word>().front() == 0 && dskip.get<Word>().front() == 0,
          "dsum must follow BF16 rounding");
  std::cout << "ordered cancellation passed" << std::endl;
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
  provider_domain();
  cancellation();
  for (int n : {1, 63, 64, 65, 1204, 3256, 4095, 4096})
    for (bool dw : {false, true})
      trial(256, n, false, dw, false);
  for (int n : {1, 329, 330, 331, 1024})
    for (bool res : {false, true})
      for (bool dw : {false, true}) {
        trial(d, n, res, dw, res);
        if (res) trial(d, n, true, dw, false);
      }
}

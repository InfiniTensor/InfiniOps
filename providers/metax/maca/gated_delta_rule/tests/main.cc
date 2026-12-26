#include "../../../../../tests/devices/metax_device_fixture.h"
#include <infini/ops/contracts/gated_delta_rule.h>
#include <infini/ops/contracts/gated_delta_rule_backward.h>

#include <cmath>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using F = contracts::GatedDeltaRule;
using B = contracts::GatedDeltaRuleBackward;
using BF = infini::rt::BFloat16;

template<class T>
struct Array {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&mcFree)> device{nullptr, mcFree};
  explicit Array(size_t n) : host(n) {
    void *ptr = nullptr;
    check(mcMalloc(&ptr, n * sizeof(T)));
    device.reset(ptr);
  }
  void upload() {
    check(mcMemcpy(device.get(), host.data(), host.size() * sizeof(T), mcMemcpyHostToDevice));
  }
  void read() {
    check(mcMemcpy(host.data(), device.get(), host.size() * sizeof(T), mcMemcpyDeviceToHost));
  }
};

void exercise(Context ctx, size_t length, size_t head_count, size_t t) {
  const size_t rows = length * head_count, size = rows * 128;
  Array<BF> q(size), k(size), v(size), dy(size), out(size), dq(size), dk(size), dv(size);
  Array<float> g(rows), beta(rows), dg(rows), dbeta(rows);
  const size_t r = t * head_count + head_count - 1, next = r + head_count;
  const size_t key = 127, col = 95;
  // Two active tokens straddle a checkpoint or end in a short window.
  // The single nonzero state entry takes values 1 and 7/4. With unit
  // cotangent on the second output its prior adjoint is 3/2 before scaling.
  q.host[r * 128 + key] = BF::FromFloat(1);
  q.host[next * 128 + key] = BF::FromFloat(2);
  k.host[r * 128 + key] = k.host[next * 128 + key] = BF::FromFloat(1);
  v.host[r * 128 + col] = BF::FromFloat(2);
  v.host[next * 128 + col] = BF::FromFloat(4);
  beta.host[r] = .5f;
  beta.host[next] = .25f;
  dy.host[next * 128 + col] = BF::FromFloat(1);
  for (auto *a : {&q, &k, &v, &dy}) a->upload();
  g.upload();
  beta.upload();
  auto data = [&](Array<BF> &a) {
    return Tensor(a.device.get(), {1, length, head_count, 128}, DataType::kBFloat16, ctx.device);
  };
  auto gate = [&](Array<float> &a) {
    return Tensor(a.device.get(), {1, length, head_count}, DataType::kFloat32, ctx.device);
  };
  F::Args f{data(q), data(k), data(v), gate(g), gate(beta), data(out)};
  B::Args b{data(q), data(k), data(v), gate(g), gate(beta), data(dy),
            data(dq), data(dk), data(dv), gate(dg), gate(dbeta)};
  auto &reg = sdk::global_registry();
  const Policy fp{"metax.maca.gated_delta_rule.folded"};
  const Policy bp{"metax.maca.gated_delta_rule_backward.folded"};
  require(reg.default_id<F>(ctx.device.type()) == "metax.maca.gated_delta_rule" &&
          reg.default_id<B>(ctx.device.type()) == "metax.maca.gated_delta_rule_backward",
          "unexpected default");
  if (length < 32 || length > 672 || head_count > 64) {
    require(!reg.can_prepare<F>(ctx, f, {}, fp) && !reg.can_prepare<B>(ctx, b, {}, bp),
            "accepted unsupported geometry");
    return;
  }
  auto forward = reg.prepare<F>(ctx, f, {}, fp);
  auto backward = reg.prepare<B>(ctx, b, {}, bp);
  require(!forward.capture_safe() && !backward.capture_safe(), "unqualified capture");
  const size_t bytes = backward.workspace_size_in_bytes();
  Array<unsigned char> scratch(bytes + 512);
  auto *base = static_cast<unsigned char *>(scratch.device.get());
  check(mcMemset(base, 0xa5, bytes + 512));
  check(mcDeviceSynchronize());
  ctx.workspace = base + 256;
  ctx.workspace_size_in_bytes = bytes - 1;
  require(!backward.run_if_supported(ctx, b, {}), "accepted short workspace");
  ctx.workspace_size_in_bytes = bytes;
  for (auto ptr : {base + 257, static_cast<unsigned char *>(dq.device.get())}) {
    Context bad = ctx;
    bad.workspace = ptr;
    bool rejected = false;
    try {
      backward.run(bad, b);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "accepted misaligned or aliased workspace");
  }
  Context missing = ctx;
  missing.stream = nullptr;
  require(!forward.run_if_supported(missing, f, {}) && !backward.run_if_supported(missing, b, {}),
          "accepted null stream");
  Stream other;
  for (auto stream : {static_cast<mcStream_t>(ctx.stream), other.value}) {
    ctx.stream = stream;
    forward.run(ctx, f);
    backward.run(ctx, b);
    check(mcStreamSynchronize(stream));
    auto verify = [&](Array<BF> &a, size_t d, float first, float second) {
      a.read();
      for (size_t i = 0; i < size; ++i) {
        float value = i == r * 128 + d ? first : i == next * 128 + d ? second : 0.f;
        require(a.host[i].ToFloat() == BF::FromFloat(value / std::sqrt(128.f)).ToFloat(),
                "incorrect BF16 output");
      }
    };
    verify(out, col, 1, 3.5f);
    verify(dq, key, 0, 1.75f);
    verify(dk, key, 1.5f, 1);
    verify(dv, col, .75f, .5f);
    dg.read();
    dbeta.read();
    for (size_t i = 0; i < rows; ++i) {
      float a = i == next ? 1.5f : 0.f;
      float bval = i == r ? 3.f : i == next ? 6.f : 0.f;
      require(std::abs(dg.host[i] - a / std::sqrt(128.f)) < 1e-6f &&
              std::abs(dbeta.host[i] - bval / std::sqrt(128.f)) < 1e-6f,
              "incorrect gate gradients");
    }
    scratch.read();
    for (size_t i = 0; i < 256; ++i)
      require(scratch.host[i] == 0xa5 && scratch.host[bytes + 256 + i] == 0xa5,
              "workspace guard changed");
  }
}
} // namespace

int main() try {
  check(mcSetDevice(0));
  const Device device(Device::Type::kMetax, 0);
  infini::rt::set_runtime_device_type(device.type());
  Stream stream;
  Context ctx(device);
  ctx.stream = stream.value;
  exercise(ctx, 31, 1, 11);
  exercise(ctx, 32, 1, 11);
  exercise(ctx, 65, 16, 63);
  exercise(ctx, 136, 48, 131);
  exercise(ctx, 672, 1, 670);
  exercise(ctx, 673, 1, 11);
  exercise(ctx, 32, 65, 11);
  std::cout << "MetaX folded gated delta passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}

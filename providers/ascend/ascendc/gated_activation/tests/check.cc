#include "device_fixture.h"
#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>

#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_gelu_backward_v2.h>
#include <aclnnop/aclnn_gelu_v2.h>
#include <aclnnop/aclnn_mul.h>
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using F = contracts::GatedActivation;
using B = contracts::GatedActivationBackward;
using Word = std::uint16_t;
using Words = std::vector<Word>;
const Policy policy{"ascend.aclnn.gated_activation.gelu"};
constexpr auto bf = DataType::kBFloat16;
int gelu_hits, mul_hits;
aclrtStream expected;

template<class Fn> Fn resolve(const char *name) {
  auto *sym = dlsym(RTLD_NEXT, name);
  Dl_info info{};
  require(sym && dladdr(sym, &info) && std::strstr(info.dli_fname, "/libopapi.so"), "unexpected DSO");
  std::cout << name << " -> " << info.dli_fname << '\n';
  return reinterpret_cast<Fn>(sym);
}
} // namespace

extern "C" aclnnStatus aclnnGeluV2(void *w, uint64_t n, aclOpExecutor *e, aclrtStream s) {
  static auto real = resolve<decltype(&aclnnGeluV2)>("aclnnGeluV2");
  require(s == expected, "GELU stream");
  ++gelu_hits;
  return real(w, n, e, s);
}

extern "C" aclnnStatus aclnnInplaceMul(void *w, uint64_t n, aclOpExecutor *e, aclrtStream s) {
  static auto real = resolve<decltype(&aclnnInplaceMul)>("aclnnInplaceMul");
  require(s == expected && !n, "in-place multiply binding");
  ++mul_hits;
  return real(w, n, e, s);
}

namespace {
using Desc = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
Desc desc(const Tensor &t) {
  int64_t dims[] = {int64_t(t.size(0)), int64_t(t.size(1))};
  int64_t pitch[] = {t.stride(0), 1};
  int64_t storage[] = {dims[0], pitch[0]};
  Desc d(aclCreateTensor(dims, 2, ACL_BF16, pitch, 0, ACL_FORMAT_ND, storage, 2,
                         const_cast<void *>(t.data())), aclDestroyTensor);
  require(bool(d), "descriptor");
  return d;
}

void edges(const Context &ctx) {
  auto &r = sdk::global_registry();
  auto supports = [&](std::size_t t, std::size_t w) {
    auto x = Tensor(nullptr, {t, w}, bf, ctx.device);
    require(bool(r.can_prepare<F>(ctx, {x, x, x}, {1})), "default boundary");
    return bool(r.can_prepare<F>(ctx, {x, x, x}, {1}, policy));
  };
  require(supports(4096, 16384) && !supports(4097, 16384) && !supports(4096, 16385), "variant limits");
  constexpr std::size_t count = 65536;
  Words g(count), u(count, 0x3fc0), blank(count, 0x55aa);
  for (std::size_t i = 0; i < count; ++i) g[i] = Word(i);
  Buffer<Word> gate(ctx.stream, g), up(ctx.stream, u), temp(ctx.stream, blank);
  Buffer<Word> ref(ctx.stream, blank), out(ctx.stream, blank);
  auto view = [&](const auto &buffer) { return buffer.view(ctx.device, {256, 256}, bf); };
  F::Args f{view(gate), view(up), view(out)};
  auto x = desc(f.gate), y = desc(f.up), a = desc(view(temp)), z = desc(view(ref));
  expected = ctx.stream;
  std::uint64_t size = 0;
  aclOpExecutor *e = nullptr;
  require(!aclnnGeluV2GetWorkspaceSize(x.get(), 1, a.get(), &size, &e) && e && !size, "edge GELU");
  require(!aclnnGeluV2(nullptr, 0, e, expected), "edge GELU submit");
  e = nullptr;
  require(!aclnnMulGetWorkspaceSize(a.get(), y.get(), z.get(), &size, &e) && e && !size, "edge mul");
  require(!aclnnMul(nullptr, 0, e, expected), "edge mul submit");
  auto plan = r.prepare<F>(ctx, f, {1}, policy);
  plan.run(ctx, f);
  out.compare(ref.read());
  gate.compare(g);
  up.compare(u);
  std::cout << "PASS all 65536 BF16 gate patterns vs split, metadata limits" << std::endl;
}

void run(const Context &ctx, const Context &other, std::size_t t, std::size_t w,
         bool split, bool timing) {
  auto &r = sdk::global_registry();
  const auto n = t * w, pitch = split ? w * 2 : w;
  auto sync = [&] { check(rt::StreamSynchronize(ctx.stream), "stream sync"); };
  expected = ctx.stream;
  Words g(t * pitch + w + 64, 0x55aa), u(g), d(n + 64, 0x55aa), blank(d);
  std::mt19937 random(73);
  auto value = [&]() -> Word { return (random() & 0x8000) | (0x3b80 + random() % 1312); };
  for (std::size_t i = 0; i < n; ++i) {
    const auto k = i / w * pitch + i % w;
    g[k] = value();
    (split ? g[k + w] : u[k]) = value();
    d[i] = value();
  }
  Buffer<Word> gate(ctx.stream, g), up(ctx.stream, u), grad(ctx.stream, d);
  Buffer<Word> y(ctx.stream, blank), dg(ctx.stream, blank), du(ctx.stream, blank);
  Buffer<Word> a(ctx.stream, blank), da(ctx.stream, blank);
  Buffer<Word> scratch(ctx.stream, Words(16u << 20));
  auto ptr = [&](auto &buf) { return static_cast<Word *>(buf.view(ctx.device, {1}, bf).data()); };
  auto view = [&](Word *p, std::size_t stride) {
    return Tensor(p, {t, w}, bf, ctx.device, {std::ptrdiff_t(stride), 1});
  };
  F::Args f{view(ptr(gate), pitch), view(split ? ptr(gate) + w : ptr(up), pitch), view(ptr(y), w)};
  B::Args b{view(ptr(grad), w), f.gate, f.up, view(ptr(dg), w), view(ptr(du), w)};
  auto primary = r.prepare<F>(ctx, f, {1});
  auto back = r.prepare<B>(ctx, b, {1});
  require(primary.provider_id().find("ascend.ascendc.gated_activation:") == 0, "default changed");
  require(!r.can_prepare<F>(ctx, f, {0}, policy), "SiLU accepted");
  require(!r.can_prepare<F>(Context(ctx.device), f, {1}, policy), "null stream");
  require(bool(r.can_prepare<F>(ctx, f, {1}, policy)) == !split, "dense/split eligibility");
  const auto meta = view(nullptr, pitch);
  auto candidate = r.prepare<F>(ctx, {meta, meta, view(nullptr, w)}, {1}, split ? Policy{} : policy);
  if (!split) {
    require(candidate.provider_id() == policy.provider_id && !candidate.workspace_size_in_bytes(), "policy");
    require(!candidate.run_if_supported(other, f, {1}), "other stream");
    require(!candidate.run_if_supported(ctx, {f.gate, f.up, f.gate}, {1}), "alias");
    require(!candidate.run_if_supported(ctx, {f.gate, f.up, view(ptr(gate) + 1, w)}, {1}), "overlap");
    require(!candidate.run_if_supported(ctx, {f.gate, f.up, view(nullptr, w)}, {1}), "null output");
    require(!candidate.run_if_supported(ctx, f, {0}), "changed act");
    require(!candidate.run_if_supported(ctx, {f.gate, f.up, f.up}, {1}), "up alias");
    require(!candidate.run_if_supported(ctx, {view(ptr(gate), w + 1), f.up, f.y}, {1}), "changed pitch");
    Tensor odd(reinterpret_cast<char *>(ptr(y)) + 1, {t, w}, bf, ctx.device);
    require(!candidate.run_if_supported(ctx, {f.gate, f.up, odd}, {1}), "misaligned output");
    y.compare(blank);
  }
  auto gx = desc(f.gate), ux = desc(f.up), yy = desc(f.y), dy = desc(b.dy);
  auto ga = desc(view(ptr(a), w)), dda = desc(view(ptr(da), w));
  auto dgx = desc(b.dgate), dux = desc(b.dup);
  auto ws = ptr(scratch);
  std::uint64_t peak = 0;
  auto call = [&](auto query, auto exec, auto... args) {
    std::uint64_t size = 0;
    aclOpExecutor *e = nullptr;
    require(!query(args..., &size, &e) && e && size <= (32u << 20), "split query");
    peak = std::max(peak, size);
    require(!exec(size ? ws : nullptr, size, e, ctx.stream), "split submit");
  };
  auto fw = [&](int arm) {
    if (!arm) {
      call(aclnnGeluV2GetWorkspaceSize, aclnnGeluV2, gx.get(), int64_t{1}, ga.get());
      call(aclnnMulGetWorkspaceSize, aclnnMul, ga.get(), ux.get(), yy.get());
    } else if (arm == 1) primary.run(ctx, f);
    else candidate.run(ctx, f);
  };
  auto bw = [&](int arm) {
    if (!arm) {
      char tanh[] = "tanh";
      call(aclnnMulGetWorkspaceSize, aclnnMul, dy.get(), ux.get(), dda.get());
      call(aclnnMulGetWorkspaceSize, aclnnMul, dy.get(), ga.get(), dux.get());
      call(aclnnGeluBackwardV2GetWorkspaceSize, aclnnGeluBackwardV2, dda.get(), gx.get(), tanh, dgx.get());
    } else back.run(ctx, b);
  };
  fw(0);
  bw(0);
  sync();
  const auto ref = y.read(), rg = dg.read(), ru = du.read();
  for (const auto *output : {&ref, &rg, &ru})
    require(std::equal(output->begin() + n, output->end(), blank.begin() + n), "split guard");
  auto verify = [&](int arm) {
    for (auto buffer : {ptr(y), ptr(dg), ptr(du)})
      check(rt::MemcpyAsync(buffer, blank.data(), blank.size() * sizeof(Word),
                            rt::kMemcpyHostToDevice, ctx.stream), "poison output");
    sync();
    auto start = gelu_hits, mul = mul_hits;
    fw(arm);
    bw(arm);
    sync();
    int hit = arm == 2 && !split;
    require(gelu_hits - start == hit && mul_hits - mul == hit, "actual ACLNN hits");
    y.compare(ref);
    dg.compare(rg);
    du.compare(ru);
    gate.compare(g);
    up.compare(u);
    grad.compare(d);
  };
  verify(1);
  verify(2);
  if (!split) {
    // New buffers, unaligned to DMA blocks, and changed data. The exact
    // BF16 stage differs from rounding only after multiplication.
    Words left(n + 64, 0x3f80), right(n + 64, 0x3fc0), result(blank);
    Buffer<Word> l(ctx.stream, left), h(ctx.stream, right), out(ctx.stream, blank);
    F::Args next{view(ptr(l) + 1, w), view(ptr(h) + 3, w), view(ptr(out) + 5, w)};
    candidate.run(ctx, next);
    sync();
    std::fill_n(result.begin() + 5, n, Word(0x3fa1));
    out.compare(result);
    l.compare(left);
    h.compare(right);
    y.compare(ref);
    verify(2);
  }
  std::cout << "PASS " << t << " " << w << " " << split << " " << candidate.provider_id()
            << " split_workspace=" << peak << std::endl;
  if (!timing) return;
  using Clock = std::chrono::steady_clock;
  auto start = gelu_hits, mul = mul_hits;
  for (int i = 0; i < 42; ++i) {
    for (int j = 0; j < 3; ++j) {
      int arm = (i + (i % 2 ? 2 - j : j)) % 3;
      if (split && arm == 2) continue;
      auto begin = Clock::now();
      fw(arm);
      sync();
      auto middle = Clock::now();
      bw(arm);
      sync();
      auto end = Clock::now();
      if (i >= 6)
        std::cout << "DATA " << t << ' ' << w << ' ' << split << ' ' << i << ' ' << arm << ' '
                  << std::chrono::duration<double, std::micro>(middle - begin).count() << ' '
                  << std::chrono::duration<double, std::micro>(end - middle).count() << '\n';
    }
  }
  require(gelu_hits - start == 42 * (split ? 1 : 2) && mul_hits - mul == 42 * !split, "timed hits");
  std::cout << "HITS " << gelu_hits - start << ' ' << mul_hits - mul << std::endl;
  verify(1);
  verify(2);
}
} // namespace

int main(int argc, char **) {
  try {
    auto dev = select_device(0);
    Stream a, b;
    Context ctx(dev), other(dev);
    ctx.stream = a.value;
    other.stream = b.value;
    edges(ctx);
    for (auto t : {317, 316, 318, 315}) run(ctx, other, t, 10240, false, argc > 1);
    for (auto w : {1, 17, 32, 4096, 10239, 10241, 12288}) run(ctx, other, 317, w, false, argc > 1);
    for (auto w : {17, 10240, 10241}) run(ctx, other, 317, w, true, argc > 1);
    run(other, ctx, 63, 4096, false, argc > 1);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

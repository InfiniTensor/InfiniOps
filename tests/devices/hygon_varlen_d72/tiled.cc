#include <infini/ops/contracts/flash_attn_varlen_backward.h>
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::FlashAttnVarlenFunc;
using B = contracts::FlashAttnVarlenBackward;
using Word = std::uint16_t;
constexpr Word sentinel = 0x51ab, one = 0x3f80;
constexpr std::size_t width = 72, pad = 8;

// Work in raw BF16 words so halfway rounding and over-stores are observable.
struct Guarded {
  std::vector<Word> host;
  std::unique_ptr<void, decltype(&cudaFree)> device{nullptr, cudaFree};
  explicit Guarded(std::size_t n) : host(n + 2 * pad, sentinel) {
    void *ptr{};
    checked(cudaMalloc(&ptr, bytes()));
    device.reset(ptr);
    std::fill(host.begin() + pad, host.end() - pad, 0);
  }
  std::size_t bytes() const { return host.size() * sizeof(Word); }
  Word *data() const { return static_cast<Word *>(device.get()) + pad; }
  Word &operator[](std::size_t j) { return host[j + pad]; }
  void send(cudaStream_t stream) const {
    checked(cudaMemcpyAsync(device.get(), host.data(), bytes(), cudaMemcpyHostToDevice, stream));
  }
  std::vector<Word> read() const {
    std::vector<Word> got(host.size());
    checked(cudaMemcpy(got.data(), device.get(), bytes(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < pad; ++i)
      require(got[i] == sentinel && got[got.size() - i - 1] == sentinel, "over-store");
    return got;
  }
};

struct Case {
  Device dev;
  std::size_t n, heads;
  Guarded q, k, v, out, lse, grad, dq, dk, dv, cu;
  Tensor view(Word *ptr) const {
    return Tensor(ptr, {n, heads, width}, DataType::kBFloat16, dev);
  }
  Tensor offsets() const { return Tensor(cu.data(), {2}, DataType::kInt32, dev); }
  Tensor stats() const { return Tensor(lse.data(), {heads, n}, DataType::kFloat32, dev); }
  F::Args forward(bool save) const {
    F::Args a{view(q.data()), view(k.data()), view(v.data()), offsets(), offsets(), view(out.data())};
    if (save) a.softmax_lse.emplace(stats());
    return a;
  }
  B::Args backward() const {
    return {view(q.data()), view(k.data()), view(v.data()), offsets(), offsets(), view(out.data()),
            stats(), view(grad.data()), view(dq.data()), view(dk.data()), view(dv.data())};
  }
  Case(Device d, std::size_t rows, std::size_t h, bool flip)
      : dev(d), n(rows), heads(h), q(n*h*width), k(n*h*width), v(n*h*width), out(n*h*width),
        lse(2*n*h), grad(n*h*width), dq(n*h*width), dk(n*h*width), dv(n*h*width), cu(4) {
    const std::int32_t prefix[]{0, static_cast<std::int32_t>(n)};
    std::memcpy(&cu[0], prefix, sizeof(prefix));
    // K=0 makes P uniform. The signed V channel sums exactly to zero, so
    // dQ=0, dK[:,0]=scale*V[:,0], dV=dO. Two ties round in opposite directions.
    for (std::size_t i = 0; i < n*h; ++i) {
      auto row = i / h, j = i * width;
      q[j] = grad[j] = one;
      if (row < n/2*2) v[j] = ((row & 1) != flip) ? 0xbf80 : one;
      if (n == 4096) {
        v[j+1] = one + (row & 1);
        v[j+2] = one + 1 + (row & 1);
      }
    }
    for (auto *x : {&out, &lse, &dq, &dk, &dv})
      std::fill(x->host.begin() + pad, x->host.end() - pad, sentinel);
  }
  void send(cudaStream_t stream) const {
    for (auto *x : {&q, &k, &v, &out, &lse, &grad, &dq, &dk, &dv, &cu}) x->send(stream);
  }
  void verify() const {
    for (auto *x : {&q, &k, &v, &cu, &grad}) require(x->read() == x->host, "input modified");
    auto y = out.read(), x = dq.read(), w = dk.read(), z = lse.read();
    require(dv.read() == grad.host, "dV mismatch");
    for (std::size_t i = 0; i < n*heads; ++i) {
      float f;
      std::memcpy(&f, z.data() + pad + 2*i, sizeof(f));
      require(std::abs(f - std::log(float(n))) < 1e-6f, "LSE mismatch");
      for (std::size_t d = 0; d < width; ++d) {
        const auto j = i * width + d + pad;
        Word expected = n == 4096 && d == 1 ? one : n == 4096 && d == 2 ? one + 2 : 0;
        require(y[j] == expected, "output or RNE mismatch");
        require((x[j] & 0x7fff) == 0, "dQ mismatch");
        const Word val = v.host[j];
        require(!d && val ? w[j] == ((val & 0x8000) | 0x3e00) : !(w[j] & 0x7fff), "dK mismatch");
      }
    }
  }
};

// Exercise all three nonzero gradients with two equally frequent scores.
// Channel 71 is in the partial MMAC fragment. The independent closed form
// uses the saved BF16 output in the VJP, as required by the contract.
Word round_bf16(float f) {
  std::uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  return Word((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

void two_scores(Context ctx) {
  constexpr int n = 512, h = 4;
  constexpr double scale = .125;
  Case c(ctx.device, n, h, false);
  for (int i = 0; i < n*h; ++i) {
    const auto j = i * width;
    c.q[j] = c.grad[j] = c.v[j] = 0;
    c.q[j+71] = c.grad[j+71] = one;
    c.k[j+71] = c.v[j+71] = i/h < n/2 ? one : 0xbf80;
  }
  auto f = functional::prepare_flash_attn_varlen_func_args(ctx, c.forward(true), {n,n,scale});
  auto b = functional::prepare_flash_attn_varlen_backward_args(ctx, c.backward(), {n,n,scale});
  auto stream = static_cast<cudaStream_t>(ctx.stream);
  c.send(stream);
  f.run(ctx, c.forward(true));
  b.run(ctx, c.backward());
  checked(cudaStreamSynchronize(stream));
  auto y = c.out.read(), x = c.dq.read(), k = c.dk.read(), v = c.dv.read(), z = c.lse.read();
  const double m = std::tanh(scale);
  const Word saved = round_bf16(m);
  std::uint32_t bits = std::uint32_t(saved) << 16;
  float o;
  std::memcpy(&o, &bits, sizeof(o));
  for (int i = 0; i < n*h; ++i) {
    const auto j = pad + i * width + 71;
    const int sign = i/h < n/2 ? 1 : -1;
    float logsum;
    std::memcpy(&logsum, z.data()+pad+2*i, sizeof(logsum));
    require(std::abs(logsum-std::log(n*std::cosh(scale))) < 1e-6, "two-score LSE");
    require(y[j] == saved, "two-score output");
    require(x[j] == round_bf16(scale*(1-m*o)), "two-score dQ");
    require(k[j] == round_bf16(scale*(1+sign*m)*(sign-o)), "two-score dK");
    require(v[j] == round_bf16(1+sign*m), "two-score dV");
  }
}

void reject_wrong_owner(const Context &owner) {
  // Change only the declared device. Never activate or allocate on a
  // second card. Real stream ownership must be checked on both routes.
  Context wrong(Device(Device::Type::kHygon, owner.device.index() + 1));
  wrong.stream = owner.stream;
  for (int n : {128, 257}) {
    const Tensor q(nullptr, {std::size_t(n), 3, width}, DataType::kBFloat16, wrong.device);
    const Tensor cu(nullptr, {2}, DataType::kInt32, wrong.device);
    const Tensor stats(nullptr, {3, std::size_t(n)}, DataType::kFloat32, wrong.device);
    auto &registry = sdk::global_registry();
    require(!registry.can_prepare<F>(wrong, {q, q, q, cu, cu, q}, {n, n}),
            "forward accepted a stream owned by another device");
    require(!registry.can_prepare<B>(wrong, {q, q, q, cu, cu, q, stats, q, q, q, q}, {n, n}),
            "backward accepted a stream owned by another device");
  }
}

void test(Context first, Context next, int n, int h) {
  const F::Attrs fa{n, n, 0.125, false, {-1,-1}};
  const B::Attrs ba{n, n, 0.125, false, {-1,-1}};
  Case a(first.device, n, h, false), b(first.device, n, h, true);
  auto f = functional::prepare_flash_attn_varlen_func_args(first, a.forward(false), fa);
  auto t = functional::prepare_flash_attn_varlen_func_args(first, a.forward(true), fa);
  auto vjp = functional::prepare_flash_attn_varlen_backward_args(first, a.backward(), ba);
  std::cout << n << " rows, " << h << " heads, " << f.provider_id() << ", " << vjp.provider_id() << '\n';
  require(!f.workspace_size_in_bytes() && !t.workspace_size_in_bytes() &&
              !vjp.workspace_size_in_bytes(), "unexpected workspace");

  auto good = a.forward(false);
  Context empty(first.device);
  require(!f.run_if_supported(empty, good, fa), "unowned stream accepted");
  for (Word *p : {static_cast<Word *>(nullptr), a.q.data(), a.k.data() + 4, a.out.data() + 1}) {
    F::Args bad{good.q, good.k, good.v, good.cu_seqlens_q, good.cu_seqlens_k, a.view(p)};
    require(!f.run_if_supported(first, bad, fa), "invalid output accepted");
  }
  auto grad = a.backward();
  B::Args alias{grad.q, grad.k, grad.v, grad.cu_seqlens_q, grad.cu_seqlens_k,
                grad.out, grad.softmax_lse, grad.grad_out, grad.dq, grad.dq, grad.dv};
  require(!vjp.run_if_supported(first, alias, ba), "gradient alias accepted");
  require(!f.run_if_supported(first, good, {n,n,0.125,true,{-1,-1}}), "causal rebind accepted");
  require(!sdk::global_registry().can_prepare<F>(first, good, {n,n,0.125,false,{1,-1}}),
          "local window accepted");

  for (auto *c : {&a, &b}) {
    auto &ctx = c == &a ? first : next;
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    c->send(stream);
    checked(cudaStreamSynchronize(stream));
    f.run(ctx, c->forward(false));
    checked(cudaStreamSynchronize(stream));
    auto inference = c->out.read();
    t.run(ctx, c->forward(true));
    vjp.run(ctx, c->backward());
    checked(cudaStreamSynchronize(stream));
    require(inference == c->out.read(), "LSE changed attention");
    c->verify();
  }

  // NaN Q and +inf scores poison their rows. A -inf score contributes
  // zero probability, while special V channels must still propagate.
  auto stream = static_cast<cudaStream_t>(first.stream);
  a.q[0] = 0x7fc0;
  a.k[width] = 0x7f80;
  a.k[2*width] = 0xff80;
  a.v[5*h*width + 2*width + 1] = 0x7fc0;
  a.v[6*h*width + 2*width + 2] = 0x7f80;
  a.v[7*h*width + 2*width + 3] = 0xff80;
  a.send(stream);
  t.run(first, a.forward(true));
  checked(cudaStreamSynchronize(stream));
  auto y = a.out.read(), z = a.lse.read();
  auto nan = [](Word w) { return (w & 0x7fff) > 0x7f80; };
  require(nan(y[pad]), "NaN query");
  for (int i = 0; i < n; ++i) {
    auto j = pad + (i*h+2)*width;
    require(nan(y[j-width]) && nan(y[j+1]) && y[j+2] == 0x7f80 && y[j+3] == 0xff80, "nonfinite V");
    float f;
    std::memcpy(&f, z.data() + pad + 2*(n+i), sizeof(f));
    require(f == std::numeric_limits<float>::infinity(), "positive infinity LSE");
    std::memcpy(&f, z.data() + pad + 2*(2*n+i), sizeof(f));
    require(std::abs(f - std::log(float(n-1))) < 1e-6f, "negative infinity score");
  }
  // A NaN in another tile must still propagate even after an infinite peak.
  a.k[(n-1)*h*width + width] = 0x7fc0;
  a.send(stream);
  t.run(first, a.forward(true));
  checked(cudaStreamSynchronize(stream));
  z = a.lse.read();
  for (int i = 0; i < n; ++i) {
    float f;
    std::memcpy(&f, z.data() + pad + 2*(n+i), sizeof(f));
    require(std::isnan(f), "NaN and infinity LSE");
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_tiled_d72 ORDINAL");
    int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    Stream a, b;
    Context first(Device(Device::Type::kHygon, ordinal)), next(first);
    first.stream = a.handle;
    next.stream = b.handle;
    reject_wrong_owner(first);
    two_scores(first);
    test(first, next, 257, 3);
    test(first, next, 4096, 16);
    std::cout << "HYGON_TILED_D72_PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

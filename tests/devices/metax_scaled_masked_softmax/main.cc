#include <infini/ops/contracts/scaled_masked_softmax.h>
#include <infini/ops/contracts/scaled_masked_softmax_backward.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using F = contracts::ScaledMaskedSoftmax;
using B = contracts::ScaledMaskedSoftmaxBackward;
using Bits = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
const Policy forward{"metax_maca.metax.attention.scaled_masked_softmax.ordered"};
const Policy backward{"metax_maca.metax.attention.scaled_masked_softmax_backward.ordered"};

Bits round_bf(float x) {
  std::uint32_t word;
  std::memcpy(&word, &x, sizeof(word));
  const unsigned low = word & 65535;
  return (word >> 16) + (low > 32768 || (low == 32768 && (word & 65536)));
}

float expand(Bits x) {
  std::uint32_t word = unsigned(x) << 16;
  float value;
  std::memcpy(&value, &word, sizeof(value));
  return value;
}

template<class T> struct Data {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&mcFree)> device{nullptr, mcFree};
  explicit Data(size_t count) : host(count + 2, T(77)) {
    void *p{};
    check(mcMalloc(&p, bytes()));
    device.reset(p);
  }
  size_t bytes() const { return host.size() * sizeof(T); }
  T *ptr(size_t offset = 1) const { return static_cast<T *>(device.get()) + offset; }
  void upload() { check(mcMemcpy(ptr(0), host.data(), bytes(), mcMemcpyHostToDevice)); }
  std::vector<T> read() const {
    auto result = host;
    check(mcMemcpy(result.data(), ptr(0), bytes(), mcMemcpyDeviceToHost));
    require(result.front() == host.front() && result.back() == host.back(), "guard overwritten");
    return result;
  }
};

// In row zero BF16(268 / sqrt(128)) cancels -23.75 exactly.
// In row one the tie at 1 + 2^-8 must round to even before softmax.
void check_rounding(const Context &ctx) {
  Data<Bits> x(4), mask(4), out(4);
  Data<float> p(4);
  const float scale = 1.f / std::sqrt(128.f);
  x.host[1] = round_bf(268.f);
  x.host[2] = 0;
  x.host[3] = round_bf(11.3125f);
  x.host[4] = 0;
  mask.host[1] = round_bf(-23.75f);
  mask.host[2] = 0;
  mask.host[3] = round_bf(1.f / 256);
  mask.host[4] = round_bf(1.f);
  for (auto *v : {&x, &mask, &out}) v->upload();
  p.upload();
  const Tensor::Shape shape{1,1,2,2};
  auto view = [&](Data<Bits> &v) { return Tensor(v.ptr(), shape, bf, ctx.device); };
  const F::Args a{view(x), view(mask), view(out),
                  Tensor(p.ptr(), shape, DataType::kFloat32, ctx.device)};
  auto plan = sdk::global_registry().prepare<F>(ctx, a, {scale}, forward);
  plan.run(ctx, a);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  const auto saved = p.read();
  const auto prob = out.read();
  for (size_t i = 1; i <= 4; ++i)
    require(saved[i] == .5f && prob[i] == round_bf(.5f), "staged BF16 rounding");
}

// A BF16 scale would produce 5.90625 instead of 5.9375 in the first case.
void check_scale(const Context &ctx, float scale, float expected) {
  Data<Bits> dy(2), dx(2);
  Data<float> p(2);
  dy.host[1] = round_bf(268.f);
  dy.host[2] = 0;
  p.host[1] = p.host[2] = .5f;
  dy.upload();
  p.upload();
  dx.upload();
  const Tensor::Shape shape{1,1,1,2};
  const B::Args a{Tensor(dy.ptr(), shape, bf, ctx.device),
                  Tensor(p.ptr(), shape, DataType::kFloat32, ctx.device),
                  Tensor(dx.ptr(), shape, bf, ctx.device)};
  auto plan = sdk::global_registry().prepare<B>(ctx, a, {scale}, backward);
  plan.run(ctx, a);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  const auto result = dx.read();
  require(expand(result[1]) == expected && expand(result[2]) == -expected, "FP32 scale lost");
  require(p.read() == p.host && dy.read() == dy.host, "VJP modified its inputs");
  std::cout << "scale " << scale << " VJP 67 -> " << expand(result[1]) << ' '
            << expand(result[2]) << std::endl;
}

void verify(const Context &prepare, const Context &run, size_t n, size_t h,
            size_t q, size_t k, size_t m, size_t g, float scale) {
  const auto &reg = sdk::global_registry();
  const size_t count = n*h*q*k;
  const Tensor::Shape shape{n,h,q,k}, mask_shape{m,g,q,k};
  Data<Bits> x(count), mask(m*g*q*k), y(count), dy(count), dx(count);
  Data<float> p(count);
  auto fa = [&](size_t shift) {
    return F::Args{Tensor(x.ptr(shift), shape, bf, run.device),
                   Tensor(mask.ptr(shift), mask_shape, bf, run.device),
                   Tensor(y.ptr(shift), shape, bf, run.device),
                   Tensor(p.ptr(shift), shape, DataType::kFloat32, run.device)};
  };
  auto ba = [&](size_t shift) {
    return B::Args{Tensor(dy.ptr(shift), shape, bf, run.device), fa(shift).p32,
                   Tensor(dx.ptr(shift), shape, bf, run.device)};
  };
  const auto a = fa(1);
  const auto b = ba(1);
  if (k > 1024) {
    require(bool(F::validate(run, a, {scale}, true)) && bool(B::validate(run, b, {scale}, true)),
            "expected legal wide row");
    require(!reg.can_prepare<F>(run, a, {scale}, forward) &&
            !reg.can_prepare<B>(run, b, {scale}, backward), "wide row accepted");
    return;
  }

  for (size_t i = 0; i < count; ++i) {
    float value = (int(i * 47 % 367) - 183) * .09375f;
    if ((i/k)%q == 1) value = (i%k == k-1 ? 1.e30f : -1.e30f);
    if ((i/k)%q == 2) value = 0.f;
    x.host[i+1] = round_bf(value);
    dy.host[i+1] = round_bf((int(i * 31 % 181) - 90) * .03125f);
  }
  for (size_t i = 0; i < m*g*q*k; ++i) {
    float bias = (int(i*23 % 107) - 53) * .01171875f;
    if ((i/k)%q == 0 && i%k) bias = -INFINITY;
    if ((i/k)%q == 2) bias = -std::numeric_limits<float>::max() * .99609375f;
    mask.host[i+1] = round_bf(bias);
  }
  for (auto *v : {&x,&mask,&dy,&y,&dx}) v->upload();
  p.upload();
  auto f = reg.prepare<F>(prepare, fa(0), {scale}, forward);
  auto r = reg.prepare<B>(prepare, ba(0), {scale}, backward);
  require(f.provider_id() == forward.provider_id && r.provider_id() == backward.provider_id &&
          !f.workspace_size_in_bytes() && !r.workspace_size_in_bytes(), "unexpected plan");
  Context empty(run.device);
  require(!f.run_if_supported(empty, a, {scale}) && !r.run_if_supported(empty, b, {scale}),
          "missing stream");
  require(!f.run_if_supported(run, {a.score,a.mask,a.score,a.p32}, {scale}) &&
          !r.run_if_supported(run, {b.dprob,b.p32,b.dprob}, {scale}), "alias accepted");
  require(!reg.can_prepare<F>(run, a, {INFINITY}, forward) &&
          !reg.can_prepare<B>(run, b, {NAN}, backward) &&
          !reg.can_prepare<B>(run, {b.dprob,a.prob,b.dscore}, {scale}, backward),
          "bad scale or reduced saved probabilities");
  if (q > 1) {
    Tensor short_mask(mask.ptr(), {m,g,1,k}, bf, run.device);
    require(!reg.can_prepare<F>(run, {a.score,short_mask,a.prob,a.p32}, {scale}, forward),
            "broadcast on query axis");
    if (k > 1) {
      Data<Bits> storage(n*h*q*(k+1));
      Tensor padded(storage.ptr(), shape, bf, run.device,
                    {long(h*q*(k+1)),long(q*(k+1)),long(k+1),1});
      require(!reg.can_prepare<F>(run, {padded,a.mask,a.prob,a.p32}, {scale}, forward) &&
              !reg.can_prepare<B>(run, {padded,b.p32,b.dscore}, {scale}, backward), "row pitch");
    }
  }

  // Shift all addresses by one element and consume the freshly written p32
  // on a second stream. No synchronization between forward and backward.
  f.run(run, a);
  r.run(run, b);
  check(mcStreamSynchronize(static_cast<mcStream_t>(run.stream)));
  const auto saved = p.read();
  const auto out = y.read(), grad = dx.read();
  require(!f.run_if_supported(run, a, {scale + 1.f}) &&
          !r.run_if_supported(run, b, {scale + 1.f}), "changed scale accepted");
  require(x.read() == x.host && mask.read() == mask.host && dy.read() == dy.host, "input changed");

  size_t witnesses = 0;
  for (size_t row = 0; row < n*h*q; ++row) {
    const size_t base = 1 + row*k;
    const size_t batch = m == 1 ? 0 : row / (h*q);
    const size_t head = g == 1 ? 0 : (row / q) % h;
    const size_t mask_row = (batch*g + head)*q + row%q;
    std::vector<double> ref(k);
    for (size_t j = 0; j < k; ++j) {
      const float z = expand(round_bf(expand(x.host[base+j]) * scale));
      ref[j] = expand(round_bf(z + expand(mask.host[1+mask_row*k+j])));
    }
    const double largest = *std::max_element(ref.begin(), ref.end());
    double sum = 0;
    for (auto &z : ref) {
      z = std::exp(z - largest);
      sum += z;
    }

    // Compute the FP32 VJP from the actual saved values, never from prob.
    std::array<float,128> lanes{};
    for (size_t j = 0; j < k; ++j) {
      const size_t i = base+j;
      const double expected = ref[j]/sum;
      require(std::abs(saved[i]-expected) <= 1.e-6*expected + 1.e-9, "saved FP32");
      require(out[i] == round_bf(saved[i]), "prob is not the BF16 cast of p32");
      lanes[j%128] = std::fma(expand(dy.host[i]), saved[i], lanes[j%128]);
    }
    for (size_t d = 64; d; d /= 2)
      for (size_t j = 0; j < d; ++j) lanes[j] += lanes[j+d];
    for (size_t j = 0; j < k; ++j) {
      const size_t i = base+j;
      const float delta = (expand(dy.host[i])-lanes[0])*saved[i];
      const Bits expected = round_bf(expand(round_bf(delta))*scale);
      if (expected != round_bf(delta*scale)) ++witnesses;
      require(grad[i] == expected, "ordered VJP or scale rounding");
    }
  }
  if (k == 671) require(witnesses > 0, "missing pre-scale rounding witness");
  std::cout << "PASS " << n << ' ' << h << ' ' << q << ' ' << k << " mask " << m << ' '
            << g << " scale " << scale << " witnesses " << witnesses << std::endl;
}
} // namespace

int main() {
  try {
    check(mcSetDevice(0));
    Stream first, second;
    Context a(Device(Device::Type::kMetax, 0)), b(a.device);
    a.stream = first.value;
    b.stream = second.value;
    check_rounding(b);
    check_scale(b, 1.f/std::sqrt(128.f), 5.9375f);
    check_scale(b, .0625f, 4.1875f);
    for (size_t m : {1,2})
      for (size_t g : {1,3})
        for (size_t k : {1,3,63,128,129,315,512,513,671,879,1024,1025})
          verify(a,b,2,3,7,k,m,g,k == 3 ? 0.f : -.371f);
    verify(a,b,1,1,65537,1,1,1,1.f);
    std::cout << "METAX_SCALED_MASKED_SOFTMAX_PASS\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

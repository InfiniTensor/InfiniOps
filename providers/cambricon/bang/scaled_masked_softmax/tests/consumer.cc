#include "device.h"
#include <infini/ops/contracts/scaled_masked_softmax.h>
#include <infini/ops/contracts/scaled_masked_softmax_backward.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using F = contracts::ScaledMaskedSoftmax;
using G = contracts::ScaledMaskedSoftmaxBackward;
using B = std::uint16_t;
constexpr auto bf = DataType::kBFloat16, fp = DataType::kFloat32;
const Device device(Device::Type::kCambricon, 0);
const Policy fwd{"cambricon.bang.scaled_masked_softmax"};
const Policy bwd{"cambricon.bang.scaled_masked_softmax_backward"};

B pack(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return B((u + 32767u + ((u >> 16) & 1u)) >> 16);
}

float unpack(B b) {
  std::uint32_t u = std::uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float rounded(float f) { return unpack(pack(f)); }

void identify() {
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (unsigned i = 0; i < 16; ++i)
    std::snprintf(uuid + 2 * i, 3, "%02x", unsigned(static_cast<unsigned char>(prop.uuid.uuid[i])));
  auto expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID");
  require(expected && !std::strcmp(uuid, expected), "MLU UUID mismatch");
  std::cout << "logical0=" << prop.name << " uuid=" << uuid << std::endl;
}

struct Fixture {
  std::unique_ptr<Buffer> memory;
  std::vector<float> expected;
  Tensor tensor;

  static Fixture read(std::istream &in, bool reject) {
    std::size_t n, h, q, k;
    std::string type;
    require(bool(in >> n >> h >> q >> k >> type), "fixture shape");
    std::vector<float> x(n*h*q*k);
    if (!reject)
      for (auto &f : x) require(bool(in >> f), "fixture value");
    auto dt = type == "float32" ? fp : bf;
    auto buf = std::make_unique<Buffer>(x.size() * (dt == fp ? 4 : 2));
    if (dt == fp) buf->put(x);
    else {
      std::vector<B> words(x.size());
      std::transform(x.begin(), x.end(), words.begin(), pack);
      buf->put(words);
    }
    Tensor t(buf->data, {n,h,q,k}, dt, device);
    return {std::move(buf), std::move(x), t};
  }

  void poison() {
    std::vector<B> bad(memory->bytes / 2, 0x7fc0);
    memory->put(bad);
  }

  void verify() {
    if (tensor.dtype() == fp) {
      auto got = memory->get<float>();
      for (std::size_t i = 0; i < got.size(); ++i)
        require(std::abs(got[i] - expected[i]) < 1.e-6f, "fixture p32");
    } else {
      auto got = memory->get<B>();
      for (std::size_t i = 0; i < got.size(); ++i)
        require(unpack(got[i]) == expected[i], "fixture BF16");
    }
  }
};

void suites(std::istream &in, const Context &ctx) {
  auto &reg = sdk::global_registry();
  std::string name;
  int count = 0;
  while (in >> name) {
    bool grad, reject;
    float scale;
    require(bool(in >> grad >> reject >> scale), "fixture attributes");
    auto x = Fixture::read(in, reject), m = Fixture::read(in, reject);
    auto y = Fixture::read(in, reject);
    y.poison();
    if (grad) {
      G::Args a{x.tensor, m.tensor, y.tensor};
      require(bool(reg.can_prepare<G>(ctx, a, {scale}, bwd)) != reject, "G support");
      if (!reject) reg.prepare<G>(ctx, a, {scale}, bwd).run(ctx, a);
    } else {
      auto p = Fixture::read(in, reject);
      p.poison();
      F::Args a{x.tensor, m.tensor, y.tensor, p.tensor};
      require(bool(reg.can_prepare<F>(ctx, a, {scale}, fwd)) != reject, "F support");
      if (!reject) {
        reg.prepare<F>(ctx, a, {scale}, fwd).run(ctx, a);
        check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
        p.verify();
      }
    }
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    if (!reject) y.verify();
    std::cout << name << " grad=" << grad << " reject=" << reject << " OK" << std::endl;
    ++count;
  }
  require(count >= 6, "missing shared tests");
}

void scale_probe(const Context &ctx) {
  auto &reg = sdk::global_registry();
  const Tensor::Shape shape{1, 1, 1, 2};
  Buffer x(4), mask(4), y(4), p(8), dy(4), dx(4);
  auto t = [&](Buffer &b) { return Tensor(b.data, shape, bf, device); };
  F::Args a{t(x), t(mask), t(y), Tensor(p.data, shape, fp, device)};
  G::Args b{t(dy), a.p32, t(dx)};
  std::vector<B> input{pack(67.f), 0}, zeros(2), upstream{pack(268.f), 0};
  std::vector<float> half{.5f, .5f};
  x.put(input);
  mask.put(zeros);
  dy.put(upstream);
  for (float scale : {1.f/std::sqrt(128.f), 0.0625f}) {
    mask.put(zeros);
    const float expected = rounded(67.f*scale);
    const float reduced = rounded(67.f*rounded(scale));
    reg.prepare<F>(ctx, a, {scale}, fwd).run(ctx, a);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(std::abs(p.get<float>()[1] - 1.f/(1.f + std::exp(expected))) < 1.e-7f,
            "forward narrowed scale");
    // A mask that exactly cancels the rounded product exposes either
    // folding the two operations or rounding the scalar prematurely.
    std::vector<B> cancel{pack(-expected), 0};
    mask.put(cancel);
    reg.prepare<F>(ctx, a, {scale}, fwd).run(ctx, a);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(p.get<float>() == half, "missing BF16 rounding before mask");
    p.put(half);
    reg.prepare<G>(ctx, b, {scale}, bwd).run(ctx, b);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    auto got = dx.get<B>();
    std::cout << "p32=[0.5,0.5] dprob=[268,0] scale=" << scale << " expected=" << expected
              << " actual=" << unpack(got[0]) << ',' << unpack(got[1]) << " low=" << reduced << std::endl;
    require(unpack(got[0]) == expected && unpack(got[1]) == -expected, "backward narrowed scale");
  }
}

void exercise(std::size_t n, std::size_t h, std::size_t q, std::size_t k,
              std::size_t m, std::size_t g, float scale, bool extreme = false) {
  auto &reg = sdk::global_registry();
  const std::size_t count = n*h*q*k, bias = m*g*q*k;
  Queue streams[2];
  Context ctx(device);
  ctx.stream = streams[0].value;
  Buffer x(2*(count+2)), mask(2*(bias+2)), y(x.bytes), p(2*x.bytes), dy(x.bytes), dx(x.bytes);
  auto bind = [&](Buffer &b, int offset) {
    return Tensor(static_cast<B *>(b.data) + offset, {n,h,q,k}, bf, device);
  };
  auto args = [&](int offset) {
    return F::Args{bind(x, offset), Tensor(static_cast<B *>(mask.data) + offset, {m,g,q,k}, bf, device),
                   bind(y, offset), Tensor(static_cast<float *>(p.data) + offset, {n,h,q,k}, fp, device)};
  };
  auto a = args(0);
  G::Args b{bind(dy, 0), a.p32, bind(dx, 0)};
  if (k > 1024) {
    require(!reg.can_prepare<F>(ctx, a, {scale}, fwd) &&
            !reg.can_prepare<G>(ctx, b, {scale}, bwd), "oversize accepted");
    return;
  }
  auto forward = reg.prepare<F>(ctx, a, {scale}, fwd);
  auto backward = reg.prepare<G>(ctx, b, {scale}, bwd);
  require(forward.provider_id() == fwd.provider_id && backward.provider_id() == bwd.provider_id &&
          !forward.workspace_size_in_bytes() && !backward.workspace_size_in_bytes() &&
          !forward.capture_safe() && !backward.capture_safe(), "wrong plan");
  Tensor misaligned(static_cast<char *>(x.data) + 1, {n,h,q,k}, bf, device);
  require(!forward.run_if_supported(ctx, {misaligned,a.mask,a.prob,a.p32}, {scale}) &&
          !backward.run_if_supported(ctx, {misaligned,b.p32,b.dscore}, {scale}), "misalignment");
  require(!reg.can_prepare<F>(ctx, a, {NAN}, fwd) && !reg.can_prepare<G>(ctx, b, {INFINITY}, bwd),
          "nonfinite scale");
  require(!forward.run_if_supported(ctx, {a.score, a.mask, a.score, a.p32}, {scale}) &&
          !backward.run_if_supported(ctx, {b.dprob, b.p32, b.dprob}, {scale}), "alias");
  ctx.stream = nullptr;
  require(!reg.can_prepare<F>(ctx, a, {scale}, fwd) && !reg.can_prepare<G>(ctx, b, {scale}, bwd),
          "null stream");
  ctx.stream = streams[1].value;
  if (k > 1) {
    Tensor gap(x.data, {n,h,q,k}, bf, device,
               {long(2*h*q*k), long(2*q*k), long(2*k), 2});
    require(!reg.can_prepare<F>(ctx, {gap,a.mask,a.prob,a.p32}, {scale}, fwd) &&
            !reg.can_prepare<G>(ctx, {gap,b.p32,b.dscore}, {scale}, bwd), "strided");
  }
  auto rebound = args(1);
  G::Args grad_args{bind(dy, 1), rebound.p32, bind(dx, 1)};
  std::vector<B> hx(count+2, 0x51aa), hm(bias+2, 0x51aa), hd = hx;
  std::vector<float> hp(count+2, -77.f);
  y.put(hx);
  dx.put(hx);
  p.put(hp);
  std::mt19937 rng(711 + k);
  std::uniform_real_distribution<float> value(-3.f, 3.f);
  for (std::size_t i = 0; i < count; ++i) {
    hx[i+1] = pack(value(rng));
    hd[i+1] = pack(value(rng));
    if (extreme) hx[i+1] = i % 3 == 0 ? 0x7f7f : 0xff7f;
  }
  for (std::size_t i = 0; i < bias; ++i)
    hm[i+1] = i % k && i % 3 == 1 ? 0xff80 : pack(value(rng));
  x.put(hx);
  mask.put(hm);
  dy.put(hd);
  forward.run(ctx, rebound);
  check(cnrtQueueSync(streams[1].value));
  auto saved = p.get<float>();
  backward.run(ctx, grad_args);
  check(cnrtQueueSync(streams[1].value));
  auto prob = y.get<B>(), grad = dx.get<B>();
  require(x.get<B>() == hx && mask.get<B>() == hm && dy.get<B>() == hd &&
          p.get<float>() == saved, "mutated input");
  for (auto i : {std::size_t(0),count+1})
    require(prob[i] == 0x51aa && grad[i] == 0x51aa && saved[i] == -77.f, "guard");
  std::vector<float> row(k);
  std::size_t wrong_order = 0, narrow = 0;
  for (std::size_t r = 0; r < count / k; ++r) {
    auto off = r*k + 1;
    auto mo = (((m == 1 ? 0 : r/(q*h))*g + (g == 1 ? 0 : r/q%h))*q + r%q)*k + 1;
    for (std::size_t i = 0; i < k; ++i)
      row[i] = rounded(rounded(unpack(hx[off+i])*scale) + unpack(hm[mo+i]));
    float high = *std::max_element(row.begin(), row.end()), sum = 0, dot = 0, reduced = 0;
    for (std::size_t i = 0; i < k; ++i) {
      sum += (row[i] = std::exp(row[i] - high));
      dot += saved[off+i] * unpack(hd[off+i]);
      reduced += unpack(prob[off+i]) * unpack(hd[off+i]);
    }
    for (std::size_t i = 0; i < k; ++i) {
      const auto j = off+i;
      const float expected = row[i]/sum;
      require(std::abs(saved[j] - expected) <= 2.e-6f && prob[j] == pack(saved[j]), "forward");
      if (!row[i]) require(saved[j] == 0.f, "masked lane");
      const float vjp = saved[j]*(unpack(hd[j]) - dot);
      const float ref = rounded(rounded(vjp)*scale);
      require(std::abs(unpack(grad[j])-ref) <= 2.e-6f + 0.016f*std::abs(ref), "VJP");
      wrong_order += ref != rounded(vjp*scale);
      narrow += ref != rounded(rounded(unpack(prob[j])*(unpack(hd[j])-reduced))*scale);
    }
  }
  if (n == 1 && h == 1 && q == 3) return;
  std::cout << "N,H,Q,K=" << n << ',' << h << ',' << q << ',' << k << " M,G=" << m << ',' << g
            << " scale=" << scale << " extreme=" << extreme << " order_sensitive=" << wrong_order
            << " p32_sensitive=" << narrow << " OK" << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "consumer fixtures.txt");
  identify();
  const auto &r = sdk::global_registry();
  require(!r.has_default(F::key, device.type()) && !r.has_default(G::key, device.type()),
          "isolated candidate package created a default");
  std::cout << fwd.provider_id << " " << bwd.provider_id << std::endl;
  Queue queue;
  Context ctx(device);
  ctx.stream = queue.value;
  std::ifstream input(argv[1]);
  suites(input, ctx);
  scale_probe(ctx);
  for (auto m : {1,2})
    for (auto g : {1,3}) exercise(2,3,115,127,m,g,-0.37131f);
  exercise(1,2,3,1,1,1,0.f);
  exercise(1,2,19,65,1,2,0.f);
  exercise(1,1,33,64,1,1,1.f,true);
  exercise(1,2,37,671,1,1,1.f/std::sqrt(128.f));
  exercise(1,1,17,1024,1,1,0.0625f);
  exercise(1,1,1,1025,1,1,0.375f);
  for (int width = 1; width <= 1024; ++width) {
    try {
      exercise(1,1,3,width,1,1,0.088388346f);
    } catch (...) {
      std::cerr << "width=" << width << std::endl;
      throw;
    }
  }
  std::cout << "all widths 1..1024 OK" << std::endl;
  std::cout << "PASS" << std::endl;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}

#include <infini/ops/contracts/add.h>
#include <infini/ops/contracts/bias_activation.h>
#include <infini/ops/contracts/gelu.h>
#include "../cuda_eager_fixture.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::BiasActivation;
using A = contracts::Add;
using G = contracts::Gelu;
using Bits = std::uint16_t;
constexpr auto dtype = DataType::kBFloat16;
const Policy policy{"hygon.dtk.bias_activation.rows"};

struct Storage {
  std::vector<Bits> host;
  std::unique_ptr<void, decltype(&cudaFree)> device{nullptr, cudaFree};
  explicit Storage(std::size_t n) : host(n + 24, 0xc2c6) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    device.reset(p);
  }
  std::size_t bytes() const { return host.size() * sizeof(Bits); }
  Bits *at(int offset) { return static_cast<Bits *>(device.get()) + offset; }
  void reset() { checked(cudaMemcpy(at(0), host.data(), bytes(), cudaMemcpyHostToDevice)); }
  std::vector<Bits> read() {
    std::vector<Bits> out(host.size());
    checked(cudaMemcpy(out.data(), at(0), bytes(), cudaMemcpyDeviceToHost));
    return out;
  }
};

void exercise(const Context &first, const Context &second, std::size_t l, std::size_t c,
              int act, bool save, bool special, bool bench) {
  const auto n = l * c;
  Storage x(n), bias(c), y(n), pre(n), ref(n), sum(n);
  using BF = infini::rt::BFloat16;
  auto encode = [](float v) {
    auto bf = BF::FromFloat(v);
    Bits bits;
    std::memcpy(&bits, &bf, sizeof(bits));
    return bits;
  };
  for (std::size_t i = 0; i <= n; ++i)
    x.host[8 + i] = special ? Bits(i) : encode((int(i * 919 % 8191) - 4095) / 997.f);
  for (std::size_t i = 0; i <= c; ++i)
    bias.host[8 + i] = special ? 0x8000 : encode((int(i * 71 % 293) - 146) / 131.f);
  if (special) {
    // An all-negative-zero bias keeps signed zeros. Also cover pairs
    // of non-finite operands in the second sweep of all BF16 codes.
    if (c == 32) {
      constexpr Bits values[] = {0x7f80, 0xff80, 0x7fc1, 0x7f81, 0xffc2, 1, 0x8001, 0x7f7f};
      for (std::size_t i = 0; i <= c; ++i) bias.host[8 + i] = values[i % 8];
    }
  }
  x.reset();
  bias.reset();
  auto matrix = [&](Storage &s, int off) { return Tensor(s.at(off), {l, c}, dtype, first.device); };
  auto binding = [&](int off) -> F::Args {
    return {matrix(x, off), Tensor(bias.at(off), {c}, dtype, first.device),
            matrix(y, off), save ? std::optional<Tensor>(matrix(pre, off)) : std::nullopt};
  };
  auto &registry = sdk::global_registry();
  auto a = binding(8);
  auto add = registry.prepare<A>(first, {a.x, a.bias, matrix(sum, 8)}, {1.0});
  auto gelu = registry.prepare<G>(first, {matrix(sum, 8), matrix(ref, 8)}, {act == 1});
  auto fused = registry.prepare<F>(first, a, {act}, policy);
  require(fused.provider_id() == policy.provider_id && !fused.workspace_size_in_bytes(), "wrong plan");
  require(!registry.can_prepare<F>(first, a, {act}), "variant unexpectedly default");
  require(!registry.can_prepare<F>(first, a, {2}, policy), "QuickGELU accepted");
  require(!registry.can_prepare<F>(first, a, {3}, policy), "invalid mode accepted");
  require(!fused.run_if_supported(first, a, {1 - act}), "changed approximation accepted");
  if (l > 1 && c > 1) {
    auto transpose = Tensor(x.at(8), {l, c}, dtype, first.device, {1, std::ptrdiff_t(l)});
    require(!registry.can_prepare<F>(first, {transpose, a.bias, a.y, a.pre}, {act}, policy),
            "transposed input accepted");
  }
  std::cout << "PLAN " << l << ' ' << c << ' ' << act << ' ' << save << ' ' << special << ' '
            << add.provider_id() << ' ' << gelu.provider_id() << ' ' << fused.provider_id() << std::endl;
  for (int off : {8, 9, 8}) {
    const auto &ctx = off == 9 ? second : first;
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto f = binding(off);
    auto rejected = [&](const F::Args &bad) {
      try { fused.run(ctx, bad); }
      catch (const std::invalid_argument &) { return; }
      throw std::runtime_error("accepted overlapping output");
    };
    rejected({f.x, f.bias, f.x, f.pre});
    if (n > 1) rejected({f.x, f.bias, matrix(x, off + 1), f.pre});
    rejected({f.x, Tensor(y.at(off), {c}, dtype, first.device), f.y, f.pre});
    if (save) {
      rejected({f.x, f.bias, f.y, f.y});
      rejected({f.x, f.bias, f.y, f.x});
    }
    for (auto s : {&ref, &sum, &pre, &y}) s->reset();
    A::Args aa{f.x, f.bias, matrix(sum, off)};
    G::Args ga{aa.out, matrix(ref, off)};
    auto submit = [&](bool candidate) {
      if (candidate) fused.run(ctx, f);
      else {
        add.run(ctx, aa);
        gelu.run(ctx, ga);
      }
    };
    submit(false);
    submit(true);
    checked(cudaStreamSynchronize(stream));
    if (bench) {
      bench = false;
      auto time = [&](bool candidate) {
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        submit(candidate);
        checked(cudaStreamSynchronize(stream));
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
      };
      for (int i = -8; i < 40; ++i) {
        const bool reverse = i % 2 != 0;
        const double t0 = time(reverse);
        const double t1 = time(!reverse);
        if (i >= 0)
          std::cout << "PAIR " << l << ' ' << c << ' ' << act << ' ' << save << ' ' << i
                    << ' ' << (reverse ? t1 : t0) << ' ' << (reverse ? t0 : t1) << '\n';
      }
    }
    auto check = [&](Storage &dst, const std::vector<Bits> &expected) {
      auto got = dst.read();
      for (std::size_t i = 0; i < got.size(); ++i) {
        Bits want = i < std::size_t(off) || i >= off + n ? dst.host[i] : expected[i];
        if (want != got[i]) {
          std::cerr << "offset " << off << " index " << i << " want " << want << " got " << got[i] << '\n';
          throw std::runtime_error("bit mismatch");
        }
      }
    };
    check(y, ref.read());
    check(pre, save ? sum.read() : pre.host);
    require(x.read() == x.host && bias.read() == bias.host, "input changed");
    std::cout << "OK " << off << ' ' << n << std::endl;
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2 || (argc == 3 && std::string(argv[2]) == "--bench"),
            "usage: hygon_bias_activation PCI_BDF [--bench]");
    int count = 0;
    char bus[64]{};
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "isolate one device");
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    require(strcasecmp(bus, argv[1]) == 0, "unexpected PCI device");
    checked(cudaSetDevice(0));
    Stream a, b;
    Context first(Device(Device::Type::kHygon, 0)), second(first.device);
    first.stream = a.handle;
    second.stream = b.handle;
    for (int act : {1, 0}) {
      for (bool save : {false, true}) {
        exercise(first, second, 4096, 4304, act, save, false, argc == 3);
        exercise(first, second, 16, 4096, act, save, true, false);
        exercise(first, second, 2048, 32, act, save, true, false);
        exercise(first, second, 1, 1, act, save, false, false);
        exercise(first, second, 3, 4303, act, save, false, argc == 3);
        exercise(first, second, 256, 4096, act, save, false, argc == 3);
      }
    }
    std::cout << "PASS " << bus << std::endl;
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}

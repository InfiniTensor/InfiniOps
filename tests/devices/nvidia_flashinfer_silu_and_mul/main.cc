#include <infini/ops/contracts/silu_and_mul.h>
#include "../cuda_eager_fixture.h"

#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::SiluAndMul;
using Word = std::uint16_t;
const Policy flash{"nvidia.flashinfer.silu_and_mul"};
constexpr auto fallback = "nvidia_cuda.nvidia.activation.silu_and_mul.strided";

// Independent double precision SiLU reference rounded once, ties to even.
// The first triples distinguish gate rounding: (-4, 1.25) would give adc2
// in FP16, (0.5, 1.5) would give 3eee in BF16. Include signed zero and Inf.
struct Sample { Word gate, up, result; };
constexpr Sample half_cases[] = {
    {0xc400, 0x3d00, 0xadc1}, {0x3c00, 0x4200, 0x4063},
    {0xbc00, 0x4000, 0xb84e}, {0x8000, 0x4000, 0x8000},
    {0x4100, 0xbe00, 0xc2ee}, {0xc000, 0x3a00, 0xb1b9},
    {0x7c00, 0x3c00, 0x7c00}, {0x3c80, 0xb8c0, 0xb809}};
constexpr Sample bf_cases[] = {
    {0x3f00, 0x3fc0, 0x3eef}, {0x3f80, 0x4040, 0x400c},
    {0xbf80, 0x4000, 0xbf0a}, {0x8000, 0x4000, 0x8000},
    {0x4020, 0xbfc0, 0xc05e}, {0xbfa0, 0x3fe0, 0xbef9},
    {0x7f80, 0x3f80, 0x7f80}, {0x4080, 0x4040, 0x413d}};

struct Storage {
  std::vector<Word> host;
  std::unique_ptr<void, decltype(&cudaFree)> memory{nullptr, cudaFree};
  explicit Storage(std::size_t n) : host(n + 32, 0xdead) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    memory.reset(p);
  }
  std::size_t bytes() const { return host.size() * sizeof(Word); }
  Word *at(std::size_t i) { return static_cast<Word *>(memory.get()) + i; }
  void upload() { checked(cudaMemcpy(at(0), host.data(), bytes(), cudaMemcpyHostToDevice)); }
  void verify() {
    std::vector<Word> actual(host.size());
    checked(cudaMemcpy(actual.data(), at(0), bytes(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < host.size(); ++i) {
      if (host[i] == actual[i]) continue;
      std::cerr << "word " << i << " expected " << std::hex << host[i]
                << " got " << actual[i] << std::dec << '\n';
      throw std::runtime_error("value, input or guard changed");
    }
  }
};

void exercise(Context first, Context second, DataType dtype, std::size_t width) {
  const auto *cases = dtype == DataType::kFloat16 ? half_cases : bf_cases;
  constexpr std::size_t rows = 6;
  const auto count = rows * width;
  Storage x(2 * count), y(count);
  auto args = [&](Word *input, Word *out) -> Op::Args {
    return {Tensor(input, {2, 3, 2 * width}, dtype, first.device),
            Tensor(out, {2, 3, width}, dtype, first.device)};
  };
  auto &reg = sdk::global_registry();
  auto plan = reg.prepare<Op>(first, args(nullptr, nullptr), {}, flash);
  require(plan.provider_id() == flash.provider_id && !plan.workspace_size_in_bytes(),
          "wrong provider or workspace");
  const auto valid = args(x.at(8), y.at(8));
  auto unbound = first;
  unbound.stream = nullptr;
  require(!reg.can_prepare<Op>(unbound, valid, {}, flash), "missing stream");
  require(!reg.can_prepare<Op>(first, args(x.at(8), x.at(16)), {}, flash), "partial alias");
  require(!reg.can_prepare<Op>(first, args(x.at(8), x.at(8)), {}, flash), "exact alias");
  x.upload();
  y.upload();
  require(!plan.run_if_supported(first, args(nullptr, y.at(8)), {}), "missing input");
  require(!plan.run_if_supported(first, args(x.at(9), y.at(8)), {}), "input alignment");
  require(!plan.run_if_supported(first, args(x.at(8), y.at(9)), {}), "output alignment");
  require(!plan.run_if_supported(first, args(x.at(8), x.at(16)), {}), "rebound alias");
  require(!plan.run_if_supported(unbound, valid, {}), "rebound stream");
  x.verify();
  y.verify();

  for (std::size_t pass = 0; pass < 2; ++pass) {
    const auto &ctx = pass ? second : first;
    const auto offset = 8 + 8 * pass;
    for (std::size_t i = 0; i < count; ++i) {
      const auto &s = cases[(i + i / width + pass) % 8];
      const auto j = offset + i + (i / width) * width;
      x.host[j] = s.gate;
      x.host[j + width] = s.up;
    }
    x.upload();
    y.upload();
    for (std::size_t i = 0; i < count; ++i)
      y.host[offset + i] = cases[(i + i / width + pass) % 8].result;
    checked(cudaStreamSynchronize(nullptr));
    plan.run(ctx, args(x.at(offset), y.at(offset)));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    x.verify();
    y.verify();
  }
  std::cout << plan.provider_id() << (dtype == DataType::kFloat16 ? " FP16" : " BF16")
            << " rows=" << rows << " width=" << width << " streams=2 first=0x"
            << std::hex << cases[0].result << std::dec << " PASS\n";
}

void selection(Context ctx) {
  auto &reg = sdk::global_registry();
  Storage x(16), y(8);
  auto args = [&](int offset) -> Op::Args {
    return {Tensor(x.at(offset), {16}, DataType::kFloat16, ctx.device),
            Tensor(y.at(offset), {8}, DataType::kFloat16, ctx.device)};
  };
  const auto pref = reg.resolve_preference<Op>(ctx, flash);
  auto lookup = [&](const auto &) { return &pref; };
  auto retained = reg.prepare_preferred<Op>(ctx, args(0), {}, lookup);
  auto immediate = reg.try_prepare_preferred<Op>(ctx, args(0), {}, lookup, true);
  require(immediate && immediate->provider_id() == flash.provider_id, "lost immediate variant");
  require(!reg.try_prepare_preferred<Op>(ctx, args(1), {}, lookup, true), "unaligned preference");
  std::cout << "retained=" << retained.provider_id() << " immediate=" << immediate->provider_id()
            << std::endl;
  require(retained.provider_id() == fallback, "preference narrowed retained bindings");
  for (int i = 0; i < 8; ++i) {
    x.host[i + 1] = half_cases[i].gate;
    x.host[i + 9] = half_cases[i].up;
  }
  x.upload();
  y.upload();
  checked(cudaStreamSynchronize(nullptr));
  require(!immediate->run_if_supported(ctx, args(1), {}), "unaligned variant rebind");
  require(retained.run_if_supported(ctx, args(1), {}), "lost element-aligned fallback");
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  for (int i = 0; i < 8; ++i) y.host[i + 1] = half_cases[i].result;
  x.verify();
  y.verify();
}

void boundaries(Context ctx) {
  auto &reg = sdk::global_registry();
  auto pair = [&](std::size_t rows, std::size_t w, DataType dt = DataType::kFloat16) -> Op::Args {
    return {Tensor(nullptr, {rows, 2 * w}, dt, ctx.device),
            Tensor(nullptr, {rows, w}, dt, ctx.device)};
  };
  for (auto a : {pair(0, 8), pair(3, 0)})
    reg.prepare<Op>(ctx, a, {}, flash).run(ctx, a);
  for (auto a : {pair(1, 7), pair(1, 9), pair(1, 8, DataType::kFloat32),
                 pair(1, 8, DataType::kFloat64), pair(1, 1ULL << 31), pair(1ULL << 31, 8)})
    require(!reg.can_prepare<Op>(ctx, a, {}, flash), "unsupported shape or dtype");
  auto a = pair(2, 8);
  auto tensor = [&](std::size_t w, std::ptrdiff_t pitch) {
    return Tensor(nullptr, {2, w}, DataType::kFloat16, ctx.device, {pitch, 1});
  };
  for (auto bad : {Op::Args{tensor(15, 15), a.out}, Op::Args{tensor(16, 17), a.out},
                   Op::Args{a.input, tensor(8, 9)}, Op::Args{a.input, tensor(8, 7)}})
    require(!reg.can_prepare<Op>(ctx, bad, {}, flash), "layout or overlap");
  require(reg.prepare<Op>(ctx, a, {}).provider_id() == fallback, "default changed");
  // Explicitly retry a valid padded view only after a preflight miss.
  Storage x(34), y(18);
  for (int row = 0; row < 2; ++row)
    for (int j = 0; j < 8; ++j) {
      x.host[row * 17 + j] = half_cases[j].gate;
      x.host[row * 17 + j + 8] = half_cases[j].up;
    }
  x.upload();
  y.upload();
  Op::Args padded{Tensor(x.at(0), {2, 16}, DataType::kFloat16, ctx.device, {17, 1}),
                  Tensor(y.at(0), {2, 8}, DataType::kFloat16, ctx.device, {9, 1})};
  require(!reg.can_prepare<Op>(ctx, padded, {}, flash), "padded preflight");
  auto native = reg.prepare<Op>(ctx, padded, {});
  require(native.provider_id() == fallback, "wrong fallback");
  checked(cudaStreamSynchronize(nullptr));
  native.run(ctx, padded);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  for (int row = 0; row < 2; ++row)
    for (int j = 0; j < 8; ++j) y.host[row * 9 + j] = half_cases[j].result;
  x.verify();
  y.verify();
  std::cout << "empty, dtype, limits, layout and fallback " << native.provider_id() << " PASS\n";
}
} // namespace

int main() {
  try {
    checked(cudaSetDevice(0));
    Stream s, t;
    Context first{Device(Device::Type::kNvidia, 0)}, second{first.device};
    first.stream = s.handle;
    second.stream = t.handle;
    selection(first);
    boundaries(first);
    for (auto dtype : {DataType::kFloat16, DataType::kBFloat16})
      for (auto width : {8, 256, 8192, 12288}) exercise(first, second, dtype, width);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

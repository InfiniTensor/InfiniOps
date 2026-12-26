#include <infini/ops/contracts/sum.h>
#include "../cuda_eager_fixture.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BF = infini::rt::BFloat16;
using Sum = contracts::Sum;
const Policy ordered{std::string("hygon.dtk.sum_gqa_ordered:") + Sum::hash};
constexpr auto dtype = DataType::kBFloat16;

struct Storage {
  std::vector<BF> host;
  std::unique_ptr<void, decltype(&cudaFree)> gpu{nullptr, cudaFree};

  explicit Storage(std::size_t count) : host(count + 16, BF::FromFloat(-73)) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    gpu.reset(p);
  }
  std::size_t bytes() const { return host.size() * sizeof(BF); }
  BF *at(std::size_t i) { return static_cast<BF *>(gpu.get()) + i; }
  void upload() { checked(cudaMemcpy(gpu.get(), host.data(), bytes(), cudaMemcpyHostToDevice)); }
  void verify() {
    std::vector<BF> actual(host.size());
    checked(cudaMemcpy(actual.data(), gpu.get(), bytes(), cudaMemcpyDeviceToHost));
    require(!std::memcmp(actual.data(), host.data(), bytes()), "GQA data or guard mismatch");
  }
};

void check(const Context &first, const Context &second, std::size_t tokens, int axis) {
  const std::size_t plane = tokens * 128;
  const Tensor::Shape xs{1, 8, 4, tokens, 128}, ys{1, 8, 1, tokens, 128};
  const Sum::Attrs attrs{std::vector<std::int64_t>{axis}, true};
  Storage a(32 * plane), b(8 * plane), c(32 * plane), d(8 * plane);
  const Tensor x(a.at(8), xs, dtype, first.device), y(b.at(8), ys, dtype, first.device);
  auto plan = functional::prepare_sum(first, x, y, attrs, ordered);
  require(plan.provider_id() == ordered.provider_id && !plan.workspace_size_in_bytes(),
          "expected explicit zero-workspace GQA");
  const Tensor alias(a.at(9), ys, dtype, first.device);
  require(!plan.run_if_supported(first, {x, alias}, attrs) &&
              !sdk::global_registry().can_prepare<Sum>(first, {x, alias}, attrs, ordered),
          "GQA accepted overlap");
  const Tensor shorter(a.at(8), {1, 8, 4, tokens - 1, 128}, dtype, first.device);
  const Tensor reduced(b.at(8), {1, 8, 1, tokens - 1, 128}, dtype, first.device);
  require(!plan.run_if_supported(first, {shorter, reduced}, attrs), "changed metadata accepted");
  Context no_stream(first.device);
  require(!plan.run_if_supported(no_stream, {x, y}, attrs), "missing stream accepted");

  const float inf = std::numeric_limits<float>::infinity();
  const float cases[][4] = {
      {0x1p26f, 1, -0x1p26f, 1}, {0x1p26f, -0x1p26f, 1, 1}, {256, 1, -256, 1},
      {-0.f, -0.f, -0.f, -0.f}, {inf, -inf, 1, 0}, {-inf, -1, -2, -3},
      {std::numeric_limits<float>::quiet_NaN(), 1, 2, 3}, {1, 0x1p-8f, 0, 0},
      {1, 3 * 0x1p-8f, 0, 0}, {0x1p-126f, -0x1p-127f, 0, 0},
      {0x1p127f, 0x1p127f, -0x1p127f, 0}};
  std::mt19937 rng(143);
  auto run = [&](const Context &ctx, Storage &input, Storage &output, std::size_t pad) {
    const Tensor in(input.at(pad), xs, dtype, ctx.device);
    const Tensor out(output.at(pad), ys, dtype, ctx.device);
    std::vector<BF> expected = output.host;
    for (std::size_t h = 0; h < 8; ++h) {
      for (std::size_t i = 0; i < plane; ++i) {
        float sum = 0;
        for (unsigned j = 0; j < 4; ++j) {
          const float v = i < sizeof(cases) / sizeof(cases[0]) ? cases[i][j] :
              std::ldexp(float(int(rng() % 513) - 256), int(rng() % 61) - 30);
          const BF value = BF::FromFloat(v);
          input.host[pad + (4 * h + j) * plane + i] = value;
          sum += value.ToFloat();
        }
        expected[pad + h * plane + i] = BF::FromFloat(sum);
      }
    }
    input.upload();
    output.upload();
    auto baseline = functional::prepare_sum(ctx, in, out, attrs);
    require(baseline.provider_id() == std::string("hygon.dtk.sum_axis:") + Sum::hash,
            "default Sum changed");
    baseline.run(ctx, {in, out});
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    std::vector<BF> reference(expected.size());
    checked(cudaMemcpy(reference.data(), output.gpu.get(), output.bytes(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < expected.size(); ++i)
      require(!std::memcmp(&expected[i], &reference[i], sizeof(BF)) ||
                  (std::isnan(expected[i].ToFloat()) && std::isnan(reference[i].ToFloat())),
              "default Sum differs from sequential reference");
    input.verify();
    output.upload();
    plan.run(ctx, {in, out});
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    output.host.swap(reference);
    output.verify(); // Includes NaN payloads, zero signs and both guards.
    input.verify();
  };
  run(first, a, b, 8);
  run(second, c, d, 1);
  a.verify();
  b.verify();
  std::cout << "GQA exact T=" << tokens << " axis=" << axis << " aligned + rebound\n";
}

void negatives(const Context &ctx) {
  Storage a(32 * 513 * 128), b(8 * 513 * 128);
  const auto &registry = sdk::global_registry();
  const Sum::Attrs attrs{std::vector<std::int64_t>{2}, true};
  for (std::size_t t : {255, 513}) {
    const Tensor x(a.at(8), {1, 8, 4, t, 128}, dtype, ctx.device);
    const Tensor y(b.at(8), {1, 8, 1, t, 128}, dtype, ctx.device);
    require(!registry.can_prepare<Sum>(ctx, {x, y}, attrs, ordered), "unsupported T accepted");
  }
  const Tensor x(a.at(8), {1, 8, 4, 316, 128}, dtype, ctx.device);
  const Tensor y(b.at(8), {1, 8, 1, 316, 128}, dtype, ctx.device);
  const Tensor padded(a.at(8), {1, 8, 4, 316, 128}, dtype, ctx.device,
                      {32 * 316 * 129, 4 * 316 * 129, 316 * 129, 129, 1});
  const Tensor drop(b.at(8), {1, 8, 316, 128}, dtype, ctx.device);
  const Tensor other(b.at(8), {1, 1, 4, 316, 128}, dtype, ctx.device);
  require(!registry.can_prepare<Sum>(ctx, {padded, y}, attrs, ordered) &&
              !registry.can_prepare<Sum>(ctx, {x, drop}, {attrs.dim, false}, ordered) &&
              !registry.can_prepare<Sum>(ctx, {x, other}, {std::vector<std::int64_t>{1}, true}, ordered),
          "GQA accepted incompatible layout or axis");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_sum_gqa ORDINAL");
    const int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    Stream a, b;
    Context first(Device(Device::Type::kHygon, ordinal)), second(first.device);
    first.stream = a.handle;
    second.stream = b.handle;
    negatives(first);
    for (auto t : {256, 314, 315, 319, 322, 327, 328, 330, 346, 355, 357, 358, 390, 432, 446, 455, 508, 512})
      check(first, second, t, t % 2 ? -3 : 2);
    std::cout << "HYGON_GQA_PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

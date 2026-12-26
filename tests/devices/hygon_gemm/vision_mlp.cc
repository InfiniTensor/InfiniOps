#include <infini/ops/contracts/gemm.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Gemm = contracts::Gemm;
using Word = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
constexpr Word poison = 0x7fc1;
constexpr std::size_t guard = 16;

struct Matrix {
  std::vector<Word> host;
  std::unique_ptr<void, decltype(&cudaFree)> storage{nullptr, cudaFree};

  explicit Matrix(std::size_t count) : host(count + guard * 2, poison) {
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    storage.reset(p);
  }
  Word *data() const { return static_cast<Word *>(storage.get()); }
  std::size_t bytes() const { return host.size() * sizeof(Word); }
  void upload() const { checked(cudaMemcpy(data(), host.data(), bytes(), cudaMemcpyHostToDevice)); }
  void verify(const char *message) const {
    std::vector<Word> actual(host.size());
    checked(cudaMemcpy(actual.data(), data(), bytes(), cudaMemcpyDeviceToHost));
    require(actual == host, message);
  }
};

struct Shape {
  std::size_t m, n, k;
  bool column_a, column_b;
};

void exercise(Device device, Shape shape, Matrix &x, Matrix &w, Matrix &y) {
  const auto [m, n, k, column_a, column_b] = shape;
  const auto bind = [&](std::size_t offset) {
    using S = Tensor::Stride;
    return Gemm::Args{
        Tensor(x.data() + offset, {shape.m, shape.k}, bf, device,
               {shape.column_a ? 1 : S(shape.k), shape.column_a ? S(shape.m) : 1}),
        Tensor(w.data() + offset, {shape.k, shape.n}, bf, device,
               {shape.column_b ? 1 : S(shape.n), shape.column_b ? S(shape.k) : 1}),
        Tensor(y.data() + offset, {shape.m, shape.n}, bf, device)};
  };
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.handle;
  const auto &registry = sdk::global_registry();
  Gemm::Attrs attrs{};
  auto plan = registry.prepare<Gemm>(ctx, bind(guard), attrs);
  require(plan.provider_id() == std::string("pilot.hygon.gemm.0:") + Gemm::hash &&
              !plan.workspace_size_in_bytes(), "expected workspace-free DTK BLAS");
  for (std::size_t pass : {0, 1, 2}) {
    ctx.stream = pass == 2 ? nullptr : (pass == 1 ? second.handle : first.handle);
    const auto offset = guard + (pass == 1 ? 1 : 0);
    const auto args = bind(offset);
    auto changed = attrs;
    changed.allow_split_k = false;
    require(!plan.run_if_supported(ctx, args, changed), "accepted changed policy");
    for (auto *ptr : {x.data() + offset, w.data() + offset + 1})
      require(!plan.run_if_supported(ctx, {args.a, args.b, Tensor(ptr, {m, n}, bf, device)}, attrs),
              "accepted overlapping output");

    std::fill(x.host.begin(), x.host.end(), poison);
    std::fill(w.host.begin(), w.host.end(), poison);
    std::fill(y.host.begin(), y.host.end(), poison);
    std::fill_n(x.host.begin() + offset, m * k, Word{0});
    y.upload();
    // Each row selects one K position, including the last element
    // of the partial tile. All nonzero products are exactly representable.
    for (std::size_t t = 0; t < k; ++t)
      for (std::size_t j = 0; j < n; ++j)
        w.host[offset + (column_b ? j * k + t : t * n + j)] =
            Word(0x3800 + (t * 197 + j * 37 + pass * 71) % 4093);
    for (std::size_t i = 0; i < m; ++i) {
      const auto t = i + 1 == m ? k - 1 : (i * 157 + pass * 13) % k;
      const Word sign = i % 2 ? 0x8000 : 0;
      x.host[offset + (column_a ? t * m + i : i * k + t)] =
          Word(sign | (i < 2 ? 0x7f80 : 0x3f80));
      for (std::size_t j = 0; j < n; ++j) {
        const auto value = w.host[offset + (column_b ? j * k + t : t * n + j)];
        y.host[offset + i * n + j] = Word(sign | (i < 2 ? 0x7f80 : value));
      }
    }
    x.upload();
    w.upload();
    checked(cudaStreamSynchronize(nullptr));
    plan.run(ctx, args);
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    x.verify("input changed");
    w.verify("weight changed");
    y.verify("wrong output or guard after vision shape switch");
  }
  std::cout << m << "x" << n << "x" << k << " passed\n";
}

// Compare mixed-exponent products with the original independent 64-row
// submissions. Signed selectors alone cannot detect a different K reduction.
void check_projection_order(Device device, Matrix &x, Matrix &w, Matrix &y,
                            std::size_t m, std::size_t n, bool transposed) {
  constexpr std::size_t k = 1152, tile = 64;
  require(m % tile == 0, "expected full reference tiles");
  std::mt19937 gen(143);
  for (auto *matrix : {&x, &w}) {
    const auto count = matrix == &x ? m * k : std::max(n * k, m * k + 8);
    std::fill(matrix->host.begin(), matrix->host.end(), poison);
    for (std::size_t i = 0; i < count; ++i) {
      const auto bits = gen();
      matrix->host[guard + i] = Word((bits & 0x8000) | (0x3800 + (bits >> 16) % 3072));
    }
    matrix->upload();
  }
  auto *input = x.data() + guard;
  const auto bind = [&](std::size_t first, std::size_t rows) {
    return Gemm::Args{Tensor(input + first * k, {rows, k}, bf, device),
                      Tensor(w.data() + guard, {k, n}, bf, device,
                             {transposed ? 1 : Tensor::Stride(n), transposed ? Tensor::Stride(k) : 1}),
                      Tensor(y.data() + guard + first * n, {rows, n}, bf, device)};
  };
  Context ctx(device);
  const auto &registry = sdk::global_registry();
  Gemm::Attrs attrs{};
  auto block = registry.prepare<Gemm>(ctx, bind(0, tile), attrs);
  auto full = registry.prepare<Gemm>(ctx, bind(0, m), attrs);
  // Rebind the prepared plan to shared and partially overlapping reads.
  for (auto *base : {x.data() + guard, w.data() + guard, w.data() + guard + 8}) {
    input = base;
    std::fill(y.host.begin(), y.host.end(), poison);
    y.upload();
    for (std::size_t i = 0; i < m; i += tile)
      block.run(ctx, bind(i, tile));
    checked(cudaStreamSynchronize(nullptr));
    checked(cudaMemcpy(y.host.data() + guard, y.data() + guard, m * n * sizeof(Word),
                       cudaMemcpyDeviceToHost));
    y.verify("reference overwrote guard");
    checked(cudaMemset(y.data() + guard, 0xff, m * n * sizeof(Word)));
    full.run(ctx, bind(0, m));
    checked(cudaStreamSynchronize(nullptr));
    x.verify("projection input changed");
    w.verify("projection weight changed");
    y.verify("projection differs from 64-row reduction or overwrote guard");
  }
  std::cout << m << "x" << n << (transposed ? " TN" : " NN") << " mixed-exponent order passed\n";
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "usage: hygon_gemm_vision_mlp ORDINAL");
  const int ordinal = std::stoi(argv[1]);
  checked(cudaSetDevice(ordinal));
  const Device device(Device::Type::kHygon, ordinal);
  Matrix x(4096 * 4304), w(4096 * 4304), y(4096 * 4304);
  for (Shape s : {Shape{4096, 1152, 4304, false, true}, Shape{4096, 4304, 1152, false, false},
                  Shape{1152, 4304, 4096, true, false}, Shape{4304, 1152, 4096, true, false},
                  Shape{4095, 1152, 4304, false, true}, Shape{4096, 1152, 4304, false, true}})
    exercise(device, s, x, w, y);
  for (std::size_t rows : {4096, 4095, 4096})
    exercise(device, {rows, 4304, 1152, false, true}, x, w, y);
  check_projection_order(device, x, w, y, 4096, 4304, true);
  for (bool transposed : {true, false}) {
    for (std::size_t rows : {4096, 4095, 2048, 1024})
      exercise(device, {rows, 1152, 1152, false, transposed}, x, w, y);
    for (std::size_t rows : {4096, 2048, 1024})
      check_projection_order(device, x, w, y, rows, 1152, transposed);
  }
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}

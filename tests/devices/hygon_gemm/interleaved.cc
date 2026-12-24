#include <infini/ops/contracts/gemm.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BF16 = infini::rt::BFloat16;

auto allocate(std::size_t count) {
  void *p = nullptr;
  checked(cudaMalloc(&p, count * sizeof(BF16)));
  return std::unique_ptr<void, decltype(&cudaFree)>(p, cudaFree);
}

// Small integral operands make every dot product exact before BF16 rounding.
struct Sample {
  std::size_t m, k, n;
  std::vector<BF16> x, w, expected;

  Sample(std::size_t m, std::size_t k, std::size_t n, unsigned seed, bool tn)
      : m(m), k(k), n(n), x(m * k), w(n * k), expected(m * n) {
    std::mt19937 rng(seed);
    auto generate = [&rng](std::vector<BF16> &dst) {
      std::vector<int> values(dst.size());
      for (auto &v : values)
        v = static_cast<int>(rng() % 3) - 1;
      std::transform(values.begin(), values.end(), dst.begin(), BF16::FromFloat);
      return values;
    };
    auto a = generate(x), b = generate(w);
    if (!tn) {
      // Keep the reference rows contiguous even when BLAS consumes columns.
      for (std::size_t j = 0; j < n; ++j)
        for (std::size_t t = 0; t < k; ++t)
          w[t * n + j] = BF16::FromFloat(b[j * k + t]);
    }
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        int dot = 0;
        for (std::size_t t = 0; t < k; ++t)
          dot += a[i * k + t] * b[j * k + t];
        expected[i * n + j] = BF16::FromFloat(dot);
      }
  }
};

void exercise(Device device, std::size_t rows, int rounds, bool tn) {
  constexpr std::size_t width = 3584;
  const Sample samples[] = {
      {rows, tn ? 2048u : 1024u, tn ? 1024u : width, 143, tn},
      {rows, tn ? 1024u : width, tn ? width : 1024u, 144, tn},
      {rows, tn ? 1024u : width, tn ? width : 1024u, 145, tn},
      {rows, tn ? width : 1024u, tn ? 1024u : 2048u, 146, tn}};
  auto x = allocate(rows * width), w = allocate(1024 * width), y = allocate(rows * width);
  std::vector<BF16> result(rows * width);
  Stream stream;
  Context ctx(device);
  ctx.stream = stream.handle;
  functional::GemmAttrs attrs;
  attrs.trans_b = tn ? 1 : 0;
  for (int round = 0; round < rounds; ++round) {
    for (const auto &s : samples) {
      const Tensor a(x.get(), {s.m, s.k}, DataType::kBFloat16, device);
      const Tensor b(w.get(), {tn ? s.n : s.k, tn ? s.k : s.n}, DataType::kBFloat16, device);
      const Tensor out(y.get(), {s.m, s.n}, DataType::kBFloat16, device);
      auto plan = functional::prepare_gemm(ctx, a, b, out, attrs);
      checked(cudaMemcpyAsync(x.get(), s.x.data(), s.x.size() * sizeof(BF16),
                              cudaMemcpyHostToDevice, stream.handle));
      checked(cudaMemcpyAsync(w.get(), s.w.data(), s.w.size() * sizeof(BF16),
                              cudaMemcpyHostToDevice, stream.handle));
      const auto bytes = s.expected.size() * sizeof(BF16);
      // Check the first submission after each switch as well as steady reuse.
      for (int repeat = 0; repeat < 7; ++repeat) {
        // A stale or partially written result cannot match the previous iteration.
        checked(cudaMemsetAsync(y.get(), 0xff, bytes, stream.handle));
        plan.run(ctx, {a, b, out});
        checked(cudaMemcpyAsync(result.data(), y.get(), bytes, cudaMemcpyDeviceToHost, stream.handle));
        checked(cudaStreamSynchronize(stream.handle));
        for (std::size_t i = 0; i < s.expected.size(); ++i) {
          if (result[i].ToFloat() != s.expected[i].ToFloat()) {
            std::cerr << "round=" << round << " repeat=" << repeat << " m=" << s.m
                      << " k=" << s.k << " n=" << s.n << " index=" << i
                      << " expected=" << s.expected[i].ToFloat() << " actual=" << result[i].ToFloat() << '\n';
            throw std::runtime_error("interleaved BF16 GEMM mismatch");
          }
        }
      }
    }
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 4 || argc == 5, "usage: hygon_gemm_interleave ORDINAL ROWS ROUNDS [TN|NN]");
    const std::string layout = argc == 5 ? argv[4] : "TN";
    require(layout == "TN" || layout == "NN", "expected TN or NN");
    const auto ordinal = std::stoi(argv[1]), rows = std::stoi(argv[2]), rounds = std::stoi(argv[3]);
    require(ordinal >= 0 && rows > 0 && rows <= 1024 && rounds > 0, "invalid probe dimensions");
    checked(cudaSetDevice(ordinal));
    exercise(Device(Device::Type::kHygon, ordinal), rows, rounds, layout == "TN");
    std::cout << "checked " << 28LL * rounds << " BF16 " << layout << " GEMM submissions\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

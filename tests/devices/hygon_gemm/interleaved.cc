#include <infini/ops/contracts/gemm.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cmath>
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

// Reuse the same buffers as the exact probe. For each shape, first run the
// permissible policy, then explicitly forbid split-K, then test the default.
// Compare all three to the same sequential FP32 dot products of BF16 values.
void mixed(Context &ctx, Stream &stream, const Tensor &a, const Tensor &b, const Tensor &out,
           void *x, void *w, void *y, const Sample &s, bool tn, int round,
           const functional::GemmAttrs &attrs, bool use_blas) {
  const int kind = (round / 2) % 3;
  std::mt19937 rng(143 + kind);
  std::normal_distribution<float> dist;
  auto generate = [&](std::size_t size, bool negative_pair) {
    std::vector<BF16> data(size);
    for (std::size_t i = 0; i < size; ++i) {
      auto v = dist(rng);
      if (kind == 1)
        v = std::ldexp(v, int(rng() % 11) - 5);
      // Leave two terms per row uncancelled. This makes large accidental
      // residuals visible while keeping the relative norm well defined.
      if (kind == 2 && i % 2 && i % s.k != s.k - 1)
        v = (negative_pair ? -1.f : 1.f) * data[i - 1].ToFloat();
      data[i] = BF16::FromFloat(v);
    }
    return data;
  };
  auto lhs = generate(s.x.size(), false);
  auto rhs = generate(s.w.size(), true);
  std::vector<float> reference(s.expected.size());
  for (std::size_t i = 0; i < s.m; ++i)
    for (std::size_t j = 0; j < s.n; ++j) {
      float sum = 0;
      for (std::size_t t = 0; t < s.k; ++t)
        sum += lhs[i * s.k + t].ToFloat() * rhs[j * s.k + t].ToFloat();
      reference[i * s.n + j] = sum;
    }
  if (!tn) {
    auto packed = rhs;
    for (std::size_t j = 0; j < s.n; ++j)
      for (std::size_t t = 0; t < s.k; ++t)
        packed[t * s.n + j] = rhs[j * s.k + t];
    rhs.swap(packed);
  }
  checked(cudaMemcpyAsync(x, lhs.data(), lhs.size() * sizeof(BF16),
                          cudaMemcpyHostToDevice, stream.handle));
  checked(cudaMemcpyAsync(w, rhs.data(), rhs.size() * sizeof(BF16),
                          cudaMemcpyHostToDevice, stream.handle));
  std::vector<BF16> result(reference.size()), permissive;
  const auto bytes = result.size() * sizeof(BF16);
  for (int policy = 0; policy < 3; ++policy) {
    auto choice = attrs;
    if (policy == 1)
      choice.allow_split_k = false;
    if (policy == 2)
      choice.allow_reduced_precision_reduction = false;
    auto plan = functional::prepare_gemm(ctx, a, b, out, choice);
    const bool dtk = std::string(plan.provider_id()).find("pilot.hygon.gemm.0:") == 0;
    require(dtk == (policy == 0 ? use_blas : policy == 2), "unexpected mixed projection dispatch");
    require(plan.workspace_size_in_bytes() == 0, "unexpected mixed GEMM workspace");
    checked(cudaMemsetAsync(y, 0xff, bytes, stream.handle));
    plan.run(ctx, {a, b, out});
    checked(cudaMemcpyAsync(result.data(), y, bytes, cudaMemcpyDeviceToHost, stream.handle));
    checked(cudaStreamSynchronize(stream.handle));
    if (policy == 0)
      permissive = result;
    double sum = 0, norm = 0;
    std::size_t changed = 0;
    std::vector<float> errors;
    for (std::size_t i = 0; i < result.size(); ++i) {
      const auto value = result[i].ToFloat();
      require(std::isfinite(value), "non-finite BF16 result");
      changed += value != permissive[i].ToFloat();
      const double ref = reference[i], diff = value - ref;
      errors.push_back(float(std::abs(diff)));
      sum += diff * diff;
      norm += ref * ref;
    }
    std::sort(errors.begin(), errors.end());
    const auto rel = std::sqrt(sum / norm);
    std::cout << "mixed " << round << ' ' << s.m << ' ' << s.k << ' ' << s.n << ' '
              << policy << ' ' << dtk << ' ' << changed << ' ' << rel << ' '
              << errors[errors.size() * 99 / 100] << ' ' << errors.back() << '\n';
    require(rel < 0.005, "relative BF16 error exceeded 0.005");
  }
}

void exercise(Device device, std::size_t rows, int rounds, bool tn, bool projection, bool stress, bool narrow) {
  constexpr std::size_t width = 3584;
  std::vector<Sample> samples;
  if (projection) {
    samples.emplace_back(rows, 3584, 8, 143, tn);
    samples.emplace_back(rows, 1024, 16, 144, tn);
    samples.emplace_back(rows, 1024, 8, 145, tn);
    samples.emplace_back(rows, 1024, 12, 146, tn);
  } else {
    samples.emplace_back(rows, tn ? 2048u : 1024u, tn ? 1024u : width, 143, tn);
    samples.emplace_back(rows, tn ? 1024u : width, tn ? width : 1024u, 144, tn);
    samples.emplace_back(rows, tn ? 1024u : width, tn ? width : 1024u, 145, tn);
    samples.emplace_back(rows, tn ? width : 1024u, tn ? 1024u : 2048u, 146, tn);
  }
  auto x = allocate(rows * width), w = allocate(1024 * width), y = allocate(rows * width);
  std::vector<BF16> result(rows * width);
  Stream stream;
  Context ctx(device);
  ctx.stream = stream.handle;
  functional::GemmAttrs attrs;
  for (int round = 0; round < rounds; ++round) {
    for (const auto &s : samples) {
      const Tensor a(x.get(), {s.m, s.k}, DataType::kBFloat16, device);
      const bool view = projection && tn && (round % 2 == 0);
      attrs.trans_b = tn && !view ? 1 : 0;
      attrs.allow_reduced_precision_reduction = projection;
      const auto b = view
          ? Tensor(w.get(), {s.k, s.n}, DataType::kBFloat16, device, {1, Tensor::Stride(s.k)})
          : Tensor(w.get(), {tn ? s.n : s.k, tn ? s.k : s.n}, DataType::kBFloat16, device);
      const Tensor out(y.get(), {s.m, s.n}, DataType::kBFloat16, device);
      auto plan = functional::prepare_gemm(ctx, a, b, out, attrs);
      require(plan.workspace_size_in_bytes() == 0, "unexpected GEMM workspace");
      if (projection) {
        const bool projection_layout = (s.k == 1024 && s.n == 8) ||
            (tn && ((s.k == 3584 && s.n == 8) || (s.k == 1024 && s.n == 16)));
        const bool use_blas = narrow && rows >= 64 && rows <= 256 && projection_layout;
        const bool blas = std::string(plan.provider_id()).find("pilot.hygon.gemm.0:") == 0;
        require(blas == use_blas, "unexpected projection dispatch");
        if (stress) {
          mixed(ctx, stream, a, b, out, x.get(), w.get(), y.get(), s, tn, round, attrs, use_blas);
          continue;
        }
        auto strict = attrs;
        strict.alpha = 0.5f;
        auto scaled = functional::prepare_gemm(ctx, a, b, out, strict);
        require(std::string(scaled.provider_id()).find("pilot.hygon.gemm.0:") != 0,
                "scaled projection unexpectedly selected DTK");
        strict = attrs;
        strict.allow_split_k = false;
        auto unsplit = functional::prepare_gemm(ctx, a, b, out, strict);
        require(std::string(unsplit.provider_id()).find("pilot.hygon.gemm.0:") != 0,
                "DTK must not relax a split-K prohibition");
      }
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
    require(argc >= 4 && argc <= 7, "usage: hygon_gemm_interleave ORDINAL ROWS ROUNDS [TN|NN] [projection|mixed [narrow]]");
    const std::string layout = argc >= 5 ? argv[4] : "TN";
    const bool narrow = argc == 7;
    require(!narrow || std::string(argv[6]) == "narrow", "expected narrow");
    const bool stress = argc >= 6 && std::string(argv[5]) == "mixed";
    require(argc < 6 || stress || std::string(argv[5]) == "projection", "expected projection or mixed");
    require(layout == "TN" || layout == "NN", "expected TN or NN");
    const auto ordinal = std::stoi(argv[1]), rows = std::stoi(argv[2]), rounds = std::stoi(argv[3]);
    require(ordinal >= 0 && rows > 0 && rows <= (argc >= 6 ? 512 : 1024) && rounds > 0, "invalid probe dimensions");
    checked(cudaSetDevice(ordinal));
    exercise(Device(Device::Type::kHygon, ordinal), rows, rounds, layout == "TN", argc >= 6, stress, narrow);
    std::cout << "checked " << (stress ? 12LL : 28LL) * rounds << " BF16 " << layout << " GEMM submissions\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

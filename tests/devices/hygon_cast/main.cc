#include <infini/ops/contracts/cast.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Cast = contracts::Cast;
using BF = std::uint16_t;
using FP = std::uint32_t;

template<class T> auto allocate(std::size_t count) {
  void *p = nullptr;
  checked(cudaMalloc(&p, count * sizeof(T)));
  return std::unique_ptr<T, decltype(&cudaFree)>(static_cast<T *>(p), cudaFree);
}

// All BF16 encodings and all FP32 high halves at six rounding boundaries.
BF sample(BF, FP i) { return BF(i * 40503u + (i >> 16)); }
FP sample(FP, FP i) {
  constexpr FP low[] = {0, 1, 0x7fff, 0x8000, 0x8001, 0xffff};
  return i < 6u * 65536 ? ((i * 40503u) << 16) | low[i >> 16] : i * 2654435761u;
}

FP expected(BF bits) { return FP(bits) << 16; }
BF expected(FP bits) {
  // DTK canonicalizes either sign of NaN on narrowing.
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
  const FP high = bits >> 16, low = bits & 0xffff;
  return BF(high + (low > 0x8000 || (low == 0x8000 && (high & 1))));
}

template<class In, class Out>
void check(const sdk::Registry &registry, const Context &ctx, std::size_t n, bool rebind) {
  constexpr auto from = sizeof(In) == 2 ? DataType::kBFloat16 : DataType::kFloat32;
  constexpr auto to = sizeof(Out) == 2 ? DataType::kBFloat16 : DataType::kFloat32;
  constexpr std::size_t chunk = 1u << 20;
  const std::size_t size = n + 16;
  auto x = allocate<In>(size);
  auto y = allocate<Out>(size);
  std::vector<In> input(std::min(size, chunk));
  std::vector<Out> output(std::min(size, chunk));
  for (std::size_t i = 0; i < size; i += chunk) {
    const auto count = std::min(size - i, chunk);
    for (std::size_t j = 0; j < count; ++j) input[j] = sample(In{}, FP(i + j - 4));
    checked(cudaMemcpy(x.get() + i, input.data(), count * sizeof(In), cudaMemcpyHostToDevice));
  }
  const std::vector<std::size_t> shape = n == (1u << 28)
      ? std::vector<std::size_t>{1, 16, 4096, 4096} : std::vector<std::size_t>{n};
  auto args = [&](int a, int b) {
    return Cast::Args{Tensor(x.get() + a, shape, from, ctx.device),
                      Tensor(y.get() + b, shape, to, ctx.device)};
  };
  auto plan = registry.prepare<Cast>(ctx, args(4, 4), {});
  if (n) require(plan.provider_id() == std::string("pilot.hygon.int_cast.0:") + Cast::hash,
                 "unexpected contiguous Cast provider");
  const auto stream = static_cast<cudaStream_t>(ctx.stream);
  auto run = [&](int a, int b) {
    checked(cudaMemsetAsync(y.get(), 0xa5, size * sizeof(Out), stream));
    plan.run(ctx, args(a, b));
    checked(cudaStreamSynchronize(stream));
    for (std::size_t i = 0; i < size; i += chunk) {
      const auto count = std::min(size - i, chunk);
      checked(cudaMemcpy(output.data(), y.get() + i, count * sizeof(Out), cudaMemcpyDeviceToHost));
      checked(cudaMemcpy(input.data(), x.get() + i, count * sizeof(In), cudaMemcpyDeviceToHost));
      for (std::size_t j = 0; j < count; ++j) {
        const auto k = i + j;
        const auto value = k < std::size_t(b) || k >= n + b
            ? Out(0xa5a5a5a5u) : expected(sample(In{}, FP(k - b + a - 4)));
        if (input[j] != sample(In{}, FP(k - 4)) || output[j] != value)
          throw std::runtime_error("Cast bits or guard mismatch at " + std::to_string(k));
      }
    }
  };
  run(4, 4);
  if (rebind) {
    run(5, 4);
    run(4, 5);
    run(8, 8);
    const Tensor alias(x.get() + 4, shape, to, ctx.device);
    require(!plan.run_if_supported(ctx, {args(4, 4).input, alias}, {}), "accepted different-dtype alias");
  }
  std::cout << "PASS " << (sizeof(In) == 2 ? "up " : "down ") << n
            << " bindings=" << (rebind ? 4 : 1) << '\n';
}
// Exercise the strided DOMAIN separately from dense conversions. Include
// row padding, a partial tile, and a new input address on the second run.
template<class In, class Out>
void planes(const sdk::Registry &registry, const Context &ctx, bool transpose) {
  constexpr auto from = sizeof(In) == 2 ? DataType::kBFloat16 : DataType::kFloat32;
  constexpr auto to = sizeof(Out) == 2 ? DataType::kBFloat16 : DataType::kFloat32;
  constexpr std::size_t rows = 257, cols = 259, pitch = 264, count = cols * pitch + 8;
  std::vector<In> input(count);
  std::vector<Out> output(count);
  for (std::size_t i = 0; i < count; ++i) input[i] = sample(In{}, FP(i));
  auto x = allocate<In>(count);
  auto y = allocate<Out>(count);
  checked(cudaMemcpy(x.get(), input.data(), count * sizeof(In), cudaMemcpyHostToDevice));
  auto args = [&](int offset) {
    return Cast::Args{Tensor(x.get() + offset, {rows, cols}, from, ctx.device, {pitch, 1}),
                      Tensor(y.get() + 4, {rows, cols}, to, ctx.device,
                             {transpose ? 1 : int(pitch), transpose ? int(pitch) : 1})};
  };
  auto plan = registry.prepare<Cast>(ctx, args(4), {});
  for (int offset : {4, 5}) {
    std::vector<Out> reference(count, Out(0xa5a5a5a5u));
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t c = 0; c < cols; ++c)
        reference[4 + (transpose ? c * pitch + r : r * pitch + c)] = expected(input[offset + r * pitch + c]);
    auto stream = static_cast<cudaStream_t>(ctx.stream);
    checked(cudaMemsetAsync(y.get(), 0xa5, count * sizeof(Out), stream));
    plan.run(ctx, args(offset));
    checked(cudaStreamSynchronize(stream));
    checked(cudaMemcpy(output.data(), y.get(), count * sizeof(Out), cudaMemcpyDeviceToHost));
    require(output == reference, "strided Cast conversion or padding mismatch");
  }
}

// Every sixteenth element spans both signs and every FP32 NaN payload,
// including signalling NaNs and the two infinities at payload zero.
FP score_bits(FP i) {
  if (i % 16 == 0) {
    const FP payload = i / 16;
    return 0x7f800000u | (payload & 0x7fffffu) | ((payload >> 23) << 31);
  }
  return sample(FP{}, i);
}

void score(const sdk::Registry &registry, const Context &ctx, bool padded) {
  constexpr int rows = 16 * 4096, cols = 4096, chunk = 128;
  const int xp = cols + (padded ? 1 : 0), yp = cols + (padded ? 3 : 0);
  auto x = allocate<FP>(rows * xp);
  auto y = allocate<BF>(rows * yp);
  std::vector<FP> input(chunk * xp);
  std::vector<BF> output(chunk * yp);
  for (int r = 0; r < rows; r += chunk) {
    for (int i = 0; i < chunk * xp; ++i)
      input[i] = i % xp < cols ? score_bits((r + i / xp) * cols + i % xp) : 0xdeadbeefu;
    checked(cudaMemcpy(x.get() + r * xp, input.data(), input.size() * sizeof(FP), cudaMemcpyHostToDevice));
  }

  const Tensor::Shape shape{1, 16, 4096, 4096};
  const Tensor src(x.get(), shape, DataType::kFloat32, ctx.device, {rows * xp, cols * xp, xp, 1});
  const Tensor dst(y.get(), shape, DataType::kBFloat16, ctx.device, {rows * yp, cols * yp, yp, 1});
  auto plan = registry.prepare<Cast>(ctx, {src, dst}, {});
  const auto id = padded ? std::string("hygon_dtk.hygon.conversion.cast.strided")
                         : std::string("pilot.hygon.int_cast.0:") + Cast::hash;
  require(plan.provider_id() == id, "wrong score Cast provider");
  const Tensor overlap(x.get() + 1, shape, dst.dtype(), ctx.device, dst.strides());
  require(!plan.run_if_supported(ctx, {src, overlap}, {}), "partial score overlap");

  // Rebind the prepared plan to a different non-blocking stream.
  Stream other;
  Context rebound = ctx;
  rebound.stream = other.handle;
  checked(cudaMemsetAsync(y.get(), 0xa5, rows * yp * sizeof(BF), other.handle));
  plan.run(rebound, {src, dst});
  checked(cudaStreamSynchronize(other.handle));
  for (int r = 0; r < rows; r += chunk) {
    checked(cudaMemcpy(input.data(), x.get() + r * xp, input.size() * sizeof(FP), cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(output.data(), y.get() + r * yp, output.size() * sizeof(BF), cudaMemcpyDeviceToHost));
    for (int j = 0; j < chunk; ++j) {
      for (int c = 0; c < cols; ++c) {
        const auto i = (r + j) * cols + c;
        const FP bits = score_bits(i);
        if (input[j * xp + c] != bits || output[j * yp + c] != expected(bits))
          throw std::runtime_error("score Cast bits mismatch at " + std::to_string(i));
      }
      for (int c = cols; c < xp; ++c) require(input[j * xp + c] == 0xdeadbeefu, "score input padding");
      for (int c = cols; c < yp; ++c) require(output[j * yp + c] == 0xa5a5u, "score output padding");
    }
  }
  std::cout << "PASS score Cast pitch=" << xp << "/" << yp << " provider=" << id << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    const bool scores = argc == 3 && std::string(argv[2]) == "score";
    require(argc == 2 || scores || (argc == 3 && std::string(argv[2]) == "routes"),
            "usage: hygon_cast ORDINAL [routes|score]");
    const int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    Stream stream;
    Context ctx{Device(Device::Type::kHygon, ordinal)};
    ctx.stream = stream.handle;
    const auto &r = sdk::global_registry();
    if (scores) {
      score(r, ctx, false);
      score(r, ctx, true);
      check<FP, BF>(r, ctx, 1u << 28, true);
      std::cout << "HYGON_CAST_SCORE_PASS\n";
      return 0;
    }
    if (argc == 3) {
      // Run on default and each opt-in SDK. The score case needs ~1.5 GiB.
      for (bool transpose : {false, true}) {
        planes<FP, BF>(r, ctx, transpose);
        planes<BF, FP>(r, ctx, transpose);
      }
      check<FP, BF>(r, ctx, 1u << 28, true);
      std::cout << "HYGON_CAST_ROUTES_PASS\n";
      return 0;
    }
    for (auto n : {0, 1, 1048575, 1048576, 1048577, 1048578, 1048579,
                   47931676, 46554432, 47909148, 46531904, 57591902, 158924800}) {
      check<FP, BF>(r, ctx, n, n == 1048579);
      check<BF, FP>(r, ctx, n, n == 1048579);
    }
    std::cout << "HYGON_CAST_PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

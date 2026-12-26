#include <infini/ops/contracts/sum.h>
#include "../cuda_eager_fixture.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BF = infini::rt::BFloat16;

template <class T> T encode(float value) {
  if constexpr (std::is_same_v<T, float>) return value;
  else return T::FromFloat(value);
}

template <class T> float decode(T value) {
  if constexpr (std::is_same_v<T, float>) return value;
  else return value.ToFloat();
}

auto allocate(std::size_t bytes) {
  void *ptr = nullptr;
  checked(cudaMalloc(&ptr, bytes));
  return std::unique_ptr<void, decltype(&cudaFree)>(ptr, cudaFree);
}

template <class T>
void check(const Context &ctx, std::size_t heads, std::size_t repeats, std::size_t tokens,
           std::size_t width, bool keep = true, bool padded = false, bool negative = false) {
  const auto dtype = std::is_same_v<T, float> ? DataType::kFloat32 : DataType::kBFloat16;
  const auto inner = tokens * width, pitch = inner + (padded ? 7 : 0);
  const auto guard = encode<T>(-71);
  std::vector<T> values(heads * repeats * pitch + 2, guard);
  std::vector<T> expected(heads * inner + 2, guard);
  // Distinguish left-to-right FP32 addition from a tree and BF16 partial sums.
  const float large = 67108864.f, inf = std::numeric_limits<float>::infinity();
  const float specials[][4] = {
      {large, -large, 1, 0}, {large, 1, -large, 0}, {256, 1, -256, 0},
      {-0.f, -0.f, -0.f, -0.f}, {inf, -inf, 0, 0}, {inf, 1, 0, 0},
      {1, 0.00390625f, 0, 0}, {1, 0.01171875f, 0, 0},
      {std::numeric_limits<float>::quiet_NaN(), 1, 2, 3},
      {0x1p-126f, -0x1p-127f, 0, 0}, {0x1p127f, 0x1p127f, -0x1p127f, 0}};
  constexpr auto special_count = sizeof(specials) / sizeof(specials[0]);
  std::mt19937 rng(143);
  for (std::size_t h = 0; h < heads; ++h) {
    for (std::size_t i = 0; i < inner; ++i) {
      float ordered = 0;
      double exact = 0;
      for (std::size_t j = 0; j < repeats; ++j) {
        float f = (static_cast<int>(rng() % 4097) - 2048) / 1024.f;
        if (i < special_count) f = j < 4 ? specials[i][j] : 0;
        const auto x = encode<T>(f);
        values[1 + (h * repeats + j) * pitch + i] = x;
        ordered += decode(x);
        exact += decode(x);
      }
      if (i >= special_count) require(ordered == exact, "independent reference disagreement");
      expected[1 + h * inner + i] = encode<T>(ordered);
    }
  }
  const auto xb = values.size() * sizeof(T), yb = expected.size() * sizeof(T);
  auto x = allocate(xb), y = allocate(yb);
  const Tensor input(static_cast<T *>(x.get()) + 1, {1, heads, repeats, tokens, width}, dtype,
                     ctx.device, {static_cast<Tensor::Stride>(heads * repeats * pitch),
                                  static_cast<Tensor::Stride>(repeats * pitch),
                                  static_cast<Tensor::Stride>(pitch), static_cast<Tensor::Stride>(width), 1});
  const Tensor output(static_cast<T *>(y.get()) + 1,
                      keep ? Tensor::Shape{1, heads, 1, tokens, width}
                           : Tensor::Shape{1, heads, tokens, width}, dtype, ctx.device);
  auto plan = functional::prepare_sum(ctx, input, output,
                                      {std::vector<std::int64_t>{negative ? -3 : 2}, keep});
  require(plan.provider_id() == std::string("hygon.dtk.sum_axis:") + contracts::Sum::hash,
          "unexpected Sum provider");
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");
  auto stream = static_cast<cudaStream_t>(ctx.stream);
  std::vector<T> actual(expected.size(), guard), after(values.size());
  checked(cudaMemcpyAsync(x.get(), values.data(), xb, cudaMemcpyHostToDevice, stream));
  checked(cudaMemcpyAsync(y.get(), actual.data(), yb, cudaMemcpyHostToDevice, stream));
  plan.run(ctx, {input, output});
  checked(cudaMemcpyAsync(actual.data(), y.get(), yb, cudaMemcpyDeviceToHost, stream));
  checked(cudaMemcpyAsync(after.data(), x.get(), xb, cudaMemcpyDeviceToHost, stream));
  checked(cudaStreamSynchronize(stream));
  require(std::memcmp(after.data(), values.data(), xb) == 0, "Sum modified input");
  std::uint64_t hash = 14695981039346656037ULL;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (std::memcmp(&expected[i], &actual[i], sizeof(T)) &&
        !(std::isnan(decode(expected[i])) && std::isnan(decode(actual[i])))) {
      std::cerr << "index " << i << " expected " << decode(expected[i])
                << " got " << decode(actual[i]) << '\n';
      throw std::runtime_error("Sum mismatch");
    }
    for (std::size_t k = 0; k < sizeof(T); ++k)
      hash = (hash ^ reinterpret_cast<const unsigned char *>(&actual[i])[k]) * 1099511628211ULL;
  }
  std::cout << "CHECK " << (sizeof(T) == 2 ? "bf16" : "fp32") << ' ' << heads << ' '
            << repeats << ' ' << tokens << ' ' << width << ' ' << keep << ' ' << padded
            << ' ' << negative << ' ' << hash << std::endl;
}

template <class T> void suite(const Context &ctx) {
  for (auto t : {316, 324, 327, 330, 360, 362, 407}) check<T>(ctx, 4, 2, t, 256);
  for (auto t : {316, 327, 330, 407}) check<T>(ctx, 4, 4, t, 128);
  for (auto t : {132, 139, 144, 146, 169, 174, 175}) check<T>(ctx, 2, 4, t, 256);
  for (auto t : {127, 128, 512, 513}) check<T>(ctx, 4, 2, t, 256);
  for (auto t : {255, 256, 1024, 1025}) check<T>(ctx, 4, 4, t, 128);
  check<T>(ctx, 4, 2, 316, 256, false, false, true);
  check<T>(ctx, 4, 4, 327, 128, false);
  check<T>(ctx, 2, 4, 146, 256, true, false, true);
  check<T>(ctx, 4, 2, 316, 256, true, true);
  check<T>(ctx, 4, 4, 327, 128, true, true, true);
  check<T>(ctx, 4, 3, 316, 256);
  check<T>(ctx, 3, 2, 316, 256);
  check<T>(ctx, 4, 4, 327, 129);
}

void reject_invalid(const Context &ctx) {
  Buffer a({1, 2, 3, 4}), b({1, 2});
  const auto f = DataType::kFloat32;
  const Tensor x(a.data.get(), {1, 1, 2, 1, 2}, f, ctx.device);
  const Tensor y(b.data.get(), {1, 1, 1, 1, 2}, f, ctx.device);
  const Tensor alias(a.data.get(), {1, 1, 1, 1, 2}, f, ctx.device);
  const auto &r = sdk::global_registry();
  const auto can = [&](const Tensor &out, std::vector<std::int64_t> axes) {
    return r.can_prepare<contracts::Sum>(ctx, {x, out}, {axes, true});
  };
  require(!can(alias, {2}) && !can(y, {2, -3}) && !can(y, {5}) && !can(y, {4}),
          "invalid Sum accepted");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_sum_repeat ORDINAL");
    const int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    Stream stream;
    Context ctx(Device(Device::Type::kHygon, ordinal));
    ctx.stream = stream.handle;
    suite<BF>(ctx);
    suite<float>(ctx);
    reject_invalid(ctx);
    std::cout << "HYGON_REPEAT_SUM_PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

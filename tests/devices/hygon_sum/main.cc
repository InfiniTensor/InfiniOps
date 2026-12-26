#include <infini/ops/contracts/sum.h>
#include "../cuda_eager_fixture.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <iostream>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using BF16 = infini::rt::BFloat16;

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
void check_columns(const Context &ctx, std::size_t rows, std::size_t cols,
                   bool rank_three = false, bool keep = false) {
  constexpr bool half = std::is_same_v<T, infini::rt::Float16>;
  const auto dtype = half ? DataType::kFloat16
                          : std::is_same_v<T, float> ? DataType::kFloat32 : DataType::kBFloat16;
  std::vector<T> values(rows * cols);
  std::mt19937 gen(47);
  for (auto &v : values)
    v = encode<T>(std::uniform_real_distribution<float>(-1, 1)(gen));

  // Distinguish ordered FP32 addition from a tree, reduced-precision partials
  // and an implementation that drops or duplicates the last row.
  const float large = half ? 4096.F : 16777216.F;
  for (std::size_t i = 0; i < rows; ++i) {
    values[i * cols] = encode<T>(i == 0 ? large : i == 1 ? 1.F : i == 2 ? -large : 0.F);
    values[i * cols + 1] = encode<T>(i == 0 ? 256.F : i == 1 ? 1.F : i == 2 ? -256.F : 0.F);
    values[i * cols + 2] = encode<T>(i == rows - 1 ? 7.F : 0.F);
  }
  std::vector<T> expected(cols + 2, encode<T>(-123));
  for (std::size_t j = 0; j < cols; ++j) {
    float sum = 0;
    for (std::size_t i = 0; i < rows; ++i)
      sum += decode(values[i * cols + j]);
    expected[j + 1] = encode<T>(sum);
  }
  const auto in_bytes = values.size() * sizeof(T), out_bytes = expected.size() * sizeof(T);
  auto x = allocate(in_bytes), y = allocate(out_bytes);
  const Tensor input(x.get(), rank_three ? Tensor::Shape{1, rows, cols} : Tensor::Shape{rows, cols},
                     dtype, ctx.device);
  Tensor::Shape shape;
  if (rank_three) shape.push_back(1);
  if (keep) shape.push_back(1);
  shape.push_back(cols);
  const Tensor out(static_cast<T *>(y.get()) + 1, shape, dtype, ctx.device);
  auto plan = functional::prepare_sum(ctx, input, out, {std::vector<std::int64_t>{rank_three ? -2 : 0}, keep});
  const auto provider = half ? "hygon_dtk.hygon.reduction.sum.strided"
                             : std::string("hygon.dtk.sum_axis:") + contracts::Sum::hash;
  require(plan.provider_id() == provider, "unexpected column Sum provider");
  require(plan.workspace_size_in_bytes() == 0, "unexpected Sum workspace");
  auto stream = static_cast<cudaStream_t>(ctx.stream);
  checked(cudaMemcpyAsync(x.get(), values.data(), in_bytes, cudaMemcpyHostToDevice, stream));
  std::vector<T> actual(expected.size(), encode<T>(-123)), after(values.size());
  checked(cudaMemcpyAsync(y.get(), actual.data(), out_bytes, cudaMemcpyHostToDevice, stream));
  plan.run(ctx, {input, out});
  checked(cudaMemcpyAsync(actual.data(), y.get(), out_bytes, cudaMemcpyDeviceToHost, stream));
  checked(cudaMemcpyAsync(after.data(), x.get(), in_bytes, cudaMemcpyDeviceToHost, stream));
  checked(cudaStreamSynchronize(stream));
  require(std::memcmp(after.data(), values.data(), in_bytes) == 0, "Sum modified input");
  require(std::memcmp(actual.data(), expected.data(), out_bytes) == 0, "column Sum or guard mismatch");
  std::cout << (half ? "FP16" : dtype == DataType::kFloat32 ? "FP32" : "BF16") << " " << rows << "x" << cols
            << " ordered column Sum passed\n";
}

template <class T> void exercise(const Context &ctx) {
  check_columns<T>(ctx, 577, 1024);
  check_columns<T>(ctx, 683, 4096, true);
  check_columns<T>(ctx, 716, 4096, true, true);
  check_columns<T>(ctx, 128, 256);
  check_columns<T>(ctx, 159, 257);
  check_columns<T>(ctx, 256, 263);
  check_columns<T>(ctx, 257, 263);
  check_columns<T>(ctx, 4096, 257);
  check_columns<T>(ctx, 128, 8192);
  check_columns<T>(ctx, 127, 256);
  check_columns<T>(ctx, 129, 255);
  check_columns<T>(ctx, 4097, 256);
  check_columns<T>(ctx, 128, 8193);
}

void check_fallbacks(const Context &ctx) {
  Buffer input({1, 2, 3, 99, 4, 5, 6}), output({-37, -37, -37, -37});
  const auto run = [&](const Tensor &x, const Tensor &y, std::int64_t axis, bool keep,
                       const std::vector<float> &expected) {
    output.reset({-37, -37, -37, -37});
    auto plan = functional::prepare_sum(ctx, x, y, {std::vector<std::int64_t>{axis}, keep});
    plan.run(ctx, {x, y});
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    require(output.read() == expected, "fallback Sum mismatch");
    std::cout << "fallback passed " << plan.provider_id() << '\n';
  };
  const auto f = DataType::kFloat32;
  const auto d = ctx.device;
  auto *x = input.data.get(), *y = output.data.get();
  run(Tensor(x, {2, 3}, f, d), Tensor(y, {2}, f, d), -1, false, {6, 108, -37, -37});
  run(Tensor(x, {2, 3}, f, d, {4, 1}), Tensor(y, {3}, f, d), 0, false, {5, 7, 9, -37});
  run(Tensor(x, {1, 1, 2, 3}, f, d, {8, 8, 4, 1}), Tensor(y, {1, 1, 1, 3}, f, d),
      -2, true, {5, 7, 9, -37});
  run(Tensor(x, {2, 3, 1}, f, d), Tensor(y, {2, 1}, f, d), 1, false, {6, 108, -37, -37});
  // Multiple slabs must keep the outer stride even for a large inner extent.
  std::vector<float> data(128 * 256, 1.F), expected(256, 128.F);
  data.resize(2 * 128 * 256, -1.F);
  expected.resize(512, -128.F);
  Buffer slabs(data), sums(std::vector<float>(512, -37.F));
  const Tensor multi(slabs.data.get(), {2, 128, 256}, f, d);
  const Tensor reduced(sums.data.get(), {2, 256}, f, d);
  functional::sum(ctx, multi, reduced, {std::vector<std::int64_t>{1}, false});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  require(sums.read() == expected, "multiple slab Sum mismatch");
  check_columns<infini::rt::Float16>(ctx, 129, 257);
  const Tensor a(x, {2, 3}, f, d), b(y, {3}, f, d);
  const contracts::Sum::Attrs attrs{std::vector<std::int64_t>{0}, false};
  const auto &registry = sdk::global_registry();
  require(!registry.can_prepare<contracts::Sum>(ctx, {a, Tensor(x, {3}, f, d)}, attrs),
          "overlapping Sum storage accepted");
  require(!registry.can_prepare<contracts::Sum>(ctx, {a, b}, {std::vector<std::int64_t>{0, -2}, false}),
          "duplicate Sum axes accepted");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_sum_conformance ORDINAL");
    const int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    Stream stream;
    Context ctx(Device(Device::Type::kHygon, ordinal));
    ctx.stream = stream.handle;
    exercise<float>(ctx);
    exercise<BF16>(ctx);
    check_fallbacks(ctx);
    std::cout << "HYGON_SUM_PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

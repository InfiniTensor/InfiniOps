#include <infini/ops/contracts/sum.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;

// Reuse a small host tile to exercise long rows and partial blocks without
// materializing the entire attention matrix on the host.
void check(const Context &ctx, std::size_t n, std::size_t width, bool keep = true) {
  constexpr std::size_t rows = 257;
  constexpr float guard = -87;
  std::vector<float> tile(rows * width), sums(rows), expected(n + 2, guard);
  std::mt19937 gen(143);
  for (auto &v : tile) v = static_cast<float>(static_cast<int>(gen() % 2049) - 1024) / 4096;
  for (std::size_t i = 0; i < rows; ++i) {
    auto *row = tile.data() + i * width;
    const auto j = width == 256 ? 127 : 255;
    row[j - 1] = 67108864.f;
    row[j] = i % 2 ? -67108864.f : 1.f;
    row[j + 1] = i % 2 ? 1.f : -67108864.f;
    for (std::size_t k = 0; k < width; ++k) sums[i] += row[k];
  }
  void *ptr = nullptr;
  checked(cudaMalloc(&ptr, (n * width + 1) * sizeof(float)));
  std::unique_ptr<void, decltype(&cudaFree)> storage(ptr, cudaFree);
  auto *input = static_cast<float *>(ptr) + 1;
  const auto stream = static_cast<cudaStream_t>(ctx.stream);
  for (std::size_t i = 0; i < n; i += rows) {
    const auto chunk = std::min(rows, n - i);
    checked(cudaMemcpyAsync(input + i * width, tile.data(), chunk * width * sizeof(float),
                            cudaMemcpyHostToDevice, stream));
    std::copy_n(sums.begin(), chunk, expected.begin() + 1 + i);
  }
  Buffer output(std::vector<float>(n + 2, guard));
  const Tensor x(input, {1, n, width}, DataType::kFloat32, ctx.device);
  const Tensor y(static_cast<float *>(output.data.get()) + 1,
                 keep ? Tensor::Shape{1, n, 1} : Tensor::Shape{1, n}, DataType::kFloat32, ctx.device);
  auto plan = functional::prepare_sum(ctx, x, y, {std::vector<std::int64_t>{keep ? 2 : -1}, keep});
  require(plan.provider_id() == std::string("hygon.dtk.sum_axis:") + contracts::Sum::hash,
          "unexpected row provider");
  plan.run(ctx, {x, y});
  checked(cudaStreamSynchronize(stream));
  const auto result = output.read();
  require(!std::memcmp(expected.data(), result.data(), result.size() * sizeof(float)),
          "ordered row result or guard mismatch");
  std::cout << "ORDER " << n << ' ' << width << ' ' << keep << std::endl;
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_sum_rows ORDINAL");
    const int ordinal = std::stoi(argv[1]);
    checked(cudaSetDevice(ordinal));
    Stream stream;
    Context ctx(Device(Device::Type::kHygon, ordinal));
    ctx.stream = stream.handle;
    for (auto n : {255, 256, 305, 316, 319, 407, 512, 513}) check(ctx, n, 2560);
    for (auto n : {1023, 1024, 1025, 4095, 4096, 4097}) check(ctx, n, 256, false);
    for (auto n : {32767, 32768, 32769, 65535, 65536, 65537}) check(ctx, n, 4096);
    std::cout << "HYGON_SUM_ROWS_PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

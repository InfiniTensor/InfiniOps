#include <infini/ops/contracts/copy.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Word = std::uint16_t;
using Size = std::size_t;

// Keep both the payload and the guards in the integer domain, including every
// NaN encoding. Never convert BF16 values to float for comparison.
struct Storage {
  std::unique_ptr<void, decltype(&cudaFree)> buffer{nullptr, cudaFree};
  explicit Storage(Size count) {
    void *p = nullptr;
    checked(cudaMalloc(&p, count * sizeof(Word)));
    buffer.reset(p);
  }
  Word *data() const { return static_cast<Word *>(buffer.get()); }
  void compare(const std::vector<Word> &expected) const {
    std::vector<Word> got(expected.size());
    checked(cudaMemcpy(got.data(), data(), got.size() * sizeof(Word), cudaMemcpyDeviceToHost));
    require(got == expected, "row payload, padding or read-only input changed");
  }
};

void exercise(const Context &ctx, const Context &other, Size width, Size src_pitch, Size dst_pitch,
              DataType dtype = DataType::kBFloat16, Size rows = 8) {
  std::vector<Word> input(rows * src_pitch + 64), expected(rows * dst_pitch + 64);
  Storage src(input.size()), dst(expected.size());
  for (Size i = 0; i < input.size(); ++i)
    input[i] = static_cast<Word>(i * 3559 + (i >> 16) * 71);
  checked(cudaMemcpy(src.data(), input.data(), input.size() * sizeof(Word), cudaMemcpyHostToDevice));
  // Complete default-stream staging before using either non-blocking stream.
  checked(cudaStreamSynchronize(nullptr));
  auto view = [&](Word *p, Size pitch) {
    return Tensor(p, {rows, width}, dtype, ctx.device, {static_cast<long>(pitch), 1});
  };
  const auto x = view(src.data(), src_pitch), y = view(dst.data(), dst_pitch);
  auto plan = functional::prepare_copy(ctx, x, y, {true});
  require(plan.provider_id() == std::string("pilot.hygon.copy.0:") + contracts::Copy::hash &&
              !plan.workspace_size_in_bytes(), "unexpected Copy implementation");

  // Walk from aligned to mutually aligned, incompatible and aligned again.
  // Refill the destination before each execution so stale bindings cannot pass.
  const std::pair<Size, Size> offsets[] = {
      {0, 0}, {1, 1}, {1, 5}, {3, 1}, {4, 0}, {2, 0}, {1, 0}, {0, 1}, {7, 7}, {0, 0}};
  unsigned pass = 0;
  for (auto offset : offsets) {
    const auto from = 16 + offset.first, to = 16 + offset.second;
    const auto &active = pass++ % 2 ? other : ctx;
    const auto stream = static_cast<cudaStream_t>(active.stream);
    checked(cudaMemsetAsync(dst.data(), 0xa5, expected.size() * sizeof(Word), stream));
    plan.run(active, {view(src.data() + from, src_pitch), view(dst.data() + to, dst_pitch)});
    checked(cudaStreamSynchronize(stream));
    std::fill(expected.begin(), expected.end(), Word{0xa5a5});
    for (Size row = 0; row < rows; ++row)
      std::copy_n(input.data() + from + row * src_pitch, width,
                  expected.data() + to + row * dst_pitch);
    dst.compare(expected);
  }
  src.compare(input);
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_copy_bf16_rows pci-bdf (one visible device)");
    int count = 0;
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "expected one visible DCU");
    char bus[64]{};
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    require(std::string(bus) == argv[1], "wrong DCU");
    checked(cudaSetDevice(0));
    Stream first, second;
    Context ctx(Device(Device::Type::kHygon, 0)), other(ctx.device);
    ctx.stream = first.handle;
    other.stream = second.handle;
    constexpr Size w = 65536;
    for (Size tail = 0; tail != 8; ++tail)
      exercise(ctx, other, w + tail, w + 17, w + 9);
    for (Size pad : {0, 1, 2, 4, 8})
      exercise(ctx, other, w, w + 8 + pad, w);
    exercise(ctx, other, w - 1, w + 8, w);
    exercise(ctx, other, w, w + 8, w, DataType::kFloat16);
    exercise(ctx, other, w, w + 8, w, DataType::kBFloat16, 2);
    exercise(ctx, other, 2 * w, 2 * w + 8, 2 * w, DataType::kBFloat16, 2);
    exercise(ctx, other, w, w + 8, w, DataType::kBFloat16, 4);
    std::cout << "HYGON_COPY_BF16_ROWS_PASS pci=" << bus << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

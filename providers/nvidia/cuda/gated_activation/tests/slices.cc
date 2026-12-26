#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>
#include "../../../../../tests/devices/cuda_eager_fixture.h"
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::GatedActivation;
using B = contracts::GatedActivationBackward;
using Word = std::uint16_t;
const Policy forward{"nvidia.cuda.gated_activation.rows"};
const Policy backward{"nvidia.cuda.gated_activation_backward.rows"};

// Independent staged round-to-nearest-even cases. The first input
// distinguishes dgate rounding and the second distinguishes SiLU y.
struct Sample { Word gate, up, dy, result[2][3]; };
constexpr Sample samples[] = {
    {0x3f00, 0x3f84, 0x3f90, {{0x3ea4, 0x3f5b, 0x3eb3}, {0x3eb7, 0x3f80, 0x3ec7}}},
    {0x3f00, 0x3fc0, 0x3f84, {{0x3eee, 0x3f93, 0x3ea4}, {0x3f05, 0x3fac, 0x3eb7}}},
    {0xbf80, 0x3f30, 0x3fe8, {{0xbe3e, 0x3db9, 0xbefa}, {0xbde0, 0xbdd4, 0xbe94}}}};

void check(Context ctx, Context other, int mode, std::size_t rows, std::size_t width) {
  const auto n = rows * width, bytes = (6 * n + 32) * sizeof(Word);
  void *ptr;
  checked(cudaMalloc(&ptr, bytes));
  std::unique_ptr<void, decltype(&cudaFree)> storage(ptr, cudaFree);
  auto view = [&](std::size_t start, int pitch) {
    return Tensor(static_cast<Word *>(ptr) + start, {rows, width}, DataType::kBFloat16,
                  ctx.device, {std::ptrdiff_t(width * pitch), 1});
  };
  auto args = [&](std::size_t off) -> B::Args {
    return {view(off + 2 * n, 1), view(off, 2), view(off + width, 2),
            view(off + 4 * n, 2), view(off + 4 * n + width, 2)};
  };
  auto &reg = sdk::global_registry();
  const auto a = args(8);
  F::Args f{a.gate, a.up, view(8 + 3 * n, 1)};
  require(reg.prepare<F>(ctx, f, {mode}).provider_id() == "nvidia.cuda.gated_activation", "default changed");
  require(reg.prepare<B>(ctx, a, {mode}).provider_id() == "nvidia.cuda.gated_activation_backward", "default changed");
  auto fp = reg.prepare<F>(ctx, f, {mode}, forward);
  auto bp = reg.prepare<B>(ctx, a, {mode}, backward);
  require(fp.provider_id() == forward.provider_id && bp.provider_id() == backward.provider_id, "wrong variant");
  require(!fp.workspace_size_in_bytes() && !bp.workspace_size_in_bytes(), "workspace");
  require(!fp.run_if_supported(other, f, {mode}) && !bp.run_if_supported(other, a, {mode}), "changed stream");
  require(!reg.can_prepare<F>(ctx, {a.gate, a.up, a.gate}, {mode}, forward), "input alias");
  require(!reg.can_prepare<B>(ctx, {a.dy, a.gate, a.up, a.dup, a.dup}, {mode}, backward), "gradient alias");
  for (auto off : {8u, 9u}) {
    std::vector<Word> data(6 * n + 32, 0xdead), got(data);
    for (std::size_t i = 0; i < n; ++i) {
      const auto k = off + i + (i / width) * width;
      const auto &s = samples[(i + off) % 3];
      data[k] = s.gate;
      data[k + width] = s.up;
      data[off + 2 * n + i] = s.dy;
    }
    checked(cudaMemcpy(ptr, data.data(), bytes, cudaMemcpyHostToDevice));
    checked(cudaDeviceSynchronize());
    const auto b = args(off);
    fp.run(ctx, {b.gate, b.up, view(off + 3 * n, 1)});
    bp.run(ctx, b);
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    checked(cudaMemcpy(got.data(), ptr, bytes, cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < n; ++i) {
      const auto k = off + 4 * n + i + (i / width) * width;
      const auto &s = samples[(i + off) % 3].result[mode];
      data[off + 3 * n + i] = s[0];
      data[k] = s[1];
      data[k + width] = s[2];
    }
    require(data == got, "changed input, result or guard");
  }
  std::cout << fp.provider_id() << ' ' << bp.provider_id() << ' ' << mode << ' ' << rows << ' ' << width << " PASS\n";
}
} // namespace

int main() {
  try {
    checked(cudaSetDevice(0));
    Stream s, t;
    Context a{Device(Device::Type::kNvidia, 0)}, b{a.device};
    a.stream = s.handle;
    b.stream = t.handle;
    for (int mode : {0, 1}) {
      for (auto width : {4, 257, 1028, 10240, 12289}) check(a, b, mode, 5, width);
      check(b, a, mode, 65536, 4);
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

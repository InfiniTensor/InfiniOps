#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>
#include "../../../../../tests/devices/cuda_eager_fixture.h"
#include <cstdint>
#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::GatedActivation;
using B = contracts::GatedActivationBackward;
using Word = std::uint16_t;
const std::string aten_gradient = std::string("aten.") + B::key;
const Policy flash{"nvidia.flashinfer.gated_activation"};

void check(Context ctx, int mode, std::size_t width, sdk::Use use, const Policy &gradient) {
  const std::size_t rows = 5, n = rows * width, count = 6 * n + 32, bytes = count * sizeof(Word);
  void *ptr = nullptr;
  checked(cudaMalloc(&ptr, bytes));
  std::unique_ptr<void, decltype(&cudaFree)> storage(ptr, cudaFree);
  auto view = [&](std::size_t off, unsigned pitch) {
    return Tensor(static_cast<Word *>(ptr) + off, {rows, width}, DataType::kBFloat16,
                  ctx.device, {std::ptrdiff_t(pitch * width), 1});
  };
  auto make = [&](std::size_t off) -> F::Args {
    return {view(off, 2), view(off + width, 2), view(off + 2 * n, 1)};
  };
  auto &r = sdk::global_registry();
  const auto a = make(8);
  const auto original = gradient.provider_id == aten_gradient
                            ? std::string("aten.") + F::key : "nvidia.cuda.gated_activation";
  require(r.prepare_for<F>(ctx, a, {mode}, use).provider_id() == original,
          "unexpected default");
  require(!r.can_prepare<F>(ctx, {a.gate, a.up, a.up}, {mode}, flash), "alias");
  auto p = r.prepare_for<F>(ctx, a, {mode}, use, flash);
  require(p.provider_id() == flash.provider_id && !p.workspace_size_in_bytes(), "wrong plan");
  require(!p.run_if_supported(ctx, make(9), {mode}), "offset");
  require(!p.run_if_supported(ctx, {a.gate, a.gate, a.y}, {mode}), "lost adjacency");
  require(!p.run_if_supported(ctx, a, {1 - mode}), "wrong activation");
  B::Args b{view(8 + 3 * n, 1), a.gate, a.up, view(8 + 4 * n, 1), view(8 + 5 * n, 1)};
  auto q = r.prepare_for<B>(ctx, b, {mode}, use, gradient);
  require(q.provider_id() == gradient.provider_id, "wrong backward");
  // Exact BF16 witnesses for intermediate rounding in both directions.
  const Word want[2][2][3] = {
      {{0x3ea4, 0x3f5b, 0x3eb3}, {0x3eee, 0x3f93, 0x3ea4}},
      {{0x3eb7, 0x3f80, 0x3ec7}, {0x3f05, 0x3fac, 0x3eb7}}};
  std::vector<Word> expected(count, 0xdead), got(count);
  for (std::size_t i = 0; i < n; ++i) {
    const auto j = 8 + i + i / width * width;
    expected[j] = 0x3f00;
    expected[j + width] = i % 2 ? 0x3fc0 : 0x3f84;
    expected[8 + 3 * n + i] = i % 2 ? 0x3f84 : 0x3f90;
  }
  checked(cudaMemcpy(ptr, expected.data(), bytes, cudaMemcpyHostToDevice));
  checked(cudaDeviceSynchronize());
  require(p.run_if_supported(ctx, a, {mode}) && q.run_if_supported(ctx, b, {mode}), "mixed pair");
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  checked(cudaMemcpy(got.data(), ptr, bytes, cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < n; ++i) {
    const auto *v = want[mode][i % 2];
    expected[8 + 2 * n + i] = v[0];
    expected[8 + 4 * n + i] = v[1];
    expected[8 + 5 * n + i] = v[2];
  }
  require(got == expected, "output, saved input or guard mismatch");
}
} // namespace

int main(int argc, char **argv) {
  try {
    std::vector<std::string> ids{"nvidia.cuda.gated_activation_backward",
                                 "nvidia.cuda.gated_activation_backward.rows"};
    if (argc == 2 && std::string(argv[1]) == "--aten") ids = {aten_gradient};
    else require(argc == 1, "usage: check_flash_gate [--aten]");
    checked(cudaSetDevice(0));
    Stream stream;
    Context ctx(Device(Device::Type::kNvidia, 0));
    ctx.stream = stream.handle;
    for (auto use : {sdk::Use::Immediate, sdk::Use::Retained, sdk::Use::Cached})
      for (auto mode : {0, 1})
        for (auto width : {8, 72, 12288})
          for (const auto &id : ids)
            check(ctx, mode, width, use, Policy{id});
    std::cout << "FlashInfer staged gate and independent gradients PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

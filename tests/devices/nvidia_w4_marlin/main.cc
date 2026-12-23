#include <infini/ops/build_config.h>
#include <infini/ops/contracts/w4_marlin_gemm.h>
#include <infini/ops/contracts/w4_marlin_parameters.h>
#include <infini/ops/contracts/w4_marlin_repack.h>
#include <infini/ops/testing/tensor_cases.h>

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Gemm = contracts::W4MarlinGemm;
constexpr auto nvidia = Device::Type::kNvidia;

template <class Contract>
void expect_provider(const sdk::Registry &registry, const char *name) {
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto id = std::string("lm.native.nvidia.") + name + ".0:" + Contract::hash;
#else
  const auto id = std::string("nvidia.marlin.") + name;
#endif
  require(registry.provider_ids<Contract>(nvidia) == std::vector<std::string>{id},
          "unexpected NVIDIA Marlin provider");
}

void replay_and_capture_rejection() {
  using testing::nvidia_suite::buffer;
  using testing::nvidia_suite::download;
  constexpr std::size_t m = 2, k = 128, n = 64;
  using Bits = std::vector<std::uint16_t>;
  const auto fp16 = [](float number) { return infini::rt::Float16::FromFloat(number).bits; };
  const auto dtype = DataType::kFloat16, i32 = DataType::kInt32;
  const Device device(nvidia, 0);
  const Bits initial(m * n + 1, fp16(-37));
  auto a = buffer(Bits(m * k, 0));
  auto weight = buffer(std::vector<std::int32_t>(k / 16 * n * 2, 0));
  auto scales = buffer(Bits(n, fp16(1)));
  auto out = buffer(initial);
  auto rebound = buffer(initial);
  Gemm::Args args{Tensor(a.get(), {m, k}, dtype, device), Tensor(weight.get(), {k / 16, n * 2}, i32, device),
                  Tensor(scales.get(), {1, n}, dtype, device), Tensor(out.get(), {m, n}, dtype, device)};
  const Gemm::Attrs attrs{1, -1, true, 1.0f};
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.handle;
  auto plan = functional::prepare_w4_marlin_gemm_args(ctx, args, attrs);
  const auto bytes = plan.workspace_size_in_bytes();
  require(bytes && !plan.capture_safe(), "Marlin workspace or host replay choice changed");
  Buffer workspace{std::vector<float>((bytes + sizeof(float) - 1) / sizeof(float))};
  ctx.workspace = workspace.data.get();
  ctx.workspace_size_in_bytes = workspace.bytes();

  checked(cudaStreamBeginCapture(first.handle, cudaStreamCaptureModeThreadLocal));
  bool rejected = false;
  try {
    plan.run(ctx, args);
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  Graph attempted;
  checked(cudaStreamEndCapture(first.handle, &attempted.graph));
  Bits observed(initial.size());
  download(out.get(), observed);
  require(rejected && observed == initial, "Marlin capture rejection submitted work or modified output");

  Bits expected(initial.size(), 0);
  expected.back() = initial.back();
  plan.run(ctx, args);
  checked(cudaStreamSynchronize(first.handle));
  download(out.get(), observed);
  require(observed == expected, "Marlin host execution produced a different result or overwrite");
  ctx.stream = second.handle;
  args.out.data() = rebound.get();
  plan.run(ctx, args);
  checked(cudaStreamSynchronize(second.handle));
  download(rebound.get(), observed);
  require(observed == expected, "Marlin host replay failed after rebinding stream and output");
  std::cout << "BITS " << std::hex << observed.front() << ' ' << observed.back() << std::dec << '\n';
}
} // namespace

int main() {
  try {
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
    expect_provider<contracts::W4MarlinParameters>(registry, "w4_marlin_parameters");
    expect_provider<contracts::W4MarlinRepack>(registry, "w4_marlin_repack");
    expect_provider<Gemm>(registry, "w4_marlin_gemm");
#include "w4_marlin_parameters.inc"
#include "w4_marlin_repack.inc"
#include "w4_marlin_gemm.inc"
    replay_and_capture_rejection();
    std::cout << "NVIDIA_W4_MARLIN_SHARED_AND_HOST_REPLAY_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

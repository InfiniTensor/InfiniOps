#include <infini/ops/build_config.h>
#include <infini/ops/contracts/moe_fused_dense.h>
#include <infini/ops/testing/tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::MoeFusedDense;
constexpr auto nvidia = Device::Type::kNvidia;

void verify_host_replay() {
  using testing::nvidia_suite::buffer;
  using testing::nvidia_suite::download;
  const Device device(nvidia, 0);
  const auto half = DataType::kFloat16, i32 = DataType::kInt32, f32 = DataType::kFloat32;
  constexpr std::size_t width = 8;
  const auto fp16 = [](float value) { return infini::rt::Float16::FromFloat(value).bits; };
  const auto zero = fp16(0), one = fp16(1), poison = fp16(-37);
  using FP16Bits = std::vector<std::uint16_t>;
  FP16Bits identity(width * width, zero);
  for (std::size_t i = 0; i < width; ++i)
    identity[i * width + i] = one;
  const FP16Bits initial(width + 1, poison);
  auto output = buffer(initial);
  auto hidden = buffer(FP16Bits(width, one));
  auto w13 = buffer(FP16Bits(2 * width * width, zero));
  auto w2 = buffer(identity);
  auto weights = buffer(std::vector<float>{1});
  auto ids = buffer(std::vector<std::int32_t>{0});
  auto sorted = buffer(std::vector<std::int32_t>{0, 1, 1, 1});
  auto experts = buffer(std::vector<std::int32_t>{0});
  auto total = buffer(std::vector<std::int32_t>{4});
  auto bias = buffer(FP16Bits(2 * width, one));
  const Contract::Args args{
      Tensor(output.get(), {1, width}, half, device),
      Tensor(hidden.get(), {1, width}, half, device),
      Tensor(w13.get(), {1, 2 * width, width}, half, device),
      Tensor(w2.get(), {1, width, width}, half, device),
      Tensor(weights.get(), {1, 1}, f32, device),
      Tensor(ids.get(), {1, 1}, i32, device),
      Tensor(sorted.get(), {4}, i32, device),
      Tensor(experts.get(), {1}, i32, device),
      Tensor(total.get(), {1}, i32, device),
      Tensor(bias.get(), {1, 2 * width}, half, device), std::nullopt};
  const Contract::Attrs attrs{4};
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.handle;
  auto plan = functional::prepare_moe_fused_dense_args(ctx, args, attrs);
  const auto bytes = plan.workspace_size_in_bytes();
  require(bytes && !plan.capture_safe(), "MoE workspace or host replay policy changed");
  Buffer workspace(std::vector<float>((bytes + sizeof(float) - 1) / sizeof(float)));

  ctx.workspace = output.get();
  ctx.workspace_size_in_bytes = bytes;
  bool rejected = false;
  try {
    plan.run(ctx, args);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "MoE accepted a workspace that aliases output");
  FP16Bits first_output(initial.size());
  download(output.get(), first_output);
  require(first_output == initial, "MoE alias rejection modified output");

  ctx.workspace = workspace.data.get();
  ctx.workspace_size_in_bytes = workspace.bytes();
  plan.run(ctx, args);
  checked(cudaStreamSynchronize(first.handle));
  download(output.get(), first_output);
  const float expected = 1.f / (1.f + std::exp(-1.f));
  for (std::size_t i = 0; i < width; ++i)
    require(std::abs(infini::rt::Float16{first_output[i]}.ToFloat() - expected) < 0.001f,
            "MoE expert output differs");
  require(first_output.back() == poison, "MoE wrote past its output");

  auto rebound_buffer = buffer(initial);
  auto rebound = args;
  rebound.output.data() = rebound_buffer.get();
  ctx.stream = second.handle;
  plan.run(ctx, rebound);
  checked(cudaStreamSynchronize(second.handle));
  FP16Bits replay(initial.size());
  download(rebound_buffer.get(), replay);
  require(first_output == replay, "MoE stream and address replay differs");

#if INFINIOPS_ENABLE_LM_COMPAT
  using Legacy = MoeFusedDense;
  const auto config = Legacy::DefaultConfig(device.type());
  require(config.implementation_index() == 0, "legacy MoE expert slot changed");
  Handle handle;
  handle.set_stream(second.handle);
  handle.set_workspace(ctx.workspace);
  handle.set_workspace_size_in_bytes(ctx.workspace_size_in_bytes);
  auto legacy = Legacy::Make(config, args.output, args.hidden, args.w13, args.w2, args.weights,
                             args.ids, args.sorted, args.experts, args.total, 4, args.bias1, args.bias2);
  require(!legacy->capture_safe() && legacy->workspace_size_in_bytes() == bytes,
          "legacy MoE workspace or host replay policy changed");
  checked(cudaMemcpy(rebound_buffer.get(), initial.data(), initial.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
  (*legacy)(handle, rebound.output, args.hidden, args.w13, args.w2, args.weights,
            args.ids, args.sorted, args.experts, args.total, 4, args.bias1, args.bias2);
  checked(cudaStreamSynchronize(second.handle));
  download(rebound_buffer.get(), replay);
  require(first_output == replay, "legacy prepared MoE replay differs");
#endif
  std::cout << "BITS";
  for (const auto raw : first_output)
    std::cout << ' ' << std::hex << raw;
  std::cout << std::dec << '\n';
}
} // namespace

int main() {
  try {
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.moe_fused_dense.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cutlass.moe_fused_dense";
#endif
    require(registry.provider_ids<Contract>(nvidia) == std::vector<std::string>{id},
            "unexpected NVIDIA fused MoE dense provider");
#include "cases.inc"
    verify_host_replay();
    std::cout << "NVIDIA_MOE_FUSED_DENSE_SHARED_AND_HOST_REPLAY_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

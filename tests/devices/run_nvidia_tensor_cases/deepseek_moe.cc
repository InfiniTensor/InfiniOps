#include <infini/ops/build_config.h>
#include <infini/ops/contracts/deepseek_moe.h>
#include <infini/ops/testing/tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::DeepseekMoe;
constexpr auto nvidia = Device::Type::kNvidia;

void verify_binding(std::size_t tokens) {
  using testing::nvidia_suite::buffer;
  using testing::nvidia_suite::download;
  using FP16Bits = std::vector<std::uint16_t>;
  const Device device(nvidia, 0);
  const auto half = DataType::kFloat16;
  constexpr std::size_t width = 8;
  const auto fp16 = [](float value) { return infini::rt::Float16::FromFloat(value).bits; };
  const auto one = fp16(1), poison = fp16(-37);
  FP16Bits identity(width * width, 0);
  for (std::size_t i = 0; i < width; ++i)
    identity[i * width + i] = one;
  const FP16Bits initial(tokens * width + 1, poison);
  auto output = buffer(initial);
  auto hidden = buffer(FP16Bits(tokens * width, one));
  auto matrix = buffer(identity);
  auto zero_matrix = buffer(FP16Bits(width * width, 0));
  auto ids = buffer(std::vector<std::int32_t>(tokens, 0));
  auto weights = buffer(std::vector<float>(tokens, 1));
  const Tensor expert(matrix.get(), {width, width}, half, device);
  const Contract::Args args{
      Tensor(output.get(), {tokens, width}, half, device),
      Tensor(hidden.get(), {tokens, width}, half, device),
      Tensor(ids.get(), {tokens, 1}, DataType::kInt32, device),
      Tensor(weights.get(), {tokens, 1}, DataType::kFloat32, device),
      {expert}, {expert}, {expert}};
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.handle;
  auto plan = functional::prepare_deepseek_moe_args(ctx, args);
  const auto bytes = plan.workspace_size_in_bytes();
  require(bytes && !plan.capture_safe(), "routed MoE workspace or host replay policy changed");
  Buffer workspace(std::vector<float>((bytes + sizeof(float) - 1) / sizeof(float)));
  ctx.workspace = workspace.data.get();
  ctx.workspace_size_in_bytes = workspace.bytes();

  plan.run(ctx, args);
  checked(cudaStreamSynchronize(first.handle));
  FP16Bits prior(initial.size());
  download(output.get(), prior);
  const float expected = 1.f / (1.f + std::exp(-1.f));
  require(std::all_of(prior.begin(), prior.end() - 1, [&](auto raw) {
            return std::abs(infini::rt::Float16{raw}.ToFloat() - expected) < 0.001f;
          }) && prior.back() == poison, "routed MoE expert projection or output guard differs");

  auto rebound_output = buffer(initial);
  auto rebound = args;
  rebound.output.data() = rebound_output.get();
  rebound.gate.front().data() = zero_matrix.get();
  ctx.stream = second.handle;
  plan.run(ctx, rebound);
  checked(cudaStreamSynchronize(second.handle));
  FP16Bits replay(initial.size());
  download(rebound_output.get(), replay);
  require(std::all_of(replay.begin(), replay.end() - 1, [](auto raw) { return raw == 0; }) &&
              replay.back() == poison, "routed MoE failed to rebind its expert list or output");

#if INFINIOPS_ENABLE_LM_COMPAT
  using Legacy = DeepseekMoe;
  const auto config = Legacy::DefaultConfig(device.type());
  require(config.implementation_index() == 0, "legacy routed MoE slot changed");
  auto legacy = Legacy::Make(config, args.output, args.hidden, args.ids, args.weights,
                             args.gate, args.up, args.down, width, 1);
  require(!legacy->capture_safe() && legacy->workspace_size_in_bytes() == bytes,
          "legacy routed MoE resource policy changed");
  Handle handle;
  handle.set_stream(second.handle);
  handle.set_workspace(ctx.workspace);
  handle.set_workspace_size_in_bytes(ctx.workspace_size_in_bytes);
  checked(cudaMemcpy(rebound_output.get(), initial.data(), initial.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
  (*legacy)(handle, rebound.output, rebound.hidden, rebound.ids, rebound.weights,
            rebound.gate, rebound.up, rebound.down, width, 1);
  checked(cudaStreamSynchronize(second.handle));
  FP16Bits legacy_output(initial.size());
  download(rebound_output.get(), legacy_output);
  require(legacy_output == replay, "legacy routed MoE differs after rebinding");
#endif
  std::cout << "BITS " << tokens << ' ' << std::hex << prior.front() << ' ' << replay.front()
            << ' ' << replay.back() << std::dec << '\n';
}
} // namespace

int main() {
  try {
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.deepseek_moe.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cublas.deepseek_moe";
#endif
    require(registry.provider_ids<Contract>(nvidia) == std::vector<std::string>{id},
            "unexpected NVIDIA routed MoE provider");
#include "cases.inc"
    for (const auto tokens : {1, 33, 2048, 16385})
      verify_binding(tokens);
    std::cout << "NVIDIA_DEEPSEEK_MOE_SHARED_AND_HOST_REPLAY_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

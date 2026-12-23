#include <infini/ops/build_config.h>
#include <infini/ops/contracts/top_k_top_p_sampling_from_logits.h>
#include <infini/ops/testing/tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::TopKTopPSamplingFromLogits;
constexpr auto nvidia = Device::Type::kNvidia;
using Sample = std::vector<std::int32_t>;

void verify_rng(cudaStream_t stream, bool top_k_first) {
  Buffer logits{{0, 0, 0, 0, 0, 0, 0, 0}};
  const Device host(Device::Type::kCpu, 0);
  const Device device(nvidia, 0);
  std::array<std::int32_t, 2> top_k{4, 4};
  std::array<float, 2> top_p{1, 1};
  const Sample initial{-1, -1, 113};
  auto output = testing::nvidia_suite::buffer(initial);
  Context ctx(device);
  ctx.stream = stream;
  Contract::Args args{
      Tensor(logits.data.get(), {2, 4}, DataType::kFloat32, device),
      Tensor(top_k.data(), {2}, DataType::kInt32, host),
      Tensor(top_p.data(), {2}, DataType::kFloat32, host),
      Tensor(output.get(), {2}, DataType::kInt32, device),
      std::nullopt, 123, 0};
  const Contract::Attrs attrs{top_k_first, true};
  auto plan = functional::prepare_top_k_top_p_sampling_from_logits_args(ctx, args, attrs);
  require(!plan.capture_safe(), "staged sampling must use host replay");
  const auto workspace_bytes = plan.workspace_size_in_bytes();
  require(workspace_bytes > 0, "sampling requires workspace");
  Buffer workspace(std::vector<float>((workspace_bytes + sizeof(float) - 1) / sizeof(float)));
  bool missing_workspace = false;
  try {
    plan.run(ctx, args);
  } catch (const std::invalid_argument &) {
    missing_workspace = true;
  }
  require(missing_workspace, "prepared sampling accepted missing workspace");
  Sample sampled(initial.size());
  testing::nvidia_suite::download(output.get(), sampled);
  require(sampled == initial, "failed sampling wrote to output");
  ctx.workspace = workspace.data.get();
  ctx.workspace_size_in_bytes = workspace.bytes();

#if INFINIOPS_ENABLE_LM_COMPAT
  using Legacy = TopKTopPSamplingFromLogits;
  const auto config = Legacy::DefaultConfig(device.type());
  require(config.implementation_index() == 16, "legacy sampling slot changed");
  Handle handle;
  handle.set_stream(stream);
  handle.set_workspace(ctx.workspace);
  handle.set_workspace_size_in_bytes(ctx.workspace_size_in_bytes);
  const std::string order = top_k_first ? "top_k_first" : "joint";
  auto legacy_output = testing::nvidia_suite::buffer(initial);
  const Tensor legacy_view(legacy_output.get(), {2}, DataType::kInt32, device);
  auto legacy = Legacy::Make(config, args.logits, args.top_k, args.top_p, args.indices,
                             order, true, false, args.seed, args.offset, legacy_view);
  require(!legacy->capture_safe() && legacy->workspace_size_in_bytes() == workspace_bytes,
          "legacy sampling replay or workspace protocol changed");
#endif

  std::set<std::int32_t> draws;
  std::cout << "BITS " << top_k_first;
  for (std::int64_t offset = 0; offset < 12; ++offset) {
    args.offset = offset;
    for (const std::int64_t seed : {123, -321}) {
      args.seed = seed;
      plan.run(ctx, args);
      checked(cudaStreamSynchronize(stream));
      testing::nvidia_suite::download(output.get(), sampled);
      require(sampled[0] >= 0 && sampled[0] < 4 && sampled[1] >= 0 &&
                  sampled[1] < 4 && sampled[2] == initial[2],
              "sampling drew an invalid token or wrote outside its output");
      draws.insert(sampled[0]);
      std::cout << ' ' << sampled[0] << ' ' << sampled[1];
#if INFINIOPS_ENABLE_LM_COMPAT
      if (seed >= 0) {
        Sample old(initial.size());
        (*legacy)(handle, args.logits, args.top_k, args.top_p, args.indices, order,
                  true, false, args.seed, args.offset, legacy_view);
        checked(cudaStreamSynchronize(stream));
        testing::nvidia_suite::download(legacy_output.get(), old);
        require(old == sampled, "legacy slot 16 changed positive-seed sampling");
      }
#endif
    }
  }
  std::cout << '\n';
  require(draws.size() > 1, "sampling fixture failed to exercise live RNG changes");

#if INFINIOPS_ENABLE_LM_COMPAT
  bool overflow = false;
  try {
    Legacy::Call(handle, config, args.logits, args.top_k, args.top_p, args.indices,
                 order, true, false, -321, 0, legacy_view);
  } catch (const std::exception &error) {
    overflow = std::string(error.what()).find("too large to fit in int64_t") != std::string::npos;
  }
  checked(cudaStreamSynchronize(stream));
  require(overflow, "legacy slot 16 changed negative-seed rejection");
#endif
}
} // namespace

int main() {
  try {
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.top_k_top_p_sampling_from_logits.16:") + Contract::hash;
#else
    const std::string id = "nvidia.flashinfer.top_k_top_p_sampling_from_logits";
#endif
    require(registry.provider_ids<Contract>(nvidia) == std::vector<std::string>{id},
            "unexpected NVIDIA sampling provider");
#include "cases.inc"
    Stream stream;
    verify_rng(stream.handle, true);
    verify_rng(stream.handle, false);
    std::cout << "NVIDIA_FLASHINFER_SAMPLING_SHARED_AND_RNG_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

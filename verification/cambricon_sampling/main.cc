#include <infini/ops/build_config.h>
#include <infini/ops/contracts/top_k_top_p_sampling_from_logits.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cambricon_common/device.h"

#include <cstdint>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Contract = contracts::TopKTopPSamplingFromLogits;

template <class Index>
void exercise(const std::string &mode, bool top_k_first, bool device_indices, bool sample_rng) {
  constexpr auto dtype = std::is_same_v<Index, std::int64_t> ? DataType::kInt64 : DataType::kInt32;
  const Device host(Device::Type::kCpu, 0);
  const Device device(Device::Type::kCambricon, 0);
  Queue preparation, execution;
  std::vector<float> logits = sample_rng ? std::vector<float>(8)
      : std::vector<float>{1, 3, -2, 0, 5, 4, 2, 1, 0, 1, 7, -1};
  std::vector<Index> row_indices{2, 0};
  std::vector<std::int32_t> k_values(2, sample_rng ? 4 : 1);
  std::vector<float> p_values{1.F, 1.F};
  std::vector<Index> initial{-7, -7, 113};
  Buffer logits_buffer(logits.size() * sizeof(float)), rows_buffer(2 * sizeof(Index));
  Buffer original(initial.size() * sizeof(Index)), rebound(original.bytes);
  logits_buffer.put(logits);
  rows_buffer.put(row_indices);
  original.put(initial);
  rebound.put(initial);
  std::optional<Tensor> indices;
  if (!sample_rng)
    indices.emplace(device_indices ? rows_buffer.data : row_indices.data(), Tensor::Shape{2}, dtype,
                    device_indices ? device : host);
  Contract::Args args{
      Tensor(logits_buffer.data, {sample_rng ? 2u : 3u, 4}, DataType::kFloat32, device),
      Tensor(k_values.data(), {2}, DataType::kInt32, host),
      Tensor(p_values.data(), {2}, DataType::kFloat32, host),
      Tensor(original.data, {2}, dtype, device), indices, 123, 0};
  const Contract::Attrs attrs{top_k_first, true};
  const auto &registry = sdk::global_registry();
  Context ctx(device);
  ctx.stream = preparation.value;
  const auto id = std::string("pilot.cambricon.top_k_top_p_sampling_from_logits.0:") + Contract::hash;
  require(registry.provider_ids<Contract>(device.type()) == std::vector<std::string>{id},
          "typed sampling provider ID changed");

  const auto active = Tensor(rebound.data, {2}, dtype, device);
  std::set<Index> observed;
  const auto verify = [&] {
    check(cnrtQueueSync(execution.value));
    const auto result = rebound.get<Index>();
    require(result[0] >= 0 && result[0] < 4 && result[1] >= 0 && result[1] < 4 &&
                result[2] == initial[2], "sampling returned invalid index or wrote its guard");
    if (!sample_rng)
      require(result[0] == 2 && result[1] == 1, "sampled from the wrong selected source row");
    observed.insert(result[0]);
    std::cout << "SAMPLE " << result[0] << ' ' << result[1] << ' ' << result[2] << '\n';
  };
  if (mode == "modern") {
    require(!registry.can_prepare<Contract>(ctx, args, {top_k_first, false}),
            "nondeterministic mode became available");
    auto plan = registry.prepare<Contract>(ctx, args, attrs);
    require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
            "modern sampling capture or workspace behavior changed");
    ctx.stream = execution.value;
    Contract::Args live{args.logits, args.top_k, args.top_p, active, args.indices, args.seed, args.offset};
#if !INFINIOPS_ENABLE_LM_COMPAT
    if (device_indices) {
      row_indices[0] = 3;
      rows_buffer.put(row_indices);
      bool rejected = false;
      try {
        plan.run(ctx, live);
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected && rebound.get<Index>() == initial,
              "out-of-range device row was not rejected before writing");
      row_indices[0] = 2;
      rows_buffer.put(row_indices);
    }
#endif
    for (std::int64_t n = 0; n < (sample_rng ? 12 : 1); ++n) {
      live.seed = n % 2 ? -321 : 123;
      live.offset = (std::int64_t{1} << 33) + n;
      plan.run(ctx, live);
      verify();
    }
  } else {
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto config = TopKTopPSamplingFromLogits::DefaultConfig(device.type());
    const std::string order = top_k_first ? "top_k_first" : "joint";
    require(config.implementation_index() == 0 && TopKTopPSamplingFromLogits::CanMake(
        config, args.logits, args.top_k, args.top_p, args.indices, order, true, false,
        args.seed, args.offset, args.out), "legacy sampling slot changed");
    auto plan = TopKTopPSamplingFromLogits::Make(config, args.logits, args.top_k, args.top_p,
        args.indices, order, true, false, args.seed, args.offset, args.out);
    require(!plan->capture_safe() && plan->workspace_size_in_bytes() == 0,
            "legacy sampling capture or workspace behavior changed");
    Handle handle;
    handle.set_stream(execution.value);
    for (std::int64_t n = 0; n < (sample_rng ? 12 : 1); ++n) {
      args.seed = n % 2 ? -321 : 123;
      args.offset = (std::int64_t{1} << 33) + n;
      if (n % 2 == 0)
        (*plan)(handle, args.logits, args.top_k, args.top_p, args.indices, order, true, false,
                args.seed, args.offset, active);
      else
        TopKTopPSamplingFromLogits::Call(handle, config, args.logits, args.top_k, args.top_p,
            args.indices, order, true, false, args.seed, args.offset, active);
      verify();
    }
#else
    throw std::invalid_argument("legacy mode requires the double-interface SDK");
#endif
  }
  require(original.get<Index>() == initial, "obsolete output address was used");
  if (sample_rng)
    require(observed.size() > 1, "fixture did not observe live seed/offset effects");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass modern or legacy mode");
    const std::string mode = argv[1];
    require(mode == "modern" || mode == "legacy", "unsupported mode");
    use_isolated_card();
    infini::rt::set_runtime_device_type(Device::Type::kCambricon);
    exercise<std::int64_t>(mode, false, false, false);
    exercise<std::int32_t>(mode, true, true, false);
    exercise<std::int32_t>(mode, true, false, true);
    exercise<std::int32_t>(mode, false, false, true);
    std::cout << "CAMBRICON_SAMPLING_GUARD_AND_RNG_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

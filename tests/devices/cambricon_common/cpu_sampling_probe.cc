#include <infini/ops.h>
#ifdef CAMBRICON_VERIFY_CPU_SAMPLING_TYPED
#include <infini/ops/contracts/top_k_top_p_sampling_from_logits.h>
#endif

#include <array>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
} // namespace

int main(int argc, char **argv) {
  try {
    const std::string order = argc == 2 ? argv[1] : "top_k_first";
    require(order == "top_k_first" || order == "joint", "unsupported probe mode");
    const Device cpu(Device::Type::kCpu, 0);
    std::array<float, 14> logits{0.f, -1.f, 2.f, 1.5f, -2.f, -51.f, -52.f,
                                 -3.f, 8.f, 4.f, 5.f, 0.f, -53.f, -54.f};
    std::array<std::int64_t, 2> k{2, 1};
    std::array<float, 2> p{1.f, 1.f};
    constexpr std::int32_t guard = -17;
    std::array<std::int32_t, 4> out{guard, guard, guard, guard};
    const Tensor x(logits.data(), {2, 5}, DataType::kFloat32, cpu, {7, 1});
    const Tensor top_k(k.data(), {2}, DataType::kInt64, cpu);
    const Tensor top_p(p.data(), {2}, DataType::kFloat32, cpu);
    const Tensor result(out.data(), {2}, DataType::kInt32, cpu, {2});
    const std::optional<Tensor> no_indices;
    const std::optional<std::int64_t> seed{337};
    const std::optional<std::int64_t> offset{2};
    const auto config = TopKTopPSamplingFromLogits::DefaultConfig(cpu.type());
    require(config.implementation_index() == 0, "CPU sampling default is not slot 0");
    require(TopKTopPSamplingFromLogits::CanMake(
                config, x, top_k, top_p, no_indices, order, true, false, seed, offset, result),
            "CPU slot 0 rejects the model sampling arguments");
    const Handle handle;
    TopKTopPSamplingFromLogits::Call(
        handle, config, x, top_k, top_p, no_indices, order, true, false, seed, offset, result);
    const auto direct = out;
    require((direct[0] == 2 || direct[0] == 3) && direct[2] == 1 &&
                direct[1] == guard && direct[3] == guard,
            "CPU sampling result or output guard violates the fixture");
    out.fill(guard);
    const auto plan = TopKTopPSamplingFromLogits::Make(
        config, x, top_k, top_p, no_indices, order, true, false, seed, offset, result);
    (*plan)(handle, x, top_k, top_p, no_indices, order, true, false, seed, offset, result);
    require(out == direct, "CPU Call and prepared instance produce different samples");
#ifdef CAMBRICON_VERIFY_CPU_SAMPLING_TYPED
    using Contract = contracts::TopKTopPSamplingFromLogits;
    const Context context(cpu);
    Contract::Args args{x, top_k, top_p, result, no_indices, seed, offset};
    const bool top_k_first = order == "top_k_first";
    const Contract::Attrs attrs{top_k_first, true};
    require(bool(sdk::global_registry().can_prepare<Contract>(context, args, attrs)) ==
                top_k_first,
            "typed CPU sampling must expose only the implemented filtering order");
    if (top_k_first) {
      out.fill(guard);
      auto typed = functional::prepare_top_k_top_p_sampling_from_logits_args(
          context, args, attrs);
      typed.call(context, args);
      require(out == direct, "typed CPU plan differs for the same RNG inputs");
      args.seed = 738;
      args.offset = 5;
      out.fill(guard);
      typed.call(context, args);
      const auto rebound = out;
      out.fill(guard);
      TopKTopPSamplingFromLogits::Call(
          handle, config, x, top_k, top_p, no_indices, order, true, false,
          args.seed, args.offset, result);
      require(out == rebound && out[1] == guard && out[3] == guard,
              "typed CPU sampling did not honor live RNG inputs or output strides");
      out = direct;
    }
#endif
    std::cout << "{\"order\":\"" << order << "\",\"indices\":[" << out[0] << "," << out[2]
              << "],\"workspace\":" << plan->workspace_size_in_bytes()
              << ",\"capture_safe\":" << (plan->capture_safe() ? "true" : "false") << "}\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

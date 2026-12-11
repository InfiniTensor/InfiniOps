#include <infini/ops/contracts/recurrent_gated_delta_rule.h>
#include <infini/ops/testing/tensor_cases.h>

#include <algorithm>
#include <iostream>
#include <string_view>

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_assembled_providers(Registry &);
}

namespace {
using namespace infini::ops;
using Contract = contracts::RecurrentGatedDeltaRule;
using testing::nvidia_suite::check;
constexpr char provider_id[] = "external.nvidia.recurrent_gated_delta_rule.triton_aot";

struct Fixture {
  const char *name;
  bool normalize;
  testing::TensorCases tensors;
};
#include "recurrent_cases.h"

Contract::Args bind_args(const std::vector<std::optional<Tensor>> &values) {
  return {*values.at(0), *values.at(1), *values.at(2), *values.at(3),
          *values.at(4), *values.at(5), values.at(6), values.at(7),
          *values.at(8), values.at(9)};
}

struct Execution {
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  Execution() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
  ~Execution() {
    if (executable) cudaGraphExecDestroy(executable);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
  }
  Execution(const Execution &) = delete;
};

void run(const sdk::Registry &registry, const Fixture &fixture, bool graph) {
  testing::run_nvidia_tensor_cases(fixture.tensors, [&](const auto &values) {
    auto args = bind_args(values);
    Execution execution;
    Context context(args.q.device());
    context.stream = execution.stream;
    {
      auto plan = registry.prepare<Contract>(context, args, {fixture.normalize}, Policy{provider_id});
      if (plan.provider_id() != provider_id || !plan.capture_safe())
        throw std::runtime_error("prepared state plan did not select the AOT provider");
      if (graph)
        check(cudaStreamBeginCapture(execution.stream, cudaStreamCaptureModeThreadLocal));
      plan.run(context, args);
      if (graph)
        check(cudaStreamEndCapture(execution.stream, &execution.graph));
    }
    if (graph) {
      std::size_t nodes = 0;
      check(cudaGraphGetNodes(execution.graph, nullptr, &nodes));
      if (nodes != 1)
        throw std::runtime_error("the captured state operation must contain one real kernel");
      check(cudaGraphInstantiate(&execution.executable, execution.graph, nullptr, nullptr, 0));
      check(cudaGraphLaunch(execution.executable, execution.stream));
    }
    check(cudaStreamSynchronize(execution.stream));
  });
}

void verify_metadata(const sdk::Registry &registry, const Fixture &fixture) {
  const Context context(Device(Device::Type::kNvidia, 0));
  std::vector<std::optional<Tensor>> values;
  for (const auto &entry : fixture.tensors) {
    if (entry.present)
      values.emplace_back(std::in_place, nullptr, entry.shape, entry.dtype,
                          context.device, testing::suite_strides(entry.shape, entry.strides));
    else
      values.emplace_back(std::nullopt);
  }
  auto args = bind_args(values);
  const auto supported = registry.can_prepare<Contract>(
      context, args, {fixture.normalize}, Policy{provider_id});
  if (!supported)
    throw std::runtime_error(std::string(fixture.name) + ": " + supported.reason);
}
} // namespace

int main(int argc, char **argv) {
  try {
    const bool metadata = argc == 2 && std::string_view(argv[1]) == "--metadata-only";
    if (argc != 1 && !metadata)
      return 2;
    sdk::Registry registry;
    sdk::register_assembled_providers(registry);
    registry.freeze();
    if (registry.provider_ids<Contract>() != std::vector<std::string>{provider_id})
      throw std::runtime_error("expected one isolated recurrent AOT provider");
    const auto host = sdk::global_registry().provider_ids<Contract>();
    if (std::find(host.begin(), host.end(), provider_id) != host.end())
      throw std::runtime_error("the optional package changed the installed host");
    const auto cases = fixtures();
    if (cases.empty())
      throw std::runtime_error("the installed public state suite has no cases");
    for (const auto &fixture : cases) {
      verify_metadata(registry, fixture);
      if (!metadata) {
        run(registry, fixture, false);
        run(registry, fixture, true);
      }
      std::cout << "PASS " << fixture.name << (metadata ? " metadata" : " eager graph") << '\n';
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

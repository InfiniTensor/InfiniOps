#include <infini/ops/build_config.h>
#include <infini/ops/contracts/topk_sigmoid.h>
#include <infini/ops/contracts/topk_softmax.h>
#include <infini/ops/testing/tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using SoftmaxContract = contracts::TopkSoftmax;
using SigmoidContract = contracts::TopkSigmoid;

struct Bindings {
  explicit Bindings(Device device)
      : indices_storage(testing::nvidia_suite::buffer(initial_indices)),
        tokens_storage(testing::nvidia_suite::buffer(initial_tokens)),
        padding_storage(testing::nvidia_suite::buffer(std::vector<std::uint8_t>{0, 1})),
        input(logits.data.get(), {2, 4}, DataType::kFloat32, device),
        bias(bias_storage.data.get(), {4}, DataType::kFloat32, device),
        padding(padding_storage.get(), {2}, DataType::kBool, device),
        weights(weights_storage.data.get(), {2, 2}, DataType::kFloat32, device),
        indices(indices_storage.get(), {2, 2}, DataType::kInt64, device),
        tokens(tokens_storage.get(), {2, 2}, DataType::kInt32, device) {}

  void set_padding(const std::vector<std::uint8_t> &values) {
    require(values.size() == 2, "invalid Topk fixture padding");
    checked(cudaMemcpy(padding_storage.get(), values.data(), values.size(), cudaMemcpyHostToDevice));
  }

  std::vector<std::int64_t> read_indices() const {
    auto result = initial_indices;
    testing::nvidia_suite::download(indices_storage.get(), result);
    return result;
  }

  std::vector<std::int32_t> read_tokens() const {
    auto result = initial_tokens;
    testing::nvidia_suite::download(tokens_storage.get(), result);
    return result;
  }

  void verify(float weight, const std::vector<std::int64_t> &expected_ids) const {
    require(weights_storage.read() == std::vector<float>{weight, weight, weight, weight, 91} &&
                read_indices() == expected_ids &&
                read_tokens() == std::vector<std::int32_t>{0, 2, 1, 3, 93},
            "MoE top-k changed weights, bias selection, padding, or output guards");
  }

  const std::vector<float> initial_weights{-37, -37, -37, -37, 91};
  const std::vector<std::int64_t> initial_indices{-37, -37, -37, -37, 92};
  const std::vector<std::int32_t> initial_tokens{-37, -37, -37, -37, 93};
  Buffer logits{std::vector<float>(8, 0.F)}, bias_storage{{0, 0, 1, 0}};
  Buffer weights_storage{initial_weights};
  decltype(testing::nvidia_suite::buffer(initial_indices)) indices_storage, tokens_storage, padding_storage;
  Tensor input, bias, padding, weights, indices, tokens;
};

template <class Submit>
void run_rebind(cudaStream_t stream, Bindings &moved, float weight, bool capture, Submit submit) {
  Graph graph;
  if (capture)
    capture_kernel_graph(graph, stream, 1, submit);
  const auto replay = [&](const std::vector<float> &bias, const std::vector<std::uint8_t> &padding,
                          const std::vector<std::int64_t> &expected_ids) {
    moved.bias_storage.reset(bias);
    moved.set_padding(padding);
    if (capture)
      checked(cudaGraphLaunch(graph.executable, stream));
    else
      submit();
    checked(cudaStreamSynchronize(stream));
    moved.verify(weight, expected_ids);
    require(moved.bias_storage.read() == bias, "MoE top-k modified read-only bias");
  };
  replay({0, 0, 1, 0}, {0, 1}, {2, 0, -1, -1, 92});
  replay({0, 1, 0, 1}, {1, 0}, {-1, -1, 1, 3, 92});
}

template <class Contract>
typename Contract::Args arguments(const Bindings &a) {
  return {a.input, a.bias, a.padding, a.weights, a.indices, a.tokens};
}

void verify_routes(const Context &original, const Context &rebound) {
  Bindings first(original.device), moved(rebound.device);
  const auto &registry = sdk::global_registry();
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  auto softmax = registry.prepare<SoftmaxContract>(original, arguments<SoftmaxContract>(first), {true, 0.5F, 2.F});
  auto sigmoid = registry.prepare<SigmoidContract>(original, arguments<SigmoidContract>(first), {true, 3.0});
  require(softmax.capture_safe() && !sigmoid.capture_safe() &&
              !softmax.workspace_size_in_bytes() && !sigmoid.workspace_size_in_bytes(),
          "typed MoE top-k changed capture or workspace policy");
  run_rebind(stream, moved, 0.125F, true, [&] { softmax.run(rebound, arguments<SoftmaxContract>(moved)); });
  run_rebind(stream, moved, 1.5F, false, [&] { sigmoid.run(rebound, arguments<SigmoidContract>(moved)); });

#if INFINIOPS_ENABLE_LM_COMPAT
  TopkSoftmaxConfig soft_config(0.5F, 2.F);
  soft_config.set_implementation_index(0);
  Config sig_config;
  sig_config.set_implementation_index(0);
  const auto &a = first;
  const auto &b = moved;
  require(TopkSoftmax::CanMake(soft_config, a.input, a.bias, a.padding, true, a.weights, a.indices, a.tokens) &&
              TopkSigmoid::CanMake(sig_config, a.input, a.bias, a.padding, true, 3.0, a.weights, a.indices, a.tokens),
          "legacy MoE top-k support changed for pinned slot zero");
  auto old_soft = TopkSoftmax::Make(soft_config, a.input, a.bias, a.padding, true,
                                    a.weights, a.indices, a.tokens);
  auto old_sig = TopkSigmoid::Make(sig_config, a.input, a.bias, a.padding, true, 3.0,
                                   a.weights, a.indices, a.tokens);
  require(old_soft->capture_safe() && !old_sig->capture_safe() &&
              !old_soft->workspace_size_in_bytes() && !old_sig->workspace_size_in_bytes(),
          "legacy MoE top-k changed capture or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  run_rebind(stream, moved, 0.125F, true, [&] {
    (*old_soft)(handle, b.input, b.bias, b.padding, true, b.weights, b.indices, b.tokens);
  });
  run_rebind(stream, moved, 1.5F, false, [&] {
    (*old_sig)(handle, b.input, b.bias, b.padding, true, 3.0, b.weights, b.indices, b.tokens);
  });
  TopkSoftmax::Call(handle, soft_config, b.input, b.bias, b.padding, true, b.weights, b.indices, b.tokens);
  checked(cudaStreamSynchronize(stream));
  moved.verify(0.125F, {-1, -1, 1, 3, 92});
  TopkSigmoid::Call(handle, sig_config, b.input, b.bias, b.padding, true, 3.0, b.weights, b.indices, b.tokens);
  checked(cudaStreamSynchronize(stream));
  moved.verify(1.5F, {-1, -1, 1, 3, 92});
#endif
  require(first.weights_storage.read() == first.initial_weights && first.read_indices() == first.initial_indices &&
              first.read_tokens() == first.initial_tokens,
          "MoE top-k rebind modified original output buffers");
  std::cout << "BITS";
  for (auto value : moved.weights_storage.read()) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec;
  for (auto value : moved.read_indices())
    std::cout << ' ' << value;
  std::cout << '\n';
}

template <class Contract>
void verify_provider(const sdk::Registry &registry, const char *name) {
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto id = std::string("lm.native.nvidia.") + name + ".0:" + Contract::hash;
#else
  const auto id = std::string("nvidia.cuda.") + name;
#endif
  require(registry.provider_ids<Contract>(Device::Type::kNvidia) == std::vector<std::string>{id},
          "unexpected NVIDIA MoE top-k provider");
}
} // namespace

int main() {
  try {
    const auto device = Device(Device::Type::kNvidia, 0);
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
    verify_provider<SoftmaxContract>(registry, "topk_softmax");
    verify_provider<SigmoidContract>(registry, "topk_sigmoid");
#include "topk_softmax_cases.inc"
#include "topk_sigmoid_cases.inc"
    Stream first, second;
    Context original(device), rebound(device);
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_routes(original, rebound);
    std::cout << "NVIDIA_MOE_TOPK_SHARED_AND_REBIND_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

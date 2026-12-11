#include <infini/ops/build_config.h>
#include <infini/ops/contracts/causal_conv1d.h>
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
using Contract = contracts::CausalConv1d;
using Values = std::vector<float>;

template <class Int>
struct Indices {
  const std::vector<Int> initial;
  decltype(testing::nvidia_suite::buffer(initial)) storage;

  explicit Indices(std::vector<Int> values)
      : initial(std::move(values)), storage(testing::nvidia_suite::buffer(initial)) {}

  void write(const std::vector<Int> &values) {
    require(values.size() == initial.size(), "wrong causal convolution index storage size");
    checked(cudaMemcpy(storage.get(), values.data(), values.size() * sizeof(Int), cudaMemcpyHostToDevice));
  }
};

struct Bindings {
  explicit Bindings(Device device)
      : args{Tensor(input.data.get(), {1, 2, 1}, DataType::kFloat32, device),
             Tensor(weight.data.get(), {1, 1, 4}, DataType::kFloat32, device),
             Tensor(pool.data.get(), {2, 1, 3}, DataType::kFloat32, device), std::nullopt,
             Tensor(bounds.storage.get(), {2}, DataType::kInt32, device),
             Tensor(read_slot.storage.get(), {1}, DataType::kInt64, device),
             Tensor(write_slot.storage.get(), {1}, DataType::kInt32, device),
             Tensor(out.data.get(), {1, 2, 1}, DataType::kFloat32, device), std::nullopt} {}

  const Values initial_pool{1, 2, 3, 4, 5, 6, 91}, initial_out{-37, -37, 92};
  Buffer input{{10, 20, 93}}, weight{{1, 0, 0, 1, 94}}, pool{initial_pool}, out{initial_out};
  Indices<std::int32_t> bounds{{0, 2}}, write_slot{{1}};
  Indices<std::int64_t> read_slot{{1}};
  Contract::Args args;
};

template <class Invoke>
void verify_host_replay(cudaStream_t stream, Bindings &moved, Invoke invoke) {
  moved.pool.reset(moved.initial_pool);
  moved.out.reset(moved.initial_out);
  const auto replay = [&](const Values &input, std::int32_t length, std::int64_t read,
                          std::int32_t write, const Values &out, const Values &pool) {
    moved.input.reset(input);
    moved.bounds.write({0, length});
    moved.read_slot.write({read});
    moved.write_slot.write({write});
    invoke();
    checked(cudaStreamSynchronize(stream));
    require(moved.out.read() == out && moved.pool.read() == pool,
            "causal convolution changed its output, state, or guards");
    require(moved.input.read() == input && moved.weight.read() == Values{1, 0, 0, 1, 94},
            "causal convolution modified a read-only data buffer");
  };
  replay({10, 20, 93}, 2, 1, 1, {14, 25, 92}, {1, 2, 3, 6, 10, 20, 91});
  replay({30, 40, 93}, 1, 0, 0, {31, 25, 92}, {2, 3, 30, 6, 10, 20, 91});
  replay({50, 60, 93}, 2, 1, 1, {56, 70, 92}, {2, 3, 30, 20, 50, 60, 91});
  replay({70, 80, 93}, 2, -1, 1, {56, 70, 92}, {2, 3, 30, 20, 50, 60, 91});
}

void verify_rebind(const Context &original, const Context &rebound) {
  Bindings first(original.device), moved(rebound.device);
  const auto &registry = sdk::global_registry();
  auto rejected = first.args;
  rejected.cu_seqlens.emplace(first.bounds.storage.get(), Tensor::Shape{2}, DataType::kInt32,
                              original.device, Tensor::Strides{0});
  require(!registry.can_prepare<Contract>(original, rejected, {}),
          "typed causal convolution accepted noncontiguous boundaries");
  auto plan = registry.prepare<Contract>(original, first.args, {});
  require(!plan.capture_safe() && !plan.workspace_size_in_bytes(),
          "typed causal convolution changed host replay or workspace policy");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_host_replay(stream, moved, [&] { plan.run(rebound, moved.args); });
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto &a = first.args;
  const auto &b = moved.args;
  const auto config = CausalConv1d::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  require(CausalConv1d::CanMake(config, a.input, a.weight, a.conv_state, a.bias, a.cu_seqlens,
                                a.initial_state_indices, a.final_state_indices, a.out, a.final_conv_state) &&
              CausalConv1d::CanMake(slot, a.input, a.weight, a.conv_state, a.bias, a.cu_seqlens,
                                    a.initial_state_indices, a.final_state_indices, a.out, a.final_conv_state),
          "legacy causal convolution changed default or slot-zero support");
  auto legacy = CausalConv1d::Make(slot, a.input, a.weight, a.conv_state, a.bias, a.cu_seqlens,
                                    a.initial_state_indices, a.final_state_indices, a.out, a.final_conv_state);
  require(!legacy->capture_safe() && !legacy->workspace_size_in_bytes(),
          "legacy causal convolution changed host replay or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_host_replay(stream, moved, [&] {
    (*legacy)(handle, b.input, b.weight, b.conv_state, b.bias, b.cu_seqlens, b.initial_state_indices,
              b.final_state_indices, b.out, b.final_conv_state);
  });
  CausalConv1d::Call(handle, config, b.input, b.weight, b.conv_state, b.bias, b.cu_seqlens,
                     b.initial_state_indices, b.final_state_indices, b.out, b.final_conv_state);
  checked(cudaStreamSynchronize(stream));
  require(moved.out.read() == Values{56, 70, 92} && moved.pool.read() == Values{2, 3, 30, 20, 50, 60, 91},
          "legacy causal convolution Call changed the invalid-slot behavior");
#endif
  require(first.out.read() == first.initial_out && first.pool.read() == first.initial_pool,
          "causal convolution wrote to its original binding");
  for (const auto *buffer : {&moved.out, &moved.pool}) {
    std::cout << "BITS";
    for (auto value : buffer->read()) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &value, sizeof(bits));
      std::cout << ' ' << std::hex << bits;
    }
    std::cout << std::dec << '\n';
  }
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.causal_conv1d.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.causal_conv1d";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA causal convolution provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_rebind(original, rebound);
    std::cout << "NVIDIA_CAUSAL_CONV1D_SHARED_AND_HOST_REPLAY_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

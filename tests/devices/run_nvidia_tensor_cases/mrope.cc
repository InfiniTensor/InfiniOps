#include <infini/ops/build_config.h>
#include <infini/ops/contracts/mrope.h>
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
using Contract = contracts::Mrope;

void verify_rebound(const Context &original, const Context &rebound) {
  const std::vector<float> query{1, 2, 97}, key{3, 4, 99}, initial(3, -37.F);
  Buffer q(query), k(key), qo(initial), ko(initial), moved_q(query), moved_k(key);
  Buffer cosine({0}), sine({1});
  auto positions = testing::nvidia_suite::buffer(std::vector<std::int64_t>{99});
  const auto view = [&](const Buffer &buffer) {
    return Tensor(buffer.data.get(), {1, 2}, DataType::kFloat32, original.device);
  };
  const Tensor cos(cosine.data.get(), {1, 1}, DataType::kFloat32, original.device);
  const Tensor sin(sine.data.get(), {1, 1}, DataType::kFloat32, original.device);
  const Tensor p(positions.get(), {1}, DataType::kInt64, original.device);
  const auto src_q = view(q), src_k = view(k), out_q = view(qo), out_k = view(ko);
  const auto u = view(moved_q), v = view(moved_k);
  const Contract::Attrs attrs{2, 2, 1, 0, 0, false};
  auto plan = functional::prepare_mrope(original, src_q, src_k, cos, sin, p, out_q, out_k, attrs);
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "MRoPE changed host replay or workspace eligibility");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  bool rejected = false;
  try {
    plan.run(rebound, {u, v, cos, sin, p, v, u});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected && moved_q.read() == query && moved_k.read() == key,
          "MRoPE cross-aliased outputs modified storage");
  plan.run(rebound, {u, v, cos, sin, p, u, v});
  checked(cudaStreamSynchronize(stream));
  const std::vector<float> query_expected{-2, 1, 97}, key_expected{-4, 3, 99};
  require(moved_q.read() == query_expected && moved_k.read() == key_expected,
          "MRoPE lost exact aliases or invalid-position row zero");

  auto empty = [&](const Buffer &buffer) {
    return Tensor(buffer.data.get(), {0, 2}, DataType::kFloat32, original.device);
  };
  const Tensor no_positions(positions.get(), {0}, DataType::kInt64, original.device);
  functional::mrope(rebound, empty(q), empty(k), cos, sin, no_positions, empty(qo), empty(ko), attrs);
  checked(cudaStreamSynchronize(stream));
  require(qo.read() == initial && ko.read() == initial, "MRoPE with zero tokens wrote storage");
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Mrope::DefaultConfig(original.device.type());
  require(config.implementation_index() == 0 &&
              Mrope::CanMake(config, src_q, src_k, cos, sin, p, 2, 2, 1, 0, 0, false, out_q, out_k),
          "legacy MRoPE changed slot or support");
  auto legacy = Mrope::Make(config, src_q, src_k, cos, sin, p, 2, 2, 1, 0, 0, false, out_q, out_k);
  require(!legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy MRoPE changed host replay or workspace eligibility");
  Handle handle;
  handle.set_stream(rebound.stream);
  moved_q.reset(query);
  moved_k.reset(key);
  (*legacy)(handle, u, v, cos, sin, p, 2, 2, 1, 0, 0, false, u, v);
  checked(cudaStreamSynchronize(stream));
  require(moved_q.read() == query_expected && moved_k.read() == key_expected,
          "legacy MRoPE lost prepared in-place execution");
#endif
  std::cout << "BITS";
  for (const auto &values : {moved_q.read(), moved_k.read()})
    for (float value : values) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &value, sizeof(bits));
      std::cout << ' ' << std::hex << bits;
    }
  std::cout << std::dec << '\n';
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.mrope.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.mrope";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA MRoPE provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_rebound(original, rebound);
    std::cout << "NVIDIA_MROPE_SHARED_AND_REBIND_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

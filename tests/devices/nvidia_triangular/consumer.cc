#include <infini/ops/build_config.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif
#include <infini/ops/contracts/tril.h>
#include <infini/ops/contracts/triu.h>

#include "../cuda_device_fixture.h"
#include "triangular_cases.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
#if !INFINIOPS_ENABLE_LM_COMPAT
using Tril = void;
using Triu = void;
#endif

struct FixtureBuffer : Buffer {
  using Buffer::Buffer;
  void *data() const { return Buffer::data.get(); }
  std::vector<float> download() const { return read(); }
  void upload(const std::vector<float> &values) { reset(values); }
};

template <class LegacyKey, class Contract>
void run_case(const Context &context, const testing::UnaryCase &fixture, std::int64_t diagonal) {
  testing::run_triangular_case<LegacyKey, Contract, FixtureBuffer>(
      context, fixture, diagonal,
      [&] { checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream))); }, true);
}

template <class LegacyKey, class Contract>
void verify_graph(const Context &original, const Context &rebound,
                  const char *name, const std::vector<float> &expected) {
  const std::vector<float> input{-1, 2, 3, 4, 5, 6};
  Buffer first(input), second(input);
  const Tensor x(first.data.get(), {2, 3}, DataType::kFloat32, original.device);
  const Tensor y(second.data.get(), {2, 3}, DataType::kFloat32, rebound.device);
  const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
  const std::string id = std::string("lm.native.nvidia.") + name + ".0:" + Contract::hash;
#else
  const std::string id = std::string("nvidia.cuda.") + name;
#endif
  require(registry.provider_ids<Contract>(original.device.type()) == std::vector<std::string>{id},
          "unexpected NVIDIA triangular provider");
  auto plan = registry.prepare<Contract>(original, {x, x}, {0});
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "typed triangular Plan changed capture or workspace eligibility");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_single_kernel_graph(stream, second, input, expected, [&] { plan.run(rebound, {y, y}); });
#if INFINIOPS_ENABLE_LM_COMPAT
  Config slot;
  slot.set_implementation_index(0);
  require(LegacyKey::CanMake(slot, x, 0, x), "explicit legacy slot zero was rejected");
  auto legacy = LegacyKey::Make(slot, x, 0, x);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy triangular Plan changed capture or workspace eligibility");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_single_kernel_graph(stream, second, input, expected, [&] { (*legacy)(handle, y, 0, y); });
#endif
  require(first.read() == input, "triangular Graph wrote to its original binding");
  std::cout << "BITS " << name;
  for (const auto value : second.read()) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}
} // namespace

int main() {
  try {
    using namespace infini::ops;
    using namespace infini::ops::verification::cuda_fixture;
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    Stream first, second;
    Context context(Device(device, 0)), rebound(Device(device, 0));
    context.stream = first.handle;
    rebound.stream = second.handle;
#include "triu_cases.inc"
#include "tril_cases.inc"
    verify_graph<Triu, contracts::Triu>(context, rebound, "triu", {-1, 2, 3, 0, 5, 6});
    verify_graph<Tril, contracts::Tril>(context, rebound, "tril", {-1, 0, 0, 4, 5, 0});
    std::cout << "NVIDIA_TRIANGULAR_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

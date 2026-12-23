#include <infini/ops/build_config.h>
#include <infini/ops/contracts/fill.h>
#include <infini/ops/testing/output_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::Fill;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void check(mcError_t status) { require(status == mcSuccess, mcGetErrorString(status)); }

struct Stream {
  mcStream_t value{};
  Stream() { check(mcStreamCreateWithFlags(&value, mcStreamNonBlocking)); }
  ~Stream() { mcStreamDestroy(value); }
  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;
};

struct Buffer {
  explicit Buffer(const std::vector<float> &initial) : count(initial.size()) {
    void *ptr = nullptr;
    check(mcMalloc(&ptr, bytes()));
    storage.reset(ptr);
    check(mcMemcpy(ptr, initial.data(), bytes(), mcMemcpyHostToDevice));
  }
  std::size_t bytes() const { return count * sizeof(float); }
  std::vector<float> read() const {
    std::vector<float> result(count);
    check(mcMemcpy(result.data(), storage.get(), bytes(), mcMemcpyDeviceToHost));
    return result;
  }
  std::size_t count;
  std::unique_ptr<void, decltype(&mcFree)> storage{nullptr, mcFree};
};
} // namespace

namespace infini::ops::testing {
template <class Invoke>
void run_metax_fill_case(const OutputCase &fixture, double value, Invoke invoke) {
  Buffer original(fixture.initial), rebound(fixture.initial);
  invoke(fixture, value, original.storage.get(), rebound.storage.get());
  require(original.read() == fixture.initial, "Fill wrote the preparation-only output");
  const auto result = rebound.read();
  require(result.size() == fixture.expected.size() &&
              std::memcmp(result.data(), fixture.expected.data(), rebound.bytes()) == 0,
          "Fill differs from the shared fixture");
  std::cout << "BITS";
  for (const float element : result) {
    std::uint32_t bits;
    std::memcpy(&bits, &element, sizeof(bits));
    std::cout << ' ' << std::hex << bits << std::dec;
  }
  std::cout << '\n';
}
} // namespace infini::ops::testing

extern "C" int metax_fill_main(int argc, char **argv) {
  try {
    require(argc == 3, "pass device index and mode");
    const auto index = std::stoi(argv[1]);
    const std::string mode = argv[2];
    const Device device(Device::Type::kMetax, index);
    infini::rt::set_runtime_device_type(device.type());
    check(mcSetDevice(index));
    Stream preparation, execution;
    Context initial(device), live(device);
    initial.stream = preparation.value;
    live.stream = execution.value;
    const auto &registry = sdk::global_registry();
    const auto id = std::string("pilot.metax.fill.0:") + Contract::hash;
    require(registry.provider_ids<Contract>(device.type()) == std::vector<std::string>{id},
            "Fill typed provider identity changed");
    const auto invoke = [&](const testing::OutputCase &fixture, double value, void *source,
                            void *dest) {
      const auto strides = testing::suite_strides(fixture.shape, fixture.strides);
      const Tensor out(source, fixture.shape, DataType::kFloat32, device, strides);
      const Tensor rebound(dest, fixture.shape, DataType::kFloat32, device, strides);
      if (mode == "modern") {
        auto plan = functional::prepare_fill(initial, out, {value});
        require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
                "original Fill capture/workspace capability changed");
        plan.run(live, {rebound});
      } else {
#if INFINIOPS_ENABLE_LM_COMPAT
        const auto config = Fill::DefaultConfig(device.type());
        require(config.implementation_index() == 0 && Fill::CanMake(config, out, value, out) &&
                    !Fill::CanMake(config, out, out, out), "Fill slot or overload support changed");
        Handle handle;
        handle.set_stream(live.stream);
        if (mode == "legacy-call") {
          Fill::Call(handle, config, rebound, value, rebound);
        } else {
          require(mode == "legacy-plan", "invalid mode");
          auto plan = Fill::Make(config, out, value + 1, out);
          require(!plan->capture_safe() && plan->workspace_size_in_bytes() == 0,
                  "original Fill capture/workspace capability changed");
          (*plan)(handle, rebound, value, rebound);
        }
#else
        throw std::invalid_argument("legacy mode requires a dual SDK");
#endif
      }
      check(mcStreamSynchronize(execution.value));
    };
#include "cases.inc"
    std::cout << "PASS METAX FILL " << mode << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

#ifndef INFINIOPS_METAX_FILL_PYTHON_HOST
int main(int argc, char **argv) { return metax_fill_main(argc, argv); }
#endif

#include <cnrt.h>
#ifndef TEST_FIXED_NATIVE
#ifndef TEST_MODERN_ONLY
#include <infini/ops.h>
#endif
#include <infini/ops/contracts/argmax.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef TEST_FIXED_NATIVE
namespace infini::ops {
void CambriconArgmaxLaunch(cnrtQueue_t, const void *, void *, int32_t,
                          std::size_t, uint32_t);
}
#endif

namespace {
void require(bool condition, const char *reason) {
  if (!condition)
    throw std::runtime_error(reason);
}
void check(cnrtRet_t status) {
  if (status != cnrtSuccess)
    throw std::runtime_error("CNRT status " + std::to_string(status));
}
struct Buffer {
  explicit Buffer(std::size_t bytes) { check(cnrtMalloc(&data, bytes)); }
  Buffer(const Buffer &) = delete;
  ~Buffer() { cnrtFree(data); }
  void *data = nullptr;
};
struct Queue {
  Queue() { check(cnrtQueueCreate(&value)); }
  Queue(const Queue &) = delete;
  ~Queue() {
    cnrtQueueSync(value);
    cnrtQueueDestroy(value);
  }
  cnrtQueue_t value = nullptr;
};
void use_isolated_card() {
  unsigned count = 0;
  check(cnrtGetDeviceCount(&count));
  require(count == 1, "expected an isolated device");
  char pci[64]{};
  check(cnrtDeviceGetPCIBusId(pci, sizeof(pci), 0));
  unsigned domain, bus, slot, function;
  int consumed = 0;
  require(std::sscanf(pci, "%x:%x:%x.%x%n", &domain, &bus, &slot,
                      &function, &consumed) == 4 &&
              consumed == std::string(pci).size() &&
              domain == 0 && bus == 0xf1 && slot == 0 && function == 0,
          "unexpected PCI identity for card 7");
  check(cnrtSetDevice(0));
}
std::int64_t expected_index(const std::vector<float> &values) {
  const auto before = [](float a, float b) {
    return !std::isnan(a) && (std::isnan(b) || a < b);
  };
  return std::max_element(values.begin(), values.end(), before) - values.begin();
}
void verify(const std::vector<float> &values) {
  auto reversed = values;
  std::reverse(reversed.begin(), reversed.end());
  const auto bytes = values.size() * sizeof(float);
  Buffer input(bytes), rebound(bytes), output(3 * sizeof(std::int64_t));
  check(cnrtMemcpy(input.data, const_cast<float *>(values.data()), bytes, cnrtMemcpyHostToDev));
  check(cnrtMemcpy(rebound.data, reversed.data(), bytes, cnrtMemcpyHostToDev));
  auto *index = static_cast<std::int64_t *>(output.data) + 1;
  Queue queue;
  const std::array<std::int64_t, 3> poison{41, -99, 43};
  const auto run = [&](auto &&submit, const std::vector<float> &oracle) {
    auto actual = poison;
    check(cnrtMemcpy(output.data, actual.data(), sizeof(actual), cnrtMemcpyHostToDev));
    submit();
    check(cnrtQueueSync(queue.value));
    check(cnrtMemcpy(actual.data(), output.data, sizeof(actual), cnrtMemcpyDevToHost));
    require(actual == std::array<std::int64_t, 3>{41, expected_index(oracle), 43},
            "Argmax result or output guards differ");
    std::cout << "INDEX " << actual[1] << '\n';
  };

#ifdef TEST_FIXED_NATIVE
  const auto launch = [&](const Buffer &data) {
    infini::ops::CambriconArgmaxLaunch(queue.value, data.data, index,
        static_cast<int32_t>(values.size()), sizeof(float), 0x7f800000U);
    check(cnrtGetLastError());
  };
  run([&] { launch(input); }, values);
  run([&] { launch(rebound); }, reversed);
  run([&] { launch(rebound); }, reversed);
#else
  using namespace infini::ops;
  const Device device(Device::Type::kCambricon, 0);
  const Tensor x(input.data, {values.size()}, DataType::kFloat32, device);
  const Tensor x2(rebound.data, {values.size()}, DataType::kFloat32, device);
  const Tensor out(index, {}, DataType::kInt64, device);
  const Tensor bf16(input.data, {values.size()}, DataType::kBFloat16, device);
#ifndef TEST_MODERN_ONLY
  const auto config = Argmax::DefaultConfig(device.type());
  const std::optional<int64_t> flatten;
  require(Argmax::active_implementation_indices(device.type()) == std::vector<std::size_t>{0},
          "expected frozen legacy slot 0");
  require(Argmax::CanMake(config, x, flatten, false, out) &&
              !Argmax::CanMake(config, x, std::optional<int64_t>{0}, false, out) &&
              !Argmax::CanMake(config, bf16, flatten, false, out),
          "unexpected legacy support domain");
  Handle handle;
  handle.set_stream(queue.value);
  auto legacy = Argmax::Make(config, x, flatten, false, out);
  require(!legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy preparation metadata differs");
#endif
  Context context(device);
  context.stream = queue.value;
  using Contract = contracts::Argmax;
  const Tensor alias(input.data, {}, DataType::kInt64, device);
  const auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Contract>(context, {x, out}, {0, false}, {}) &&
              !registry.can_prepare<Contract>(context, {bf16, out}, {}, {}) &&
              !registry.can_prepare<Contract>(context, {x, alias}, {}, {}),
          "unexpected modern support domain");
  auto modern = functional::prepare_argmax_args(context, Contract::Args{x, out}, {});
  require(!modern.capture_safe() && modern.workspace_size_in_bytes() == 0 &&
              modern.provider_id().rfind("pilot.cambricon.argmax.0:", 0) == 0,
          "modern preparation metadata differs");
#ifdef TEST_MODERN_ONLY
  run([&] { functional::argmax(context, x, out); }, values);
  run([&] { modern.run(context, {x2, out}); }, reversed);
#else
  run([&] { Argmax::Call(handle, config, x, flatten, false, out); }, values);
  run([&] { (*legacy)(handle, x2, flatten, false, out); }, reversed);
#endif
  run([&] { modern.run(context, {x2, out}); }, reversed);
#endif
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc > 1, "supply FP32 input values");
    std::vector<float> values;
    for (int i = 1; i < argc; ++i)
      values.push_back(std::stof(argv[i]));
    use_isolated_card();
    verify(values);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

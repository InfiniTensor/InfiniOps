#pragma once

#include "cuda_device_fixture.h"
#include <infini/ops/build_config.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include <cstdint>
#include <iostream>
#include <string>

namespace infini::ops::verification::cuda_fixture {

// One generated suite per executable. Exercise both explicit and default
// dispatch before running the operator-specific checks on fresh streams.
static void run_shared_cases(const sdk::Registry &registry) {
#include "cases.inc"
}

template <class Contract, class Verify>
int run_component([[maybe_unused]] const char *modern, [[maybe_unused]] const char *legacy,
                  const char *failure, Verify verify) {
  try {
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string(legacy) + Contract::hash;
#else
    const std::string id = modern;
#endif
    require(registry.provider_ids<Contract>(Device::Type::kNvidia) == std::vector<std::string>{id},
            failure);
    verify(registry);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

struct RebindFixture {
  Stream first, second;
  Context original{Device(Device::Type::kNvidia, 0)}, rebound{Device(Device::Type::kNvidia, 0)};

  RebindFixture() {
    original.stream = first.handle;
    rebound.stream = second.handle;
  }
};

template <class Contract, class Verify>
int run_rebind_component(const char *modern, const char *legacy, const char *failure,
                         const char *success, Verify verify) {
  return run_component<Contract>(modern, legacy, failure, [&](const sdk::Registry &registry) {
    run_shared_cases(registry);
    RebindFixture streams;
    verify(streams.original, streams.rebound);
    std::cout << success << '\n';
  });
}

inline void report_bits(const std::vector<float> &values, const char *prefix = "BITS") {
  std::cout << prefix;
  for (float value : values) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}

} // namespace infini::ops::verification::cuda_fixture

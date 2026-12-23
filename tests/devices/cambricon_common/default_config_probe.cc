#include "device.h"
#include <infini/ops.h>

#include <ctime>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;

constexpr std::uint64_t calls = 100000;
constexpr int rounds = 31;

std::uint64_t thread_ns() {
  timespec time{};
  require(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time) == 0, "clock_gettime failed");
  return 1000000000ULL * time.tv_sec + time.tv_nsec;
}

template <typename Op>
void run(const char *label) {
  const auto requested = Device::Type::kCambricon;
  const auto expected = Op::DefaultConfig(requested).implementation_index();
  for (int round = -2; round < rounds; ++round) {
    const auto start = thread_ns();
    std::size_t checksum = 0;
    for (std::uint64_t i = 0; i < calls; ++i) {
      auto device = requested;
      // The LM device is known at runtime. Retain dispatch on the fixed SDK
      // even when its public header inlines selection into the consumer.
      asm volatile("" : "+r"(device));
      const auto config = Op::DefaultConfig(device);
      checksum += config.implementation_index();
    }
    const auto elapsed = thread_ns() - start;
    require(checksum == calls * expected, "DefaultConfig changed implementation index");
    if (round >= 0)
      std::cout << "{\"layout\":\"" << label
                << "\",\"round\":" << round << ",\"calls\":" << calls
                << ",\"cpu_ns\":" << elapsed << ",\"slot\":" << expected << "}\n";
  }
}
} // namespace

int main() {
  try {
    run<Copy>("copy");
    run<Gemm>("gemm");
    run<FusedAddRmsNorm>("fused_rms");
    run<RmsNorm>("rms");
    run<RotaryEmbedding>("rotary");
    run<Embedding>("embedding");
    run<SiluAndMul>("silu_and_mul");
    run<Argmax>("argmax");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

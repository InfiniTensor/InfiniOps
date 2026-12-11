#include "device.h"
#include <infini/ops.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <ctime>
#include <iostream>
#include <memory>

namespace {
using namespace infini::ops;
using namespace cambricon_test;

constexpr std::size_t depth = 256;
constexpr int calls = 32;
constexpr int rounds = 31;

std::uint64_t now(clockid_t clock) {
  timespec time{};
  require(clock_gettime(clock, &time) == 0, "clock_gettime failed");
  return static_cast<std::uint64_t>(time.tv_sec) * 1000000000 + time.tv_nsec;
}

struct Problem {
  Problem(Device device, const GemmConfig &config, std::size_t rows,
          std::size_t columns)
      : input{rows * depth * sizeof(float)},
        weight{depth * columns * sizeof(float)},
        output{rows * columns * sizeof(float)},
        a(input.data, {rows, depth}, DataType::kFloat32, device),
        b(weight.data, {depth, columns}, DataType::kFloat32, device),
        out(output.data, {rows, columns}, DataType::kFloat32, device) {
    std::vector<float> values(a.numel(), 0.125f);
    input.put(values);
    values.assign(b.numel(), 0.25f);
    weight.put(values);
    require(Gemm::CanMake(config, a, b, out), "GEMM configuration unavailable");
    plan = Gemm::Make(config, a, b, out);
  }

  void verify() const {
    require(output.get<float>() == std::vector<float>(out.numel(), 8.f) &&
                input.get<float>() == std::vector<float>(a.numel(), 0.125f) &&
                weight.get<float>() == std::vector<float>(b.numel(), 0.25f),
            "GEMM produced incorrect output or modified an input");
  }

  Buffer input, weight, output;
  Tensor a, b, out;
  std::unique_ptr<Operator<Gemm>> plan;
};

struct Timing {
  std::uint64_t submit_cpu_ns, submit_wall_ns, drain_wall_ns;
};

template <class Invoke>
Timing measure(const std::array<Problem *, 2> &schedule, const Queue &queue,
               Invoke invoke) {
  const auto wall_start = now(CLOCK_MONOTONIC);
  const auto cpu_start = now(CLOCK_THREAD_CPUTIME_ID);
  for (int i = 0; i < calls; ++i)
    invoke(*schedule[i % schedule.size()]);
  const auto cpu_end = now(CLOCK_THREAD_CPUTIME_ID);
  const auto wall_end = now(CLOCK_MONOTONIC);
  check(cnrtQueueSync(queue.value));
  return {cpu_end - cpu_start, wall_end - wall_start,
          now(CLOCK_MONOTONIC) - wall_end};
}

void run(const char *name, const std::array<Problem *, 2> &schedule,
         const Queue &queue, const Handle &handle, const GemmConfig &config) {
  const auto call = [&](Problem &p) { Gemm::Call(handle, config, p.a, p.b, p.out); };
  const auto prepared = [&](Problem &p) { (*p.plan)(handle, p.a, p.b, p.out); };
  for (int i = 0; i < 6; ++i) {
    (void)measure(schedule, queue, call);
    (void)measure(schedule, queue, prepared);
  }

  const auto emit = [&](const char *mode, int round, const Timing &timing) {
    std::cout << "{\"schedule\":\"" << name << "\",\"mode\":\"" << mode
              << "\",\"round\":" << round << ",\"calls\":" << calls
              << ",\"submit_cpu_ns\":" << timing.submit_cpu_ns
              << ",\"submit_wall_ns\":" << timing.submit_wall_ns
              << ",\"drain_wall_ns\":" << timing.drain_wall_ns << "}\n";
  };
  for (int round = 0; round < rounds; ++round) {
    if (round % 2 == 0) {
      emit("call", round, measure(schedule, queue, call));
      emit("prepared", round, measure(schedule, queue, prepared));
    } else {
      emit("prepared", round, measure(schedule, queue, prepared));
      emit("call", round, measure(schedule, queue, call));
    }
  }
  schedule.front()->verify();
  if (schedule.back() != schedule.front())
    schedule.back()->verify();
}
} // namespace

int main() {
  try {
    use_isolated_card();
    const Device device(Device::Type::kCambricon, 0);
    GemmConfig config{GemmConfig::Fp32Precision::DefaultFast};
    config.set_implementation_index(0);
    Problem first(device, config, 1, 256);
    Problem second(device, config, 7, 768);
    Buffer workspace(std::max(first.plan->workspace_size_in_bytes(),
                              second.plan->workspace_size_in_bytes()));
    Queue queue;
    Handle handle;
    handle.set_stream(queue.value);
    handle.set_workspace(workspace.data);
    handle.set_workspace_size_in_bytes(workspace.bytes);
    run("first", {&first, &first}, queue, handle, config);
    run("second", {&second, &second}, queue, handle, config);
    run("alternating", {&first, &second}, queue, handle, config);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

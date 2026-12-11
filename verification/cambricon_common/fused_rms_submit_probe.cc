#include "device.h"
#include <infini/ops.h>

#include <cmath>
#include <ctime>
#include <iostream>
#include <optional>
#include <utility>

namespace {
using namespace infini::ops;
using namespace cambricon_test;

constexpr int width = 256;
constexpr int calls = 32;
constexpr int rounds = 31;
constexpr float epsilon = 1e-5f;

std::uint64_t ns(clockid_t clock) {
  timespec time{};
  require(clock_gettime(clock, &time) == 0, "clock_gettime failed");
  return 1000000000ULL * time.tv_sec + time.tv_nsec;
}

void run(const std::string &label, int rows) {
  const Device device(Device::Type::kCambricon, 0);
  const Tensor::Shape shape{static_cast<Tensor::Size>(rows), width};
  const auto length = static_cast<std::size_t>(rows * width);
  std::vector<float> initial_input(calls * length);
  std::vector<float> initial_residual(calls * length);
  std::vector<float> weights(width);
  for (int col = 0; col < width; ++col)
    weights[col] = 0.75f + (col % 11) * 0.03125f;
  for (std::size_t i = 0; i < initial_input.size(); ++i) {
    initial_input[i] = (static_cast<int>(i % 17) - 8) * 0.125f;
    initial_residual[i] = (static_cast<int>((i + 3) % 13) - 6) * 0.0625f;
  }
  Buffer input(initial_input.size() * sizeof(float));
  Buffer residual(initial_residual.size() * sizeof(float));
  Buffer weight(weights.size() * sizeof(float));
  weight.put(weights);
  const std::optional<Tensor> w{Tensor(weight.data, {width}, DataType::kFloat32, device)};
  std::vector<Tensor> xs, rs;
  xs.reserve(calls);
  rs.reserve(calls);
  for (int i = 0; i < calls; ++i) {
    xs.emplace_back(static_cast<float *>(input.data) + i * length, shape, DataType::kFloat32, device);
    rs.emplace_back(static_cast<float *>(residual.data) + i * length, shape, DataType::kFloat32, device);
  }
  const auto config = FusedAddRmsNorm::DefaultConfig(device.type());
  require(config.implementation_index() == 0 &&
              FusedAddRmsNorm::CanMake(config, xs.front(), rs.front(), w, epsilon),
          "fixed fused RMS slot rejected the model shape");
  const auto plan = FusedAddRmsNorm::Make(config, xs.front(), rs.front(), w, epsilon);
  Buffer workspace(plan->workspace_size_in_bytes());
  Queue queue;
  Handle handle;
  handle.set_stream(queue.value);
  handle.set_workspace(workspace.data);
  handle.set_workspace_size_in_bytes(workspace.bytes);
  const auto call = [&](int i) {
    FusedAddRmsNorm::Call(handle, config, xs[i], rs[i], w, epsilon);
  };
  const auto prepared = [&](int i) { (*plan)(handle, xs[i], rs[i], w, epsilon); };
  const auto measure = [&](const auto &invoke) {
    input.put(initial_input);
    residual.put(initial_residual);
    const auto start = ns(CLOCK_THREAD_CPUTIME_ID);
    for (int i = 0; i < calls; ++i)
      invoke(i);
    const auto elapsed = ns(CLOCK_THREAD_CPUTIME_ID) - start;
    const auto drain_start = ns(CLOCK_MONOTONIC);
    check(cnrtQueueSync(queue.value));
    return std::pair{elapsed, ns(CLOCK_MONOTONIC) - drain_start};
  };
  const auto verify = [&] {
    const auto x = input.get<float>();
    const auto r = residual.get<float>();
    require(weight.get<float>() == weights, "fused RMS changed weights");
    for (std::size_t base = 0; base < x.size(); base += width) {
      double squares = 0;
      for (int col = 0; col < width; ++col) {
        const auto i = base + col;
        const float sum = initial_input[i] + initial_residual[i];
        require(r[i] == sum, "fused RMS residual mismatch");
        squares += double(sum) * sum;
      }
      const double inverse_rms = 1.0 / std::sqrt(squares / width + epsilon);
      for (int col = 0; col < width; ++col) {
        const auto i = base + col;
        require(std::abs(x[i] - r[i] * inverse_rms * weights[col]) <= 2e-5,
                "fused RMS normalized input mismatch");
      }
    }
  };
  (void)measure(call);
  verify();
  (void)measure(prepared);
  verify();
  for (int i = 0; i < 5; ++i) {
    (void)measure(call);
    (void)measure(prepared);
  }
  const auto emit = [&](const char *mode, int round, const auto &timing) {
    std::cout << "{\"layout\":\"" << label << "\",\"mode\":\"" << mode
              << "\",\"round\":" << round << ",\"calls\":" << calls
              << ",\"cpu_ns\":" << timing.first << ",\"drain_ns\":"
              << timing.second << ",\"workspace\":" << workspace.bytes << "}\n";
  };
  for (int round = 0; round < rounds; ++round) {
    if (round % 2 == 0) {
      emit("call", round, measure(call));
      emit("prepared", round, measure(prepared));
    } else {
      emit("prepared", round, measure(prepared));
      emit("call", round, measure(call));
    }
  }
}
} // namespace

int main() {
  try {
    use_isolated_card();
    run("prefill", 7);
    run("decode", 1);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

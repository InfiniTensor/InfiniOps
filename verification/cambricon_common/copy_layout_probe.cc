#include "device.h"
#include <infini/ops.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <functional>
#include <iostream>
#include <numeric>
#include <utility>

namespace {
using namespace infini::ops;
using namespace cambricon_test;

constexpr std::size_t rank = 4;
constexpr int calls = 32;
constexpr int rounds = 31;
constexpr float guard = -37.f;

std::uint64_t ns(clockid_t clock) {
  timespec time{};
  require(clock_gettime(clock, &time) == 0, "clock_gettime failed");
  return 1000000000ULL * time.tv_sec + time.tv_nsec;
}

std::size_t span(const Tensor::Shape &shape, const Tensor::Strides &strides) {
  std::size_t size = 1;
  for (std::size_t i = 0; i < rank; ++i)
    size += (shape[i] - 1) * strides[i];
  return size;
}

void run(const std::string &label, const Tensor::Shape &shape,
         const Tensor::Strides &in_strides, const Tensor::Strides &out_strides) {
  const Device device(Device::Type::kCambricon, 0);
  const auto elements = std::accumulate(shape.begin(), shape.end(),
                                        std::size_t{1}, std::multiplies<>{});
  require(elements <= 65536 && span(shape, in_strides) <= 65536 &&
              span(shape, out_strides) <= 65536,
          "probe is limited to small model views");
  std::vector<float> input(span(shape, in_strides));
  std::iota(input.begin(), input.end(), 1.f);
  std::vector<float> initial(span(shape, out_strides), guard), expected(initial);
  for (std::size_t i = 0; i < elements; ++i) {
    std::size_t rest = i, src = 0, dst = 0;
    for (std::size_t d = rank; d-- > 0;) {
      const auto index = rest % shape[d];
      rest /= shape[d];
      src += index * in_strides[d];
      dst += index * out_strides[d];
    }
    expected[dst] = input[src];
  }
  Buffer in(input.size() * sizeof(float)), out(initial.size() * sizeof(float));
  in.put(input);
  const Tensor x(in.data, shape, DataType::kFloat32, device, in_strides);
  const Tensor y(out.data, shape, DataType::kFloat32, device, out_strides);
  const auto config = Copy::DefaultConfig(device.type());
  require(config.implementation_index() == 0 && Copy::CanMake(config, x, false, y),
          "fixed Copy slot rejected the model layout");
  const auto plan = Copy::Make(config, x, false, y);
  Buffer workspace(plan->workspace_size_in_bytes());
  Queue queue;
  Handle handle;
  handle.set_stream(queue.value);
  handle.set_workspace(workspace.data);
  handle.set_workspace_size_in_bytes(workspace.bytes);
  const auto call = [&] { Copy::Call(handle, config, x, false, y); };
  const auto prepared = [&] { (*plan)(handle, x, false, y); };
  const auto verify = [&](const auto &invoke) {
    out.put(initial);
    invoke();
    check(cnrtQueueSync(queue.value));
    require(out.get<float>() == expected && in.get<float>() == input,
            "Copy changed source, guards or logical result");
  };
  verify(call);
  verify(prepared);
  const auto measure = [&](const auto &invoke) {
    const auto start = ns(CLOCK_THREAD_CPUTIME_ID);
    for (int i = 0; i < calls; ++i)
      invoke();
    const auto elapsed = ns(CLOCK_THREAD_CPUTIME_ID) - start;
    const auto drain_start = ns(CLOCK_MONOTONIC);
    check(cnrtQueueSync(queue.value));
    return std::pair{elapsed, ns(CLOCK_MONOTONIC) - drain_start};
  };
  for (int i = 0; i < 6; ++i) {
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
    std::string name;
    while (std::cin >> name) {
      require(name.find_first_not_of("abcdefghijklmnopqrstuvwxyz_1234567890") ==
                  std::string::npos,
              "invalid layout label");
      const auto shape = read_words<Tensor::Size>(std::cin, rank);
      const auto in = read_words<Tensor::Stride>(std::cin, rank);
      const auto out = read_words<Tensor::Stride>(std::cin, rank);
      require(std::all_of(shape.begin(), shape.end(),
                          [](auto value) { return value > 0 && value <= 16384; }) &&
                  std::all_of(in.begin(), in.end(),
                              [](auto value) { return value >= 0 && value <= 16384; }) &&
                  std::all_of(out.begin(), out.end(),
                              [](auto value) { return value >= 0 && value <= 16384; }),
              "expected a bounded model layout");
      run(name, Tensor::Shape(shape.begin(), shape.end()),
          Tensor::Strides(in.begin(), in.end()), Tensor::Strides(out.begin(), out.end()));
    }
    require(!name.empty(), "no model layouts");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

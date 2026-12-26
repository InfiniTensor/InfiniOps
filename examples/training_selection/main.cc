#include "workload.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>

namespace {
using namespace training;

template<class C>
void measure(size_t rows, size_t width, sdk::Use use) {
  constexpr bool grad = std::is_same_v<C, B>;
  Batch batch(rows, width, 4), ref = batch;
  ref.reference();
  if constexpr (grad) {
    batch.sum = ref.sum;
    batch.y = ref.y;
    batch.r = ref.r;
  }
  const auto args = [&] {
    if constexpr (grad) return batch.backward();
    else return batch.forward();
  }();
  auto &reg = sdk::global_registry();
  auto prepare = [&] { return reg.prepare_for<C>(ctx, args, {}, use); };
  auto plan = prepare();
  plan.call(ctx, args);
  batch.check(ref, grad);
  // Retained submissions prepare each time. A cached plan is acquired only once.
  std::vector<int64_t> times;
  for (int sample = 0; sample < 7; ++sample) {
    const auto begin = std::chrono::steady_clock::now();
    for (int n = 0; n < 15; ++n) {
      if (use == sdk::Use::Cached) plan.call(ctx, args);
      else prepare().call(ctx, args);
    }
    const auto elapsed = std::chrono::steady_clock::now() - begin;
    times.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() / 15);
  }
  batch.check(ref, grad);
  std::sort(times.begin(), times.end());
  std::cout << "{\"result\":\"checked\",\"provider\":\"" << plan.provider_id()
            << "\",\"elapsed_ns\":" << times[times.size() / 2] << "}\n";
}
} // namespace

int main(int argc, char **argv) {
  using namespace training;
  require(argc == 5, "usage: measure forward|backward retained|cached rows width");
  const std::string direction = argv[1], lifetime = argv[2];
  require(direction == "forward" || direction == "backward", "invalid direction");
  require(lifetime == "retained" || lifetime == "cached", "invalid lifetime");
  const auto rows = std::stoul(argv[3]), width = std::stoul(argv[4]);
  require(rows && width && rows <= 1048576 / width, "invalid or oversized example");
  const auto use = lifetime == "cached" ? sdk::Use::Cached : sdk::Use::Retained;
  if (direction == "forward") measure<F>(rows, width, use);
  else measure<B>(rows, width, use);
}

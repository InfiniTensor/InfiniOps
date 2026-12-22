#pragma once

// Offline only. No device types, clocks, compilation or publishing in a
// search policy. A runner supplies the real workload and completion fence.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

namespace infini::ops::offline {

struct Block {
  // Fixed, candidate, candidate, fixed. Compare complete windows, not
  // individual kernels or enqueue-only timings.
  std::array<double, 4> seconds;
  double ratio() const {
    return (seconds[1] + seconds[2]) / (seconds[0] + seconds[3]);
  }
};
struct Observation {
  std::string id;
  Block block;
};
struct Result {
  std::vector<Observation> trials;
  std::vector<Block> holdout;
  std::optional<std::string> winner;
};

struct Enumerate {
  std::optional<std::string> ask(const std::vector<std::string> &remaining,
                                 const std::vector<Observation> &, std::size_t) const {
    if (remaining.empty())
      return std::nullopt;
    return remaining.front();
  }
};

enum class Phase { Search, Confirmation };

// make_window resets independent fixtures, drains prior work and, for
// retained workloads, prepares and warms the plan before returning. submit
// includes *all* recurring costs, including prepare for per-call workloads.
// The runner owns resources through checked completion (also on failure).
template <class Clock = std::chrono::steady_clock, class MakeWindow>
double measure(MakeWindow &make_window, const std::string &id, Phase phase) {
  auto window = make_window(id, phase);
  const auto start = Clock::now();
  window.submit();
  window.complete();
  const auto stop = Clock::now();
  window.verify();
  const double elapsed = std::chrono::duration<double>(stop - start).count();
  if (!(elapsed > 0) || !std::isfinite(elapsed))
    throw std::runtime_error("invalid completed workload duration");
  return elapsed;
}

// The caller supplies qualified alternatives, a policy, a measurement
// adapter and an independent acceptance gate. A failed window aborts the
// experiment. No runner-up is promoted if confirmation fails.
template <class Policy, class Measure, class Accept>
Result search(const std::string &baseline, std::vector<std::string> candidates,
              std::size_t budget, std::size_t confirmations,
              Policy &&policy, Measure &&timed, Accept &&accept) {
  std::sort(candidates.begin(), candidates.end());
  if (baseline.empty() || !confirmations ||
      (!candidates.empty() && candidates.front().empty()) ||
      std::binary_search(candidates.begin(), candidates.end(), baseline) ||
      std::adjacent_find(candidates.begin(), candidates.end()) != candidates.end())
    throw std::invalid_argument("invalid tuning experiment");

  const auto abba = [&](const std::string &id, Phase phase) {
    Block block{{timed(baseline, phase), timed(id, phase),
                 timed(id, phase), timed(baseline, phase)}};
    for (double t : block.seconds)
      if (!(t > 0) || !std::isfinite(t))
        throw std::runtime_error("invalid paired duration");
    if (!std::isfinite(block.ratio()) || !(block.ratio() > 0))
      throw std::runtime_error("invalid paired ratio");
    return block;
  };

  Result result;
  while (!candidates.empty() && result.trials.size() < budget) {
    auto id = policy.ask(std::as_const(candidates), std::as_const(result.trials),
                         budget - result.trials.size());
    if (!id)
      break;
    auto it = std::find(candidates.begin(), candidates.end(), *id);
    if (it == candidates.end())
      throw std::invalid_argument("unavailable or repeated trial");
    result.trials.push_back({*it, abba(*it, Phase::Search)});
    candidates.erase(it);
  }
  auto best = std::min_element(result.trials.begin(), result.trials.end(),
      [](const auto &a, const auto &b) {
        return a.block.ratio() < b.block.ratio() ||
               (a.block.ratio() == b.block.ratio() && a.id < b.id);
      });
  if (best == result.trials.end() || best->block.ratio() >= 1)
    return result;
  for (std::size_t i = 0; i < confirmations; ++i)
    result.holdout.push_back(abba(best->id, Phase::Confirmation));
  if (accept(best->id, std::as_const(result.holdout)))
    result.winner = best->id;
  return result;
}

} // namespace infini::ops::offline

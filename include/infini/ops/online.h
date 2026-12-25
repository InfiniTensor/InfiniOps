#pragma once

#include <infini/ops/source_provider.h>
#include <infini/rt/extensions.h>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <array>
#include <algorithm>

namespace infini::ops::sdk::online {
namespace rt = infini::rt::runtime;
using Clock = std::chrono::steady_clock;

// Opt-in declarations promise production-correct, interchangeable execution.
// Each observation is one real request. No trial buffers, replay or stream waits.
struct Budget {
  unsigned remaining = 128;
  Clock::duration spent{};
  bool available() const { return remaining && spent < std::chrono::milliseconds(20); }
};
inline Budget &budget() {
  static thread_local Budget state;
  return state;
}

struct Race {
  static constexpr std::array<unsigned, 8> order{0, 1, 1, 0, 1, 0, 0, 1};
  unsigned sample = 0, seen = 0, challenger = 0, measured = 0;
  // Probe at most eight domains, compare at most two eligible challengers.
  // A rejection consumes one request, never the measurement quota.
  void advance(std::size_t count, bool completed) {
    if (completed) ++measured;
    sample = 0;
    warmed = false;
    done = ++challenger >= std::min<std::size_t>(8, count) || measured >= 2;
  }
  std::array<double, 8> times{};
  std::string winner;
  bool done = false;
  bool warmed = false;
  double best = .98;
  void observe(double us, const std::vector<std::string> &ids) {
    if (!(us > 0 && std::isfinite(us))) {
      done = true;
      return;
    }
    times[sample++] = us;
    if (sample != order.size())
      return;
    // Both independently ordered rounds must beat the current gain floor.
    const double score = std::max((times[1] + times[2]) / (times[0] + times[3]),
                                  (times[4] + times[7]) / (times[5] + times[6]));
    if (score < best) {
      best = score;
      winner = ids.at(challenger);
    }
    advance(ids.size(), true);
  }
};

// Each shape owns its pending events. A slow stream cannot stall tuning
// unrelated shapes or another device. The entry cap bounds event retention.
struct Interval {
  rt::Event begin{}, end{};
  double dispatch_us = 0;
  bool created = false, second = false;
  void close() noexcept {
    if (second)
      rt::EventDestroy(end);
    if (created)
      rt::EventDestroy(begin);
    created = second = false;
  }
  ~Interval() { close(); }
  bool start(rt::Stream stream) {
    created = rt::EventCreate(&begin) == rt::kSuccess;
    second = created && rt::EventCreate(&end) == rt::kSuccess;
    return second && rt::EventRecord(begin, stream) == rt::kSuccess;
  }
};

template <class C> struct Entry {
  std::weak_ptr<const int> owner;
  std::size_t epoch;
  Device device;
  typename C::Metadata metadata;
  typename C::Attrs attrs;
  std::vector<std::uintptr_t> alignment;
  Race race;
  Interval interval;
  bool pending = false;
  Entry(const Registry &r, const Context &ctx, const typename C::Args &a, const typename C::Attrs &v,
        std::vector<std::uintptr_t> layout)
      : owner(r.cache_identity()), epoch(r.cache_generation()), device(ctx.device),
        metadata(C::metadata(a)), attrs(v), alignment(std::move(layout)) {}
};

template <class C> struct Table {
  std::vector<std::unique_ptr<Entry<C>>> entries;
};

template <class C>
bool dispatch(const Registry &r, const Context &ctx, const typename C::Args &a,
              const typename C::Attrs &v, const std::vector<std::string> &ids) {
  static const bool enabled = [] {
    const char *flag = std::getenv("INFINIOPS_ONLINE");
    return !flag || std::string_view(flag) != "0";
  }();
  if (!enabled || ids.empty())
    return false;
  const bool cpu = ctx.device.type() == Device::Type::kCpu;
  const auto stream = static_cast<rt::Stream>(ctx.stream);
  static thread_local Table<C> table;
  std::vector<std::uintptr_t> layout;
  bool eligible = true;
  std::array<const void *, 16> addresses{};
  C::visit_tensors(a, [&](const char *, const Tensor &tensor, std::string_view access) {
    if (access == "readwrite" || layout.size() >= 16) {
      eligible = false;
      return;
    }
    if (std::find(addresses.begin(), addresses.begin() + layout.size(), tensor.data()) !=
        addresses.begin() + layout.size()) {
      eligible = false;
      return;
    }
    addresses[layout.size()] = tensor.data();
    layout.push_back(reinterpret_cast<std::uintptr_t>(tensor.data()) & 255);
  });
  if (!eligible)
    return false;
  Entry<C> *slot = nullptr;
  for (auto &entry : table.entries) {
    if (entry->owner.lock() == r.cache_identity() && entry->epoch == r.cache_generation() &&
        entry->device == ctx.device && entry->attrs == v && entry->alignment == layout &&
        C::matches_metadata(a, entry->metadata)) {
      slot = entry.get();
      break;
    }
  }
  // Most hot lookups keep the default. Do not query the driver or repeat
  // contract validation on a miss that already has a final decision.
  if (slot && slot->race.done && slot->race.winner.empty())
    return false;
  const bool measuring = !cpu && slot && !slot->race.done && slot->race.seen >= 4;
  const auto check_start = measuring ? Clock::now() : Clock::time_point{};
  if (!C::validate(ctx, a, v, true))
    return false;
  if (!cpu) {
    rt::CaptureState capture{};
    int device = -1;
    if (!stream || infini::rt::runtime_device_type() != ctx.device.type() ||
        rt::GetDevice(&device) != rt::kSuccess || device != ctx.device.index() ||
        rt::StreamGetCaptureState(stream, &capture) != rt::kSuccess ||
        capture != rt::CaptureState::Detached)
      return false;
  }
  // A winning challenger still pays the stream and eligibility checks on
  // every immediate call. Time those separately, excluding event polling.
  const auto checks = measuring ? Clock::now() - check_start : Clock::duration{};
  if (slot && slot->pending) {
    auto &entry = *slot;
    auto &timer = slot->interval;
    const auto status = rt::EventQuery(timer.end);
    if (rt::IsEventNotReady(status))
      return false;
    float ms = 0;
    if (entry.owner.lock() != r.cache_identity() || entry.epoch != r.cache_generation() ||
        status != rt::kSuccess || rt::EventElapsedTime(&ms, timer.begin, timer.end) != rt::kSuccess)
      entry.race.done = true;
    else
      entry.race.observe(ms * 1000. + timer.dispatch_us, ids);
    timer.close();
    slot->pending = false;
  }
  if (!slot) {
    auto &entries = table.entries;
    if (!budget().available())
      return false;
    if (entries.size() >= 32) {
      entries.erase(std::remove_if(entries.begin(), entries.end(),
                                   [&](auto &e) {
                                     auto owner = e->owner.lock();
                                     return !owner || (owner == r.cache_identity() &&
                                                       e->epoch != r.cache_generation());
                                   }),
                    entries.end());
      if (entries.size() >= 32) {
        auto cold = std::find_if(entries.begin(), entries.end(), [](const auto &e) {
          return e->race.seen < 4 || (e->race.done && e->race.winner.empty());
        });
        if (cold == entries.end())
          return false;
        entries.erase(cold);
      }
    }
    entries.emplace_back(std::make_unique<Entry<C>>(r, ctx, a, v, std::move(layout)));
    slot = entries.back().get();
  }
  auto &race = slot->race;
  if (race.seen < 4) {
    ++race.seen;
    return false;
  }
  if (!budget().available())
    race.done = true;
  if (race.done) {
    if (race.winner.empty() || !r.can_replace<C>(ctx, a, v, {race.winner}, true))
      return false;
    auto plan = r.prepare_fixed<C>(ctx, a, v, {race.winner});
    plan.call(ctx, a);
    return true;
  }
  const auto &id = ids.at(race.challenger);
  const auto qualify_start = Clock::now();
  if (!r.can_replace<C>(ctx, a, v, {id}, true)) {
    race.advance(ids.size(), false);
    return false;
  }
  auto &timer = slot->interval;
  const auto start = Clock::now();
  timer.dispatch_us = Race::order[race.sample]
      ? std::chrono::duration<double, std::micro>(checks + (start - qualify_start)).count()
      : 0.;
  // A lazy device module load is not representative of repeated launches.
  // This warmup is itself a real request and consumes the same budget.
  const bool warmup = !cpu && !race.warmed;
  --budget().remaining;
  try {
    auto plan = r.prepare_fixed<C>(ctx, a, v, warmup || Race::order[race.sample] ? Policy{id} : Policy{});
    if (!cpu && !warmup && !timer.start(stream)) {
      timer.close();
      race.done = true;
      return false;
    }
    plan.call(ctx, a);
    if (warmup)
      race.warmed = true;
    else if (!cpu) {
      if (rt::EventRecord(timer.end, stream) == rt::kSuccess)
        slot->pending = true;
      else {
        timer.close();
        race.done = true;
      }
    }
  } catch (...) {
    timer.close();
    race.done = true;
    throw;
  }
  const auto elapsed = Clock::now() - start;
  budget().spent += elapsed;
  if (cpu)
    race.observe(std::chrono::duration<double, std::micro>(elapsed).count(), ids);
  return true;
}

template <class Impl>
void install(Registry &r, std::string_view key, std::string_view hash, Device::Type device,
             std::string_view id) {
  using C = typename Impl::Contract;
  source::check_contract<C>(key, hash);
  auto p = source::make_provider<Impl>(id);
  p.device = device;
  r.add_challenger(std::move(p), dispatch<C>);
}
} // namespace infini::ops::sdk::online

#define INFINIOPS_ONLINE_ENTRY(anchor, impl)                                                            \
  namespace infini::ops::sdk {                                                                          \
  void register_##anchor(Registry &r, std::string_view key, std::string_view hash,                      \
                         Device::Type device) {                                                         \
    online::install<impl>(r, key, hash, device, INFINIOPS_LEAF_ID);                                     \
  }                                                                                                     \
  }
#define INFINIOPS_ONLINE_IMPL(anchor, impl) INFINIOPS_ONLINE_ENTRY(anchor, impl)
#define INFINIOPS_DETAIL_CANDIDATE(impl) INFINIOPS_ONLINE_IMPL(INFINIOPS_LEAF_ANCHOR, impl)

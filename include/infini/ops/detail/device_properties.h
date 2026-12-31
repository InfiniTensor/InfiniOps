#pragma once

#include <cstddef>
#include <cstring>
#include <type_traits>

namespace infini::ops::device_properties {

// Project only immutable facts. Never retain an SDK property block: it may
// also describe available resources, context policy or other mutable state.
// The SDK's property type is part of the key, including for compatibility APIs.
template <class SDK> struct Architecture {
  using Source = SDK;
  int major, minor;

  void assign(const Source &p) {
    major = p.major;
    minor = p.minor;
  }
};

template <class SDK> struct LaunchLimits {
  using Source = SDK;
  int maxThreadsPerBlock;
  int maxGridSize[3], maxThreadsDim[3];

  void assign(const Source &p) {
    maxThreadsPerBlock = p.maxThreadsPerBlock;
    for (int i = 0; i < 3; ++i) {
      maxGridSize[i] = p.maxGridSize[i];
      maxThreadsDim[i] = p.maxThreadsDim[i];
    }
  }
};

template <class SDK> struct DeviceName {
  using Source = SDK;
  static_assert(std::is_array_v<decltype(SDK::name)>);
  char name[sizeof(SDK::name)];

  void assign(const Source &p) {
    std::memcpy(name, p.name, sizeof(name));
    name[sizeof(name) - 1] = '\0';
  }
};

// Process-lifetime SDK ordinals only. Callers still check the current device,
// live context and stream as appropriate. Identity probes (UUID, version) and
// runtimes with remappable ordinals must use live queries. Bounded thread-local
// storage keeps hits allocation- and lock-free and avoids probing other devices.
// A slot collision costs a fresh query, never a stale answer.
template <class Snapshot, class Query, class Status>
inline bool read(Snapshot &result, int ordinal, Query query, Status success) {
  static_assert(std::is_pointer_v<Query> && std::is_function_v<std::remove_pointer_t<Query>>);
  static_assert(std::is_trivially_copyable_v<Snapshot>);
  struct Slot {
    Query query;
    int ordinal;
    Status success;
    Snapshot value;
  };
  constexpr std::size_t slots = 4;
  static thread_local Slot cache[slots]{};
  if (ordinal < 0 || !query)
    return false;
  auto &slot = cache[static_cast<unsigned>(ordinal) % slots];
  if (slot.query == query && slot.ordinal == ordinal && slot.success == success) {
    result = slot.value;
    return true;
  }
  typename Snapshot::Source raw{};
  if (query(&raw, ordinal) != success)
    return false;
  result.assign(raw);
  slot = {query, ordinal, success, result};
  return true;
}

} // namespace infini::ops::device_properties

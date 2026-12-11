#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace infini::ops::prepared_resources {

// An index of immutable preparation resources, never their owner. Selection,
// execution plans and mutable invocation state do not belong in this index.
// The complete ordered key decides reuse; there is no hash-only comparison.
template <class Key, class Resource, std::size_t Limit = 256>
class WeakResourceCache {
  static_assert(Limit > 0, "resource index must have positive capacity");

public:
  struct Ready {
    bool operator()(const Resource &) const { return true; }
  };
  template <class Factory, class Reusable = Ready>
  std::shared_ptr<Resource> acquire(const Key &key, Factory &&factory,
                                    Reusable reusable = {}) {
    if (auto found = find(key); found && reusable(*found))
      return found;
    // Allocation/upload may block. Unrelated devices/keys must not wait for
    // this work while holding the index lock. Concurrent misses may prepare
    // duplicates. Readiness queries and factories both run outside the lock.
    // A newly created resource follows its creator's preparation protocol;
    // another creator may reuse it only after the supplied eligibility query.
    auto created = std::forward<Factory>(factory)();
    if (!created)
      throw std::invalid_argument("prepared resource factory returned null");
    if (auto found = find(key); found && reusable(*found))
      return found;
    std::lock_guard<std::mutex> lock(guard_);
    if (entries_.size() >= Limit) {
      for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->second.expired())
          it = entries_.erase(it);
        else
          ++it;
      }
    }
    // Replacing a weak, pending candidate never invalidates its live owner.
    // A full index leaves an independently owned, new key out of the index.
    const auto existing = entries_.find(key);
    if (existing != entries_.end())
      existing->second = created;
    else if (entries_.size() < Limit)
      entries_.emplace(key, created);
    return created;
  }

private:
  std::shared_ptr<Resource> find(const Key &key) {
    std::lock_guard<std::mutex> lock(guard_);
    const auto it = entries_.find(key);
    if (it == entries_.end())
      return {};
    auto result = it->second.lock();
    if (!result)
      entries_.erase(it);
    return result;
  }
  std::mutex guard_;
  std::map<Key, std::weak_ptr<Resource>> entries_;
};
} // namespace infini::ops::prepared_resources

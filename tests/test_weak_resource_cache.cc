#include "common/weak_resource_cache.h"

#include <atomic>
#include <condition_variable>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

using infini::ops::prepared_resources::WeakResourceCache;
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
struct Resource {
  inline static std::atomic<int> live{0};
  explicit Resource(int value) : value(value) { ++live; }
  ~Resource() { --live; }
  const int value;
};
using Key = std::pair<unsigned long long, std::vector<int>>;
int main() {
  try {
    {
      WeakResourceCache<Key, Resource> cache;
      int factories = 0;
      auto factory = [&] {
        ++factories;
        return std::make_shared<Resource>(7);
      };
      auto a = cache.acquire(Key{1, {2, 3, 1, 2}}, factory);
      auto b = cache.acquire(Key{1, {2, 3, 1, 2}}, factory);
      auto other_context = cache.acquire(Key{2, {2, 3, 1, 2}}, factory);
      auto other_strides = cache.acquire(Key{1, {2, 3, 2, 1}}, factory);
      require(a == b && a != other_context && a != other_strides &&
                  factories == 3,
              "reuse must compare context and every metadata value");
      std::weak_ptr<Resource> weak = a;
      a.reset();
      require(!weak.expired(), "second prepared object lost its resource");
      b.reset();
      require(weak.expired(), "index retained an unowned resource");
      auto replacement = cache.acquire(Key{1, {2, 3, 1, 2}}, factory);
      require(factories == 4 && replacement->value == 7,
              "expired entry was reused");
    }
    require(Resource::live == 0, "resource lifetime leaked");
    {
      WeakResourceCache<int, Resource> cache;
      bool ready = false;
      int factories = 0;
      const auto make = [&] { return std::make_shared<Resource>(++factories); };
      const auto reusable = [&](const Resource &) {
        auto nested =
            cache.acquire(2, [] { return std::make_shared<Resource>(23); });
        return ready && nested->value == 23;
      };
      auto pending = cache.acquire(1, make, reusable);
      require(factories == 1,
              "new pending resource caused a duplicate preparation");
      auto separate = cache.acquire(1, make, reusable);
      require(pending != separate && factories == 2,
              "uncompleted preparation was shared with another creator");
      ready = true;
      auto shared = cache.acquire(1, make, reusable);
      require(shared == separate && factories == 2,
              "completion eligibility did not permit reuse");
    }
    {
      WeakResourceCache<int, Resource, 2> cache;
      auto make = [] { return std::make_shared<Resource>(11); };
      auto a = cache.acquire(1, make);
      auto b = cache.acquire(2, make);
      auto uncached = cache.acquire(3, make);
      auto also_uncached = cache.acquire(3, make);
      require(uncached != also_uncached && cache.acquire(1, make) == a,
              "full index evicted a live owner or exceeded its bound");
      b.reset();
      auto indexed = cache.acquire(3, make);
      require(cache.acquire(3, make) == indexed,
              "expired slots were not reclaimed");
    }
    {
      WeakResourceCache<int, Resource> cache;
      try {
        cache.acquire(1, []() -> std::shared_ptr<Resource> {
          throw std::runtime_error("allocation sentinel");
        });
        require(false, "failed preparation was swallowed");
      } catch (const std::runtime_error &e) {
        require(std::string(e.what()) == "allocation sentinel",
                "wrong preparation failure");
      }
      try {
        cache.acquire(1, [] { return std::shared_ptr<Resource>{}; });
        require(false, "null resource was published");
      } catch (const std::invalid_argument &) {
      }
      auto a = cache.acquire(1, [&] {
        auto nested =
            cache.acquire(2, [] { return std::make_shared<Resource>(2); });
        return std::make_shared<Resource>(nested->value + 1);
      });
      require(a->value == 3, "factory executed under index lock");
    }
    {
      WeakResourceCache<int, Resource> cache;
      std::mutex guard;
      std::condition_variable ready;
      int arrivals = 0;
      std::shared_ptr<Resource> results[2];
      const auto prepare = [&](int i) {
        results[i] = cache.acquire(1, [&] {
          std::unique_lock<std::mutex> lock(guard);
          ++arrivals;
          ready.notify_all();
          ready.wait(lock, [&] { return arrivals == 2; });
          return std::make_shared<Resource>(19);
        });
      };
      std::thread first(prepare, 0), second(prepare, 1);
      first.join();
      second.join();
      require(results[0] == results[1] && Resource::live == 1,
              "concurrent publication exposed duplicate/partial state");
    }
    require(Resource::live == 0, "concurrent resources leaked");
    std::cout << "PASS shared preparation ownership, isolation, bounds, "
                 "failure, reentrancy and concurrent publication\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL resource cache: " << e.what() << '\n';
    return 1;
  }
}

#include <acl/acl_rt.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <sched.h>
#include <time.h>

namespace {

struct Event {
  std::uint64_t start_ns;
  std::uint64_t end_ns;
  std::uint64_t bytes;
  int kind;
  int detail;
  int status;
};

constexpr std::size_t capacity = 1024;
Event events[capacity];
std::atomic<std::size_t> written{0};
std::atomic<unsigned> in_flight{0};
std::atomic<bool> recording{false};
thread_local bool inside_call = false;

std::uint64_t now_ns() {
  timespec value{};
  if (clock_gettime(CLOCK_MONOTONIC, &value) != 0)
    std::abort();
  return static_cast<std::uint64_t>(value.tv_sec) * 1000000000 + value.tv_nsec;
}

template <class DoCall>
aclError measure(int kind, std::uint64_t bytes, int detail, DoCall call) {
  if (inside_call || !recording.load())
    return call();
  in_flight.fetch_add(1);
  if (!recording.load()) {
    in_flight.fetch_sub(1);
    return call();
  }
  inside_call = true;
  const auto start = now_ns();
  const auto status = call();
  const auto end = now_ns();
  inside_call = false;
  const auto slot = written.fetch_add(1);
  if (slot < capacity)
    events[slot] = {start, end, bytes, kind, detail, status};
  in_flight.fetch_sub(1);
  return status;
}

} // namespace

extern "C" void infiniops_trace_reset_begin() {
  written.store(0);
  recording.store(true);
}

extern "C" std::size_t infiniops_trace_reset_end(Event *out, std::size_t limit) {
  recording.store(false);
  while (in_flight.load() != 0)
    sched_yield();
  const auto count = written.load();
  if (count > limit || count > capacity)
    return count;
  for (std::size_t i = 0; i < count; ++i)
    out[i] = events[i];
  return count;
}

#define TRACE_ACL(name, signature, passed, kind, bytes, detail)                  \
  extern "C" aclError name signature {                                          \
    static const auto real = reinterpret_cast<decltype(&name)>(                 \
        dlsym(RTLD_NEXT, #name));                                               \
    if (!real)                                                                 \
      std::abort();                                                            \
    return measure(kind, bytes, detail, [&] { return real passed; });           \
  }

TRACE_ACL(aclrtMalloc, (void **ptr, std::size_t size, aclrtMemMallocPolicy policy),
          (ptr, size, policy), 0, size, policy)
TRACE_ACL(aclrtFree, (void *ptr), (ptr), 1, 0, 0)
TRACE_ACL(aclrtMemcpy,
          (void *dst, std::size_t dest_max, const void *src, std::size_t count, aclrtMemcpyKind kind),
          (dst, dest_max, src, count, kind), 2, count, kind)
TRACE_ACL(aclrtMemcpyAsync,
          (void *dst, std::size_t dest_max, const void *src, std::size_t count, aclrtMemcpyKind kind, aclrtStream stream),
          (dst, dest_max, src, count, kind, stream), 3, count, kind)
TRACE_ACL(aclrtSynchronizeStream, (aclrtStream stream), (stream), 4, 0, 0)
TRACE_ACL(aclrtSynchronizeDevice, (), (), 5, 0, 0)

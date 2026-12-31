#include <infini/ops/detail/device_properties.h>

#include <array>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <type_traits>

namespace {
namespace properties = infini::ops::device_properties;
enum class Status { error, ready };

struct Properties {
  int major, minor;
  int maxThreadsPerBlock, maxGridSize[3], maxThreadsDim[3];
  char name[8];
  void *live_context;
};

using Architecture = properties::Architecture<Properties>;
using Limits = properties::LaunchLimits<Properties>;
using Name = properties::DeviceName<Properties>;

template <typename T, typename = void> struct HasContext : std::false_type {};
template <typename T>
struct HasContext<T, std::void_t<decltype(T::live_context)>> : std::true_type {};
static_assert(HasContext<Properties>::value);
static_assert(!HasContext<Architecture>::value && !HasContext<Limits>::value &&
              !HasContext<Name>::value);

void check(bool ok) {
  if (!ok) {
    std::cerr << "device properties invariant failed\n";
    std::abort();
  }
}

thread_local int calls;
thread_local bool fail;
thread_local int runtime;

Status query(Properties *p, int ordinal) {
  ++calls;
  *p = {runtime, ordinal, 128, {200, 300, 400}, {4, 8, 16}, "example", &calls};
  return fail ? Status::error : Status::ready;
}

Status other(Properties *p, int ordinal) {
  ++calls;
  p->major = 101;
  p->minor = ordinal;
  return Status::ready;
}

void check_thread(int id) {
  runtime = id;
  Architecture a{};
  check(!properties::read(a, -1, query, Status::ready));
  check(!properties::read(a, 0, static_cast<decltype(&query)>(nullptr), Status::ready));
  check(calls == 0);

  // A failed query may have written partial results. It must neither publish
  // a snapshot nor prevent a later successful query for the same ordinal.
  fail = true;
  check(!properties::read(a, 0, query, Status::ready));
  check(calls == 1 && a.major == 0);
  fail = false;
  check(properties::read(a, 0, query, Status::ready));
  check(a.major == id && a.minor == 0 && calls == 2);
  for (int i = 0; i < 100; ++i) {
    check(properties::read(a, i % 2, query, Status::ready));
    check(a.major == id && a.minor == i % 2);
  }
  check(calls == 3);

  // A collision with a failed query cannot poison the previous device.
  fail = true;
  check(!properties::read(a, 4, query, Status::ready));
  check(properties::read(a, 0, query, Status::ready));
  check(a.minor == 0 && calls == 4);
  fail = false;
  check(properties::read(a, 4, query, Status::ready));
  check(a.minor == 4);
  check(properties::read(a, 0, query, Status::ready));
  check(a.minor == 0);

  // Same C ABI in different libraries must not share a snapshot.
  check(properties::read(a, 0, other, Status::ready));
  check(a.major == 101);
  check(properties::read(a, 0, query, Status::ready));
  check(a.major == id);
  check(!properties::read(a, 0, query, Status::error));
  Limits limits{};
  Name name{};
  const auto before = calls;
  for (int i = 0; i < 2; ++i) {
    check(properties::read(limits, 0, query, Status::ready));
    check(properties::read(name, 0, query, Status::ready));
    check(limits.maxThreadsPerBlock == 128 && limits.maxGridSize[2] == 400 &&
          limits.maxThreadsDim[1] == 8 && std::strcmp(name.name, "example") == 0);
    limits = {};
    name = {};
  }
  check(calls == before + 2);
}
} // namespace

int main() {
  check_thread(1);
  std::array<std::thread, 8> threads;
  int id = 2;
  for (auto &t : threads)
    t = std::thread(check_thread, id++);
  for (auto &t : threads)
    t.join();
}

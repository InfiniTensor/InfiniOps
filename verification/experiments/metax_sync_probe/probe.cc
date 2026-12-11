#include <mcr/mc_runtime_api.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits.h>
#include <limits>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

namespace {
constexpr std::size_t capacity = 65536;
constexpr auto recording = std::size_t{1}
                           << (std::numeric_limits<std::size_t>::digits - 1);

struct Record {
  std::atomic<bool> ready{false};
  std::uint64_t start_wall{};
  std::uint64_t end_wall{};
  std::uint64_t start_cpu{};
  std::uint64_t end_cpu{};
  long tid{};
  std::uintptr_t stream{};
  bool device{};
  int status{};
};

Record records[capacity];
std::atomic<bool> started{false};
// Stop new reservations atomically with taking the ledger's final count.
std::atomic<std::size_t> ledger{0};
thread_local unsigned depth = 0;

[[noreturn]] void fail_binding() {
  constexpr auto message = "MetaX sync probe could not resolve its fixed runtime\n";
  (void)!write(STDERR_FILENO, message, std::strlen(message));
  _exit(125);
}

struct Runtime {
  using Stream = decltype(&mcStreamSynchronize);
  using Device = decltype(&mcDeviceSynchronize);

  Runtime() {
    const char *path = std::getenv("INFINIOPS_SYNC_PROBE_RUNTIME");
    char expected[PATH_MAX]{};
    if (!path || path[0] != '/' || !realpath(path, expected))
      fail_binding();
    // Resolve the already loaded dependency without promoting it to global scope.
    void *object = dlopen(expected, RTLD_NOLOAD | RTLD_LAZY | RTLD_LOCAL);
    if (!object)
      fail_binding();
    stream = resolve<Stream>(object, "mcStreamSynchronize", expected);
    device = resolve<Device>(object, "mcDeviceSynchronize", expected);
    if (dlclose(object) != 0)
      fail_binding();
  }

  template <class Function>
  static Function resolve(void *object, const char *name, const char *expected) {
    void *entry = dlsym(object, name);
    Dl_info origin{}, probe{};
    char resolved[PATH_MAX]{};
    if (!entry || !dladdr(entry, &origin) || !origin.dli_fname ||
        !dladdr(reinterpret_cast<void *>(&fail_binding), &probe) ||
        origin.dli_fbase == probe.dli_fbase ||
        !realpath(origin.dli_fname, resolved) || std::strcmp(expected, resolved))
      fail_binding();
    return reinterpret_cast<Function>(entry);
  }

  Stream stream{};
  Device device{};
};

const Runtime &runtime() {
  static const Runtime result;
  return result;
}

std::uint64_t now(clockid_t clock) {
  timespec time{};
  if (clock_gettime(clock, &time) != 0)
    return 0;
  return std::uint64_t(time.tv_sec) * 1000000000 + std::uint64_t(time.tv_nsec);
}

template <class Call>
mcError_t observe(bool device, std::uintptr_t stream, Call &&call,
                  int input_errno) {
  auto position = ledger.load(std::memory_order_relaxed);
  if (depth == 0) {
    while (position & recording) {
      if (ledger.compare_exchange_weak(position, position + 1,
                                       std::memory_order_relaxed))
        break;
    }
  }
  const auto index = position & ~recording;
  if (depth != 0 || !(position & recording) || index >= capacity) {
    errno = input_errno;
    return call();
  }
  auto &record = records[index];
  thread_local const auto tid = syscall(SYS_gettid);
  record.tid = tid;
  record.device = device;
  record.stream = stream;
  ++depth;
  record.start_wall = now(CLOCK_MONOTONIC);
  record.start_cpu = now(CLOCK_THREAD_CPUTIME_ID);
  errno = input_errno;
  const auto status = call();
  const int output_errno = errno;
  record.end_cpu = now(CLOCK_THREAD_CPUTIME_ID);
  record.end_wall = now(CLOCK_MONOTONIC);
  --depth;
  record.status = static_cast<int>(status);
  record.ready.store(true, std::memory_order_release);
  errno = output_errno;
  return status;
}
} // namespace

extern "C" mcError_t mcStreamSynchronize(mcStream_t stream) {
  const int input_errno = errno;
  const auto native = runtime().stream;
  return observe(false, reinterpret_cast<std::uintptr_t>(stream),
                 [native, stream] { return native(stream); }, input_errno);
}

extern "C" mcError_t mcDeviceSynchronize() {
  const int input_errno = errno;
  const auto native = runtime().device;
  return observe(true, 0, [native] { return native(); }, input_errno);
}

extern "C" int infiniops_sync_probe_begin() {
  if (started.exchange(true))
    return -1;
  ledger.store(recording);
  return 0;
}

extern "C" int infiniops_sync_probe_finish(const char *path) {
  const auto position = ledger.fetch_and(~recording);
  if (!(position & recording))
    return -1;
  auto *out = std::fopen(path, "wx");
  if (!out)
    return -1;
  const auto total = position & ~recording;
  std::fprintf(out, "attempts\t%zu\tcapacity\t%zu\n", total, capacity);
  std::fputs("api\ttid\tstream\tstart_wall_ns\tend_wall_ns\tstart_cpu_ns\tend_cpu_ns\tstatus\n", out);
  const auto count = total < capacity ? total : capacity;
  for (std::size_t i = 0; i < count; ++i) {
    const auto &record = records[i];
    if (!record.ready.load(std::memory_order_acquire)) {
      std::fputs("incomplete\n", out);
      continue;
    }
    std::fprintf(out, "%s\t%ld\t%llu\t%llu\t%llu\t%llu\t%llu\t%d\n",
                 record.device ? "device" : "stream", record.tid,
                 static_cast<unsigned long long>(record.stream),
                 static_cast<unsigned long long>(record.start_wall),
                 static_cast<unsigned long long>(record.end_wall),
                 static_cast<unsigned long long>(record.start_cpu),
                 static_cast<unsigned long long>(record.end_cpu), record.status);
  }
  const bool ok = !std::ferror(out);
  return std::fclose(out) == 0 && ok ? 0 : -1;
}

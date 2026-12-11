#include <mcr/mc_runtime_api.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <stdexcept>
#include <string_view>
#include <thread>

extern "C" unsigned fake_stream_calls();
extern "C" unsigned fake_device_calls();

namespace {
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void call_syncs() {
  errno = EDOM;
  require(mcStreamSynchronize(nullptr) == mcSuccess && errno == EBUSY,
          "default stream argument, return or errno changed");
  errno = EDOM;
  auto stream = reinterpret_cast<mcStream_t>(std::uintptr_t{0xa012});
  require(mcStreamSynchronize(stream) == mcErrorInvalidValue && errno == EBUSY,
          "external stream argument, return or errno changed");
  errno = EDOM;
  require(mcDeviceSynchronize() == mcErrorInvalidValue && errno == EAGAIN,
          "device return or errno changed");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "usage: consumer control|empty|record ledger");
    const std::string_view mode(argv[1]);
    const auto begin = reinterpret_cast<int (*)()>(
        dlsym(RTLD_DEFAULT, "infiniops_sync_probe_begin"));
    const auto finish = reinterpret_cast<int (*)(const char *)>(
        dlsym(RTLD_DEFAULT, "infiniops_sync_probe_finish"));
    const bool recording = mode == "record";
    const bool empty = mode == "empty";
    require((recording || empty) == bool(begin && finish),
            "unexpected preload state");
    call_syncs();
    if (recording || empty)
      require(begin() == 0, "could not start recording");
    if (empty)
      require(finish(argv[2]) == 0, "could not finish empty recording");
    std::thread worker(call_syncs);
    call_syncs();
    worker.join();
    if (recording)
      require(finish(argv[2]) == 0, "could not finish recording");
    call_syncs();
    require(fake_stream_calls() == 8 && fake_device_calls() == 4,
            "unexpected native synchronization count");
    std::puts("stream=8 device=4 arguments-returns-errno=preserved");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}

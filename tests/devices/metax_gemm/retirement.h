#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

namespace retirement {
inline std::atomic<int> destroyed{0}, invalid{0};
inline std::mutex mutex;
inline std::condition_variable cv;
inline bool ready = false, done = false;
inline std::thread worker;

inline void finish() {
  const auto before_join = destroyed.load();
  {
    std::lock_guard lock(mutex);
    done = true;
  }
  cv.notify_one();
  worker.join();
  std::fprintf(stderr, "retirement before_join=%d after_join=%d invalid=%d\n",
               before_join, destroyed.load(), invalid.load());
  if (before_join != 1 || destroyed != 1 || invalid != 0) std::abort();
}
} // namespace retirement

extern "C" mcblasStatus_t __real_mcblasDestroy(mcblasHandle_t);
extern "C" mcblasStatus_t __wrap_mcblasDestroy(mcblasHandle_t handle) {
  int count = 0;
  const auto status = __real_mcblasDestroy(handle);
  if (status != MCBLAS_STATUS_SUCCESS || mcGetDeviceCount(&count) != mcSuccess || count != 1)
    ++retirement::invalid;
  ++retirement::destroyed;
  return status;
}

// The pool exists before MACA initialization and joins only after MACA exit.
// Verify that the provider drains the parked worker's handle exactly once.
inline int check_retirement() {
  using namespace infini::ops;
  using namespace infini::ops::verification::metax_fixture;
  using namespace retirement;
  require(std::atexit(finish) == 0, "cannot register pool shutdown");
  worker = std::thread([] {
    {
      int count = 0;
      check(mcGetDeviceCount(&count));
      require(count == 1, "isolate one device");
      check(mcSetDevice(0));
      Device d(Device::Type::kMetax, 0);
      infini::rt::set_runtime_device_type(d.type());
      Context ctx(d);
      Stream stream;
      ctx.stream = stream.value;
      sdk::Registry registry;
      sdk::register_local_providers(registry);
      registry.freeze();
      Buffer a(std::vector<float>(16, 1)), b(std::vector<float>(16, 2)), y(std::vector<float>(16, 0));
      auto view = [&](Buffer &v) { return Tensor(v.storage.get(), {4, 4}, DataType::kFloat32, d); };
      contracts::Gemm::Args args{view(a), view(b), view(y)};
      auto plan = registry.prepare<contracts::Gemm>(ctx, args, {});
      plan.call(ctx, args);
      check(mcStreamSynchronize(stream.value));
      require(y.matches(std::vector<float>(16, 8)), "incorrect worker GEMM");
    }
    std::unique_lock lock(mutex);
    ready = true;
    cv.notify_one();
    cv.wait(lock, [] { return done; });
  });
  std::unique_lock lock(mutex);
  cv.wait(lock, [] { return ready; });
  return 0;
}

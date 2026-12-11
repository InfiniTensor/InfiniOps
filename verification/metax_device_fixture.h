#pragma once

#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace infini::ops::verification::metax_fixture {

inline void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

inline void check(mcError_t status) { require(status == mcSuccess, mcGetErrorString(status)); }

struct Stream {
  mcStream_t value{};
  Stream() { check(mcStreamCreateWithFlags(&value, mcStreamNonBlocking)); }
  ~Stream() { mcStreamDestroy(value); }
  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;
};

struct Buffer {
  explicit Buffer(const std::vector<float> &initial) : bytes(initial.size() * sizeof(float)) {
    void *ptr = nullptr;
    check(mcMalloc(&ptr, bytes));
    storage.reset(ptr);
    check(mcMemcpy(ptr, initial.data(), bytes, mcMemcpyHostToDevice));
  }

  std::vector<float> read() const {
    std::vector<float> values(bytes / sizeof(float));
    check(mcMemcpy(values.data(), storage.get(), bytes, mcMemcpyDeviceToHost));
    return values;
  }

  bool matches(const std::vector<float> &expected) const {
    if (expected.size() * sizeof(float) != bytes)
      return false;
    const auto actual = read();
    return std::memcmp(actual.data(), expected.data(), bytes) == 0;
  }

  const std::size_t bytes;
  std::unique_ptr<void, decltype(&mcFree)> storage{nullptr, mcFree};
};
} // namespace infini::ops::verification::metax_fixture

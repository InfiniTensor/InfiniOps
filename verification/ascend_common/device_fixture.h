#pragma once

#include <infini/ops/runtime.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace infini::ops::testing::ascend_fixture {

namespace rt = infini::rt::runtime;

inline void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}

inline void check(rt::Error code, const char *message) {
  if (code != rt::kSuccess)
    throw std::runtime_error(std::string(message) + ": " + std::to_string(int(code)));
}

inline Device select_device(int index) {
  infini::rt::set_runtime_device_type(Device::Type::kAscend);
  check(rt::SetDevice(index), "select device");
  int actual = -1;
  check(rt::GetDevice(&actual), "read device");
  require(actual == index, "unexpected physical device");
  return Device(Device::Type::kAscend, index);
}

struct Stream {
  Stream() { check(rt::StreamCreate(&value), "create stream"); }
  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;
  ~Stream() { rt::StreamDestroy(value); }
  rt::Stream value{};
};

template <class T> class Buffer {
  struct Deleter {
    void operator()(void *ptr) const { rt::Free(ptr); }
  };

public:
  Buffer(rt::Stream stream, const std::vector<T> &initial)
      : stream_(stream), count_(initial.size()) {
    void *ptr = nullptr;
    check(rt::Malloc(&ptr, count_ * sizeof(T)), "allocate buffer");
    data_.reset(ptr);
    check(rt::MemcpyAsync(data_.get(), initial.data(), count_ * sizeof(T),
                          rt::kMemcpyHostToDevice, stream_), "upload buffer");
    check(rt::StreamSynchronize(stream_), "finish upload");
  }

  Tensor view(Device device, const Tensor::Shape &shape, DataType type) const {
    return Tensor(data_.get(), shape, type, device);
  }

  std::vector<T> read() const {
    std::vector<T> actual(count_);
    check(rt::MemcpyAsync(actual.data(), data_.get(), count_ * sizeof(T),
                          rt::kMemcpyDeviceToHost, stream_), "download buffer");
    check(rt::StreamSynchronize(stream_), "finish download");
    return actual;
  }

  void compare(const std::vector<T> &expected) const {
    require(expected.size() == count_, "wrong reference buffer size");
    require(read() == expected, "output or input storage differs");
  }

private:
  rt::Stream stream_;
  std::size_t count_;
  std::unique_ptr<void, Deleter> data_;
};

} // namespace infini::ops::testing::ascend_fixture

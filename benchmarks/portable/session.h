#pragma once

#include <infini/ops/testing/runner.h>
#include <infini/rt.h>

// Standalone test processes own their current device until exit.
namespace baseline {
namespace rt = infini::rt::runtime;
using infini::ops::Device;
using infini::ops::testing::Session;

inline void check(rt::Error result, const char *operation) {
  if (result != rt::kSuccess)
    throw std::runtime_error(std::string(operation) + " failed (" +
                             std::to_string(int(result)) + ")");
}

class RuntimeSession final : public Session {
  Device device_;
  rt::Stream stream_{};

public:
  explicit RuntimeSession(int index) : device_(Device::Type::BASELINE_DEVICE, index) {
    infini::rt::set_runtime_device_type(device_.type());
    check(rt::SetDevice(index), "SetDevice");
    check(rt::StreamCreate(&stream_), "StreamCreate");
  }
  ~RuntimeSession() override { rt::StreamDestroy(stream_); }
  Device device() const override { return device_; }
  void *stream() const override { return stream_; }
  std::shared_ptr<void> allocate(std::size_t bytes) override {
    void *ptr = nullptr;
    check(rt::Malloc(&ptr, bytes ? bytes : 1), "Malloc");
    return {ptr, [](void *p) { rt::Free(p); }};
  }
  void upload(void *dst, const void *src, std::size_t bytes) override {
    check(rt::Memcpy(dst, src, bytes, rt::kMemcpyHostToDevice), "upload");
  }
  void download(void *dst, const void *src, std::size_t bytes) override {
    synchronize();
    check(rt::Memcpy(dst, src, bytes, rt::kMemcpyDeviceToHost), "download");
  }
  void synchronize() override { check(rt::StreamSynchronize(stream_), "sync"); }
};

inline std::unique_ptr<Session> open_session(int index) {
  return std::make_unique<RuntimeSession>(index);
}
} // namespace baseline

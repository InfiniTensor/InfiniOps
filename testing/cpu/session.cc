#include <infini/ops/testing/runner.h>
#include <cstring>
namespace infini::ops::testing {
namespace {
class CpuSession final : public Session {
public:
  Device device() const override { return Device(Device::Type::kCpu, 0); }
  void *stream() const override { return nullptr; }
  std::shared_ptr<void> allocate(std::size_t bytes) override {
    return {::operator new(bytes ? bytes : 1), [](void *p) { ::operator delete(p); }};
  }
  void upload(void *dst, const void *src, std::size_t size) override { std::memcpy(dst, src, size); }
  void download(void *dst, const void *src, std::size_t size) override { std::memcpy(dst, src, size); }
  void synchronize() override {}
};
}
std::unique_ptr<Session> make_cpu_session(int index) {
  if (index != 0) throw std::runtime_error("CPU device-index must be 0");
  return std::make_unique<CpuSession>();
}
}

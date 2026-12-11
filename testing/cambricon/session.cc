#include <infini/ops/testing/vendor_sessions.h>
#include <cnrt.h>
namespace infini::ops::testing {
namespace {
void check(cnrtRet_t status) {
  if (status != cnrtSuccess) throw std::runtime_error("CNRT status " + std::to_string(status));
}
class CambriconSession final : public Session {
public:
  explicit CambriconSession(int index) : index_(index) {
    check(cnrtGetDevice(&previous_));
    try { check(cnrtSetDevice(index_)); check(cnrtQueueCreate(&queue_)); }
    catch (...) { cnrtSetDevice(previous_); throw; }
  }
  ~CambriconSession() override {
    if (cnrtSetDevice(index_) != cnrtSuccess || cnrtQueueSync(queue_) != cnrtSuccess ||
        cnrtQueueDestroy(queue_) != cnrtSuccess || cnrtSetDevice(previous_) != cnrtSuccess) std::terminate();
  }
  Device device() const override { return Device(Device::Type::kCambricon, index_); }
  void *stream() const override { return queue_; }
  std::shared_ptr<void> allocate(std::size_t bytes) override {
    check(cnrtSetDevice(index_)); void *data = nullptr; check(cnrtMalloc(&data, bytes ? bytes : 1));
    return {data, [index=index_](void *p) {
      if (cnrtSetDevice(index) != cnrtSuccess || cnrtFree(p) != cnrtSuccess) std::terminate();
    }};
  }
  void upload(void *dst, const void *src, std::size_t bytes) override {
    check(cnrtSetDevice(index_));
    check(cnrtMemcpy(dst, const_cast<void *>(src), bytes, cnrtMemcpyHostToDev));
  }
  void download(void *dst, const void *src, std::size_t bytes) override {
    synchronize(); check(cnrtMemcpy(dst, const_cast<void *>(src), bytes, cnrtMemcpyDevToHost));
  }
  void synchronize() override { check(cnrtSetDevice(index_)); check(cnrtQueueSync(queue_)); }
private:
  int index_, previous_ = 0;
  cnrtQueue_t queue_ = nullptr;
};
}
std::unique_ptr<Session> make_cambricon_session(int index) { return std::make_unique<CambriconSession>(index); }
}

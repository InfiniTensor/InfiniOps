#include <infini/ops/testing/vendor_sessions.h>
#include <acl/acl.h>
namespace infini::ops::testing {
namespace {
void check(aclError status) {
  if (status != ACL_SUCCESS) throw std::runtime_error("ACL status " + std::to_string(status));
}
class AscendSession final : public Session {
public:
  explicit AscendSession(int index) : index_(index) {
    // Initialization is process-wide and may already belong to the embedding
    // application. Never finalize/reset a device owned by another subsystem.
    auto status = aclInit(nullptr);
    if (status != ACL_SUCCESS && status != ACL_ERROR_REPEAT_INITIALIZE) check(status);
    status = aclrtGetCurrentContext(&previous_);
    // A cold process has initialized ACL but has not bound a context yet.
    // This one documented state is expected; every other query error fails.
    if (status == ACL_ERROR_RT_CONTEXT_NULL) previous_ = nullptr;
    else check(status);
    try { check(aclrtCreateContext(&context_, index_)); check(aclrtCreateStream(&stream_)); }
    catch (...) {
      if (context_) aclrtDestroyContext(context_);
      aclrtSetCurrentContext(previous_); throw;
    }
  }
  ~AscendSession() override {
    if (aclrtSetCurrentContext(context_) != ACL_SUCCESS || aclrtSynchronizeStream(stream_) != ACL_SUCCESS ||
        aclrtDestroyStream(stream_) != ACL_SUCCESS || aclrtDestroyContext(context_) != ACL_SUCCESS)
      std::terminate();
    if (previous_ && aclrtSetCurrentContext(previous_) != ACL_SUCCESS) std::terminate();
  }
  Device device() const override { return Device(Device::Type::kAscend, index_); }
  void *stream() const override { return stream_; }
  std::shared_ptr<void> allocate(std::size_t bytes) override {
    check(aclrtSetCurrentContext(context_)); void *data = nullptr;
    check(aclrtMalloc(&data, bytes ? bytes : 1, ACL_MEM_MALLOC_NORMAL_ONLY));
    return {data, [context = context_](void *p) {
      if (aclrtSetCurrentContext(context) != ACL_SUCCESS || aclrtFree(p) != ACL_SUCCESS) std::terminate();
    }};
  }
  void upload(void *dst, const void *src, std::size_t bytes) override {
    check(aclrtSetCurrentContext(context_));
    // Generic fixture storage is pageable. Synchronous H2D safely completes
    // before the provider is submitted on this session's nondefault stream.
    check(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
  }
  void download(void *dst, const void *src, std::size_t bytes) override {
    synchronize(); check(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
  }
  void synchronize() override { check(aclrtSetCurrentContext(context_)); check(aclrtSynchronizeStream(stream_)); }
private:
  int index_;
  aclrtContext previous_ = nullptr, context_ = nullptr;
  aclrtStream stream_ = nullptr;
};
}
std::unique_ptr<Session> make_ascend_session(int index) { return std::make_unique<AscendSession>(index); }
}

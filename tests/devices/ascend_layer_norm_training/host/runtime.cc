// Scripted event intervals exercise the SDK state machine. They have no
// relationship to NPU performance.
#include <infini/rt/extensions.h>
#include <acl/acl.h>
namespace infini::rt {
Device::Type runtime_device_type() { return Device::Type::kAscend; }
namespace runtime {
Error GetDevice(int *device) { *device = 0; return kSuccess; }
Error StreamGetCaptureState(Stream, CaptureState *s) {
  *s = mock_acl::capturing ? CaptureState::Active : CaptureState::Detached;
  return kSuccess;
}
Error EventCreate(Event *e) { *e = new float{}; return kSuccess; }
Error EventDestroy(Event e) { delete static_cast<float *>(e); return kSuccess; }
Error EventRecord(Event e, Stream) {
  *static_cast<float *>(e) = mock_acl::elapsed;
  return kSuccess;
}
Error EventQuery(Event) { return kSuccess; }
bool IsEventNotReady(Error) { return false; }
Error EventElapsedTime(float *ms, Event start, Event end) {
  *ms = *static_cast<float *>(end) - *static_cast<float *>(start);
  return kSuccess;
}
} // namespace runtime
} // namespace infini::rt

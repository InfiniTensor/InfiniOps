#pragma once
#include "../../common/stream_binding.h"
#include "status.h"
#include <memory>

namespace infini::ops::ascend::aclnn {
// CANN 9.1 / 910B2C residual geometry checked by the decode qualification.
// It constrains graph admission only. Other layouts keep their eager path.
inline bool residual_rows(const Tensor &t) {
  return t.ndim() == 2 && t.size(0) >= 1 && t.size(0) <= 4 &&
         t.size(1) == 5120 && t.IsContiguous();
}

// Each Plan in a native graph is owned until graph destruction. An eager
// warmup may be repeated, but it never permits a second live recording.
class DecodeRecording {
  static const std::shared_ptr<int> &thread_key() {
    static thread_local const auto key = std::make_shared<int>();
    return key;
  }
  cann91::Binding binding_;
  std::shared_ptr<int> thread_;
  bool warm_ = false;
  bool recorded_ = false;

 public:
  explicit DecodeRecording(const Context &ctx)
      : binding_(cann91::Binding::current(ctx)), thread_(thread_key()) {}

  static bool active(const Context &ctx) {
    aclmdlRICaptureStatus state{};
    aclmdlRI graph{};
    if (!ctx.stream) return false;
    check(aclmdlRICaptureGetInfo(static_cast<aclrtStream>(ctx.stream), &state, &graph),
          "query ACLNN recording state");
    if (state == ACL_MODEL_RI_CAPTURE_STATUS_NONE) return false;
    if (state != ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE)
      throw std::invalid_argument("invalid Ascend recording state");
    return true;
  }

  bool ready() const {
    aclrtContext current{};
    int32_t id = -1;
    return warm_ && !recorded_ && thread_ == thread_key() && binding_.owner &&
           aclrtGetCurrentContext(&current) == ACL_SUCCESS && current == binding_.owner &&
           aclrtStreamGetId(binding_.stream, &id) == ACL_SUCCESS && id == binding_.stream_id;
  }

  bool begin(const Context &ctx, bool supported = true) {
    if (active(ctx)) {
      if (!supported || !ready())
        throw std::invalid_argument("Ascend recording requires a supported warm binding");
      binding_.validate(ctx);
      recorded_ = true;
      return true;
    }
    warm_ = false;
    if (thread_ != thread_key()) thread_.reset();
    return false;
  }

  void submitted() noexcept { warm_ = !recorded_; }
};
} // namespace infini::ops::ascend::aclnn

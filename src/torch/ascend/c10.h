#ifndef INFINI_OPS_TORCH_ASCEND_C10_H_
#define INFINI_OPS_TORCH_ASCEND_C10_H_

#include <Python.h>
#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <cstdint>
#include <cstdio>
#include <exception>

#include "torch/c10.h"

// Exported torch_npu op-plugin API, declared in op_api_common_base.h.
// OptionsManager::GetTaskQueueEnable itself is hidden in some binary wheels.
uint32_t OpApiGetTaskQueueEnable();

namespace infini::ops {

template <>
struct C10<Device::Type::kAscend> {
  static constexpr Device::Type kDeviceType = Device::Type::kAscend;

  class StreamGuard {
   public:
    explicit StreamGuard(c10_npu::NPUStream stream)
        : stream_{stream},
          guard_{stream},
          flush_host_queue_{OpApiGetTaskQueueEnable() != 0} {}

    ~StreamGuard() noexcept(false) {
      if (!flush_host_queue_) return;
      const auto submit_pending_tasks = [&] {
        // stream() waits for host submission, not device completion. Native
        // providers may consume this result immediately after this scope.
        TORCH_CHECK(stream_.stream() != nullptr,
                    "Failed to submit pending NPU host tasks");
      };
      if (std::uncaught_exceptions() == 0) {
        submit_pending_tasks();
      } else {
        try {
          submit_pending_tasks();
        } catch (...) {
          std::fputs(
              "Failed to drain NPU host tasks during exception cleanup\n",
              stderr);
        }
      }
    }

   private:
    c10_npu::NPUStream stream_;
    c10_npu::NPUStreamGuard guard_;
    bool flush_host_queue_;
  };

  static c10_npu::NPUStream GetStreamFromExternal(void* stream,
                                                  int device_index) {
    TORCH_CHECK(Py_IsInitialized(),
                "Ascend ATen provider requires an initialized Python "
                "interpreter and imported torch_npu module");
    const auto device = static_cast<c10::DeviceIndex>(device_index);
    // InfiniRT activates ACL directly; align torch_npu's cached device first.
    int32_t current = -1;
    TORCH_CHECK(aclrtGetDevice(&current) == ACL_ERROR_NONE &&
                    c10_npu::SetDevice(current) == ACL_ERROR_NONE,
                "Failed to synchronize the current ACL and Torch NPU device");
    // Keep Torch-owned streams in their original queue domain. Rewrapping
    // them as external streams loses the backend's host-queue association.
    const auto default_stream = c10_npu::getDefaultNPUStream(device);
    if (stream == nullptr || stream == default_stream.stream(false)) {
      return default_stream;
    }
    const auto current_stream = c10_npu::getCurrentNPUStream(device);
#if defined(INFINI_OPS_TORCH_NPU_NO_EXTERNAL_STREAM)
    // torch_npu lacks getStreamFromExternal: keep ATen on Torch's current
    // stream. TorchStreamGuard synchronizes InfiniRT's ACL stream before the
    // ATen call and drains Torch's stream after it.
    return current_stream;
#else
    if (stream == current_stream.stream(false)) {
      // Legacy SDKs have no public ownership query. Compare identities only
      // for the current stream, keeping an already external stream guarded.
      const auto wrapped = c10_npu::getStreamFromExternal(
          reinterpret_cast<aclrtStream>(stream), device);
      if (current_stream.id() != wrapped.id()) {
        return current_stream;
      }
    }
    // Native runtime submissions cannot observe Torch's pending host tasks.
    TORCH_CHECK(OpApiGetTaskQueueEnable() == 0,
                "Ascend external streams require TASK_QUEUE_ENABLE=0 before "
                "importing torch_npu");
    return c10_npu::getStreamFromExternal(reinterpret_cast<aclrtStream>(stream),
                                          device);
#endif
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_TORCH_ASCEND_C10_H_

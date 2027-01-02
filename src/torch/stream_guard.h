#ifndef INFINI_OPS_TORCH_STREAM_GUARD_H_
#define INFINI_OPS_TORCH_STREAM_GUARD_H_

#include "torch/c10.h"

#ifdef WITH_NVIDIA
#include "torch/nvidia/c10.h"
#endif

#ifdef WITH_CAMBRICON
#include "torch/cambricon/c10.h"
#endif

#ifdef WITH_ASCEND
#include "torch/ascend/c10.h"
#endif

#ifdef WITH_METAX
#include "torch/metax/c10.h"
#endif

#ifdef WITH_MOORE
#include "torch/moore/c10.h"
#endif

#ifdef WITH_ILUVATAR
#include "torch/iluvatar/c10.h"
#endif

#ifdef WITH_HYGON
#include "torch/hygon/c10.h"
#endif

#ifdef WITH_THEAD
#include "torch/thead/c10.h"
#endif

#ifdef WITH_MARS
#include "torch/mars/c10.h"
#endif

namespace infini::ops {

template <Device::Type kDev>
class TorchStreamGuard {
 public:
  TorchStreamGuard(void* stream, int device_index)
      : guard_{C10<kDev>::GetStreamFromExternal(stream, device_index)} {}

 private:
  typename C10<kDev>::StreamGuard guard_;
};

template <>
class TorchStreamGuard<Device::Type::kCpu> {
 public:
  TorchStreamGuard(void*, int) {}
};

#ifdef WITH_ASCEND
#if defined(INFINI_OPS_TORCH_NPU_NO_EXTERNAL_STREAM)
template <>
class TorchStreamGuard<Device::Type::kAscend> {
 public:
  TorchStreamGuard(void* stream, int device_index)
      : device_index_{device_index} {
    TORCH_CHECK(Py_IsInitialized(),
                "Ascend ATen provider requires an initialized Python "
                "interpreter and imported torch_npu module");
    const auto device = static_cast<c10::DeviceIndex>(device_index);
    int32_t current = -1;
    TORCH_CHECK(aclrtGetDevice(&current) == ACL_ERROR_NONE &&
                    c10_npu::SetDevice(current) == ACL_ERROR_NONE,
                "Failed to synchronize the current ACL and Torch NPU device");
    (void)device;
    // InfiniRT enqueues on its own ACL stream; wait for it before ATen reads
    // its buffers on Torch's current NPU stream.
    if (stream != nullptr) {
      TORCH_CHECK(aclrtSynchronizeStream(static_cast<aclrtStream>(stream)) ==
                      ACL_ERROR_NONE,
                  "Failed to synchronize InfiniRT ACL stream before ATen op");
    }
  }

  ~TorchStreamGuard() noexcept(false) {
    auto stream = c10_npu::getCurrentNPUStream(device_index_);
    // stream() drains Torch's pending host task queue; the ACL wait ensures
    // subsequent InfiniRT kernels see the ATen result.
    auto* raw = static_cast<aclrtStream>(stream.stream());
    if (raw != nullptr) {
      TORCH_CHECK(aclrtSynchronizeStream(raw) == ACL_ERROR_NONE,
                  "Failed to synchronize Torch NPU stream after ATen op");
    }
  }

 private:
  c10::DeviceIndex device_index_{0};
};
#endif
#endif

}  // namespace infini::ops

#endif  // INFINI_OPS_TORCH_STREAM_GUARD_H_

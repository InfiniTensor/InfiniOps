// Keep backend stream headers out of the operator translation units. In
// particular DTK exposes HIP streams to ATen as CUDA streams, while the
// InfiniRT configuration may itself include CUDA compatibility headers.
#include <c10/core/StreamGuard.h>
#include <cstdint>
#include <stdexcept>

#if defined(INFINIOPS_ATEN_CUBLAS)
#include <c10/cuda/CUDAStream.h>
#ifdef INFINIOPS_ATEN_CUDA_INIT
#include <c10/cuda/CUDAGraphsC10Utils.h>
#endif
#elif defined(INFINIOPS_ATEN_HIP_STREAM)
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#elif defined(INFINIOPS_ATEN_MCBLAS)
#include <mcblas/mcblas.h>
namespace at::cuda { mcblasHandle_t getCurrentCUDABlasHandle(); }
#elif defined(INFINIOPS_ATEN_NPU_VIEWS)
#include <torch_npu/csrc/core/npu/NPUStream.h>
#elif defined(INFINIOPS_ATEN_MLU_STREAM)
#include <framework/core/MLUStream.h>
#endif

namespace infini::ops::aten_ops {
#ifdef INFINIOPS_ATEN_CUDA_INIT
bool cuda_stream_detached() {
  return c10::cuda::currentStreamCaptureStatusMayInitCtx() == c10::cuda::CaptureStatus::None;
}
#endif
#ifdef INFINIOPS_ATEN_HIP_STREAM
bool owns_hip_stream(void *stream, c10::DeviceIndex index) {
  hipDevice_t owner = -1;
  return hipStreamGetDevice(static_cast<hipStream_t>(stream), &owner) == hipSuccess && owner == index;
}
#endif

// The caller validates the active device and stream before installing the
// guard. The imported handle is borrowed and never cached by InfiniOps.
void bind_stream(c10::OptionalStreamGuard &guard, void *handle, c10::DeviceIndex index) {
#if defined(INFINIOPS_ATEN_CUBLAS)
  guard.reset_stream(c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(handle), index));
#elif defined(INFINIOPS_ATEN_HIP_STREAM)
  guard.reset_stream(c10::hip::getStreamFromExternalMasqueradingAsCUDA(
      static_cast<hipStream_t>(handle), index).unwrap());
#elif defined(INFINIOPS_ATEN_MCBLAS)
  // MACA's ATen build uses the external stream address as the CUDA
  // StreamId, but its toolkit omits the CUDA compatibility headers.
  // Require the actual queue to round-trip through the same stream-local
  // BLAS accessor as the native kernels before submitting any work.
  guard.reset_stream(c10::Stream(c10::Stream::UNSAFE, c10::Device(c10::kCUDA, index),
                                reinterpret_cast<std::intptr_t>(handle)));
  mcStream_t active{};
  if (mcblasGetStream(at::cuda::getCurrentCUDABlasHandle(), &active) != MCBLAS_STATUS_SUCCESS ||
      active != handle)
    throw std::runtime_error("MACA could not bind the requested ATen stream");
#elif defined(INFINIOPS_ATEN_NPU_VIEWS)
  guard.reset_stream(c10_npu::getStreamFromExternal(static_cast<aclrtStream>(handle), index));
#elif defined(INFINIOPS_ATEN_MLU_STREAM)
  guard.reset_stream(torch_mlu::getStreamFromExternal(static_cast<cnrtQueue_t>(handle), index));
#else
  throw std::invalid_argument("CPU execution has no external stream");
#endif
}

#ifdef INFINIOPS_ATEN_NPU_VIEWS
// Native consumers bypass ATen's host launch queue. Flush submission on
// this stream before restoring the caller's stream, without waiting for
// device execution. Do not drain unrelated streams.
void flush_submissions() {
  (void)c10_npu::getCurrentNPUStream().stream(/*need_empty=*/true);
}
#endif
} // namespace infini::ops::aten_ops

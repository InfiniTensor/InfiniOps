#include "../training_backend.h"
#include "../plan_metadata.h"
#include "../../../common/cuda_style/paged_attention/submit.cuh"

namespace infini::ops::cuda_style::paged {
namespace {
struct Native : nvidia_training::Backend {
  using Half = __half;
  __device__ static float down(float x, int n) { return __shfl_down_sync(0xffffffffu, x, n); }
  __device__ static float first(float x) { return __shfl_sync(0xffffffffu, x, 0); }
};
} // namespace

template<> bool Runtime<Native::device>::current(const Context &ctx, Owner &owner) {
  CUcontext current = nullptr;
  CUdevice device = -1;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current ||
      cuCtxGetDevice(&device) != CUDA_SUCCESS || device != ctx.device.index() ||
      !nvidia::PlanMetadata::matches(current, static_cast<Native::Stream>(ctx.stream)) ||
      cuCtxGetId(current, &owner.id) != CUDA_SUCCESS) return false;
  owner.context = current;
  return true;
}

template<> bool Runtime<Native::device>::capture_safe() { return true; }

template<> void Runtime<Native::device>::attention(const Context &ctx, const Layout &g,
                                                    Inputs x, DataType dtype) {
  submit<Native>(ctx, g, x, dtype);
}

template<> void Runtime<Native::device>::write(const Context &ctx, const Write::Args &a) {
  submit_write<Native>(ctx, a);
}

namespace {
void register_provider(sdk::Registry &r) {
  add<Write, Native::device>(r, "nvidia.cuda.paged_write");
  add<Prefill, Native::device>(r, "nvidia.cuda.paged_prefill");
  add<Decode, Native::device>(r, "nvidia.cuda.paged_decode");
}
} // namespace
} // namespace infini::ops::cuda_style::paged

INFINIOPS_REGISTER_PROVIDER_SET(nvidia_cuda_paged_attention, infini::ops::cuda_style::paged::register_provider)

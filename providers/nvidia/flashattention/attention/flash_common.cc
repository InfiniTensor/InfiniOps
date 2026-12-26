#include "flash_common.h"
#include "flash_limits.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "infini_flash_cuda.h"

namespace infini::ops::nvidia_flashattention {

DeviceScope::DeviceScope(int device) {
  INFINI_FLASH_CUDA_CHECK(cudaGetDevice(&previous));
  INFINI_FLASH_CUDA_CHECK(cudaSetDevice(device));
}

DeviceScope::~DeviceScope() { cudaSetDevice(previous); }

bool plain_layout(Tensor t, int dimensions) {
  if (dimensions < 1 || dimensions > 4 || t.ndim() != dimensions ||
      t.stride(-1) != 1)
    return false;
  std::array<int, 4> axes{};
  int count = 0;
  for (int axis = 0; axis < dimensions; ++axis) {
    if (t.size(axis) <= 0 ||
        t.size(axis) > kMaxLength ||
        t.stride(axis) < 0)
      return false;
    // A singleton is never indexed away from zero, including LM unsqueeze
    // views with stride zero. Other zero-stride axes must still be rejected.
    if (t.size(axis) != 1) axes[count++] = axis;
  }
  std::sort(axes.begin(), axes.begin() + count,
            [&](int a, int b) { return t.stride(a) < t.stride(b); });
  std::size_t extent = 1;
  for (int index = 0; index < count; ++index) {
    const auto axis = axes[index];
    const auto size = static_cast<std::size_t>(t.size(axis));
    const auto stride = static_cast<std::size_t>(t.stride(axis));
    if (stride < extent ||
        (size - 1) >
            (std::numeric_limits<std::size_t>::max() - extent) / stride)
      return false;
    extent += (size - 1) * stride;
  }
  return true;
}

bool vector_aligned(Tensor t) {
  if (t.data() && reinterpret_cast<std::uintptr_t>(t.data()) % 16) return false;
  for (int axis = 0; axis < t.ndim() - 1; ++axis)
    if (t.size(axis) > 1 && t.stride(axis) % 8) return false;
  return true;
}

#define DECLARE_FLASH_LAUNCHES(prefix, dimension, Params)                         \
  void prefix##_##dimension##_fp16_false(infini_ops_flash::Params&, \
                                         cudaStream_t);                   \
  void prefix##_##dimension##_fp16_true(infini_ops_flash::Params&,  \
                                        cudaStream_t);                    \
  void prefix##_##dimension##_bf16_false(infini_ops_flash::Params&, \
                                         cudaStream_t);                   \
  void prefix##_##dimension##_bf16_true(infini_ops_flash::Params&,  \
                                        cudaStream_t)

DECLARE_FLASH_LAUNCHES(launch, 32, Flash_fwd_params);
DECLARE_FLASH_LAUNCHES(launch, 64, Flash_fwd_params);
DECLARE_FLASH_LAUNCHES(launch, 96, Flash_fwd_params);
DECLARE_FLASH_LAUNCHES(launch, 128, Flash_fwd_params);
DECLARE_FLASH_LAUNCHES(launch, 192, Flash_fwd_params);
DECLARE_FLASH_LAUNCHES(launch, 256, Flash_fwd_params);
DECLARE_FLASH_LAUNCHES(launch_varlen, 32, Flash_fwd_params);
DECLARE_FLASH_LAUNCHES(launch_varlen, 64, Flash_fwd_params);
DECLARE_FLASH_LAUNCHES(launch_varlen, 96, Flash_fwd_params);
DECLARE_FLASH_LAUNCHES(launch_varlen, 128, Flash_fwd_params);
DECLARE_FLASH_LAUNCHES(launch_varlen, 192, Flash_fwd_params);
DECLARE_FLASH_LAUNCHES(launch_varlen, 256, Flash_fwd_params);
#ifdef INFINIOPS_NVIDIA_FLASH_TRAINING
DECLARE_FLASH_LAUNCHES(launch_backward, 32, Flash_bwd_params);
DECLARE_FLASH_LAUNCHES(launch_backward, 64, Flash_bwd_params);
DECLARE_FLASH_LAUNCHES(launch_backward, 96, Flash_bwd_params);
DECLARE_FLASH_LAUNCHES(launch_backward, 128, Flash_bwd_params);
DECLARE_FLASH_LAUNCHES(launch_backward, 192, Flash_bwd_params);
DECLARE_FLASH_LAUNCHES(launch_backward, 256, Flash_bwd_params);
#endif
#undef DECLARE_FLASH_LAUNCHES

#ifndef INFINIOPS_NVIDIA_FLASH_RESTRICTED
#define FLASH_LAUNCH_CASE(prefix, dimension)          \
  case dimension:                                     \
    if (p.is_bf16) {                                  \
      if (p.is_causal)                                \
        prefix##_##dimension##_bf16_true(p, stream);  \
      else                                            \
        prefix##_##dimension##_bf16_false(p, stream); \
    } else {                                          \
      if (p.is_causal)                                \
        prefix##_##dimension##_fp16_true(p, stream);  \
      else                                            \
        prefix##_##dimension##_fp16_false(p, stream); \
    }                                                 \
    break

void launch_splitkv(infini_ops_flash::Flash_fwd_params& p, cudaStream_t stream) {
  switch (p.d_rounded) {
    FLASH_LAUNCH_CASE(launch, 32);
    FLASH_LAUNCH_CASE(launch, 64);
    FLASH_LAUNCH_CASE(launch, 96);
    FLASH_LAUNCH_CASE(launch, 128);
    FLASH_LAUNCH_CASE(launch, 192);
    FLASH_LAUNCH_CASE(launch, 256);
    default:
      throw std::logic_error("unsupported native Flash head dimension");
  }
}

void launch_varlen(infini_ops_flash::Flash_fwd_params& p, cudaStream_t stream) {
  switch (p.d_rounded) {
    FLASH_LAUNCH_CASE(launch_varlen, 32);
    FLASH_LAUNCH_CASE(launch_varlen, 64);
    FLASH_LAUNCH_CASE(launch_varlen, 96);
    FLASH_LAUNCH_CASE(launch_varlen, 128);
    FLASH_LAUNCH_CASE(launch_varlen, 192);
    FLASH_LAUNCH_CASE(launch_varlen, 256);
    default:
      throw std::logic_error("unsupported native Flash head dimension");
  }
}
#ifdef INFINIOPS_NVIDIA_FLASH_TRAINING
void launch_backward(infini_ops_flash::Flash_bwd_params& p, cudaStream_t stream) {
  switch (p.d_rounded) {
    FLASH_LAUNCH_CASE(launch_backward, 32);
    FLASH_LAUNCH_CASE(launch_backward, 64);
    FLASH_LAUNCH_CASE(launch_backward, 96);
    FLASH_LAUNCH_CASE(launch_backward, 128);
    FLASH_LAUNCH_CASE(launch_backward, 192);
    FLASH_LAUNCH_CASE(launch_backward, 256);
    default:
      throw std::logic_error("unsupported native Flash head dimension");
  }
}
#endif
#undef FLASH_LAUNCH_CASE
#else
// Use the same generated variants for qualification and dispatch.
bool built_variant(int bin, DataType dtype) {
#define INFINI_FLASH_VARIANT(dim, kind, bf)                                    \
  if (bin == dim && dtype == (bf ? DataType::kBFloat16 : DataType::kFloat16)) \
    return true;
#include "flash_variants.inc"
#undef INFINI_FLASH_VARIANT
  return false;
}

#define INFINI_FLASH_LAUNCH(prefix, dim, kind, bf)              \
  if (p.d_rounded == dim && p.is_bf16 == bf) {                  \
    if (p.is_causal) prefix##_##dim##_##kind##_true(p, stream); \
    else prefix##_##dim##_##kind##_false(p, stream);            \
    return;                                                     \
  }

void launch_splitkv(infini_ops_flash::Flash_fwd_params& p, cudaStream_t stream) {
#define INFINI_FLASH_VARIANT(dim, kind, bf) INFINI_FLASH_LAUNCH(launch, dim, kind, bf)
#include "flash_variants.inc"
#undef INFINI_FLASH_VARIANT
  throw std::logic_error("native Flash KV specialization not built");
}

void launch_varlen(infini_ops_flash::Flash_fwd_params& p, cudaStream_t stream) {
#define INFINI_FLASH_VARIANT(dim, kind, bf) INFINI_FLASH_LAUNCH(launch_varlen, dim, kind, bf)
#include "flash_variants.inc"
#undef INFINI_FLASH_VARIANT
  throw std::logic_error("native Flash varlen specialization not built");
}
#ifdef INFINIOPS_NVIDIA_FLASH_TRAINING
void launch_backward(infini_ops_flash::Flash_bwd_params& p, cudaStream_t stream) {
#define INFINI_FLASH_VARIANT(dim, kind, bf) INFINI_FLASH_LAUNCH(launch_backward, dim, kind, bf)
#include "flash_variants.inc"
#undef INFINI_FLASH_VARIANT
  throw std::logic_error("native Flash backward specialization not built");
}
#endif
#undef INFINI_FLASH_LAUNCH
#endif

}  // namespace infini::ops::nvidia_flashattention

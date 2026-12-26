#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include "../../cuda/common/checked_context.cuh"
#include "../../../common/aten/tensor_view.h"

#include <ATen/ops/_flash_attention_forward.h>
#include <ATen/ops/_scaled_dot_product_flash_attention.h>
#include <cmath>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

static_assert(_GLIBCXX_USE_CXX11_ABI == 1, "the pinned torch wheel requires the C++11 ABI");

namespace {
using namespace infini::ops;
using Op = contracts::FlashAttnVarlenFunc;

// All addresses are current bindings. Null addresses are permitted during
// metadata-only qualification, never when submitting a Plan.
bool packed(const Tensor &t, unsigned alignment) {
  return t.IsContiguous() && t.numel() <= INT32_MAX &&
         reinterpret_cast<std::uintptr_t>(t.data()) % alignment == 0;
}

Support environment(const Context &ctx) {
  if (ctx.device.index() > std::numeric_limits<c10::DeviceIndex>::max())
    return Support::No("ATen CUDA device index out of range");
  if (ctx.stream == CU_STREAM_LEGACY || ctx.stream == CU_STREAM_PER_THREAD)
    return Support::No("ATen CUDA requires a real external stream or nullptr");
  CUcontext owner = nullptr;
  auto valid = nvidia::checked_context(ctx, owner);
  if (!valid) return valid;
  CUstreamCaptureStatus status;
  const auto rc = cuStreamIsCapturing(static_cast<CUstream>(ctx.stream), &status);
  if (rc != CUDA_SUCCESS && rc != CUDA_ERROR_STREAM_CAPTURE_IMPLICIT)
    throw std::runtime_error("FlashAttention CUDA stream query failed");
  if (rc == CUDA_ERROR_STREAM_CAPTURE_IMPLICIT || status != CU_STREAM_CAPTURE_STATUS_NONE)
    return Support::No("ATen CUDA FlashAttention requires a non-capturing stream");

  // ATen's allocator is device-indexed. Do not let a secondary CUDA
  // context on that same ordinal use blocks from the primary context.
  const auto ordinal = static_cast<CUdevice>(ctx.device.index());
  unsigned flags = 0;
  int active = 0;
  if (cuDevicePrimaryCtxGetState(ordinal, &flags, &active) != CUDA_SUCCESS)
    throw std::runtime_error("FlashAttention primary context query failed");
  if (!active) return Support::No("ATen CUDA requires an active primary context");
  CUcontext primary = nullptr;
  if (cuDevicePrimaryCtxRetain(&primary, ordinal) != CUDA_SUCCESS)
    throw std::runtime_error("FlashAttention primary context retain failed");
  if (cuDevicePrimaryCtxRelease(ordinal) != CUDA_SUCCESS)
    throw std::runtime_error("FlashAttention primary context release failed");
  if (owner != primary) return Support::No("ATen CUDA requires the primary context");
  int major = 0, minor = 0;
  if (cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, ordinal) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, ordinal) != CUDA_SUCCESS)
    throw std::runtime_error("FlashAttention capability query failed");
  if (major != 8 || minor != 0) return Support::No("ATen FlashAttention qualified on SM80");
  return Support::Yes();
}

template<bool Dense>
struct Plan final : sdk::Implementation<Op> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &attrs) {
    if (a.block_table || a.alibi_slopes || attrs.window_size[0] != -1 || attrs.window_size[1] != -1)
      return Support::No("ATen FlashAttention requires full packed sequences");
    if (a.q.dtype() != DataType::kBFloat16 || a.q.size(1) != a.k.size(1) ||
        a.q.size(2) % 8 || a.q.size(2) > 128 ||
        a.q.size(1) > 65535 || a.cu_seqlens_q.numel() > 65536 ||
        attrs.max_seqlen_q > 65536 || attrs.max_seqlen_k > 65536 ||
        (attrs.softmax_scale && std::abs(*attrs.softmax_scale) > std::numeric_limits<float>::max()))
      return Support::No("ATen FlashAttention requires bounded BF16 MHA with aligned head width");
    if (!packed(a.q, 16) || !packed(a.k, 16) || !packed(a.v, 16) || !packed(a.out, 16) ||
        !packed(a.cu_seqlens_q, 4) || !packed(a.cu_seqlens_k, 4) ||
        (a.softmax_lse && !packed(*a.softmax_lse, 4)))
      return Support::No("ATen FlashAttention requires aligned contiguous storage");
    if constexpr (Dense) {
      // A legal two-entry prefix can only be [0,total]. Equal tensor
      // lengths alone would not prove this for a batch of packed sequences.
      if (a.cu_seqlens_q.numel() != 2 || a.softmax_lse ||
          a.q.size(0) != a.k.size(0) || std::size_t(attrs.max_seqlen_q) != a.q.size(0) ||
          std::size_t(attrs.max_seqlen_k) != a.k.size(0))
        return Support::No("ATen dense inference requires one full equal-length sequence");
    }
    return environment(ctx);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    const auto index = static_cast<c10::DeviceIndex>(ctx.device.index());
    const auto stream = ctx.stream
        ? c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(ctx.stream), index)
        : c10::cuda::getDefaultCUDAStream(index);
    const c10::cuda::CUDAStreamGuard guard(stream);
    const c10::InferenceMode inference;
    const c10::Device device(c10::kCUDA, index);
    const auto q = aten::borrowed_view(a.q, device);
    const auto k = aten::borrowed_view(a.k, device);
    const auto v = aten::borrowed_view(a.v, device);
    auto out = aten::borrowed_view(a.out, device);
    if constexpr (Dense) {
      auto view = [](const at::Tensor &t) { return t.unsqueeze(0).transpose(1, 2); };
      const auto result = at::_scaled_dot_product_flash_attention(
          view(q), view(k), view(v), 0., attrs.causal, false, attrs.softmax_scale);
      view(out).copy_(std::get<0>(result));
    } else {
      const auto cu_q = aten::borrowed_view(a.cu_seqlens_q, device);
      const auto cu_k = aten::borrowed_view(a.cu_seqlens_k, device);
      const auto result = at::_flash_attention_forward(
          q, k, v, cu_q, cu_k, attrs.max_seqlen_q, attrs.max_seqlen_k,
          0., attrs.causal, false, attrs.softmax_scale);
      out.copy_(std::get<0>(result));
      if (a.softmax_lse)
        aten::borrowed_view(*a.softmax_lse, device).copy_(std::get<1>(result));
    }
  }
};

struct nvidia_torch_cuda_flash_attention {
  static void publish(sdk::Registry &registry);
};

void nvidia_torch_cuda_flash_attention::publish(sdk::Registry &registry) {
  // Keep the primary and every explicitly pinned ID authoritative. Dense
  // inference has different NaN/Inf conventions, so require explicit opt-in.
  sdk::Provider<Op> dense{"nvidia.torch_cuda.flash_attn_dense", Op::hash, Plan<true>::supports,
      [](const Context &, const Op::Args &, const Op::Attrs &) {
        return std::make_unique<Plan<true>>();
      }, Device::Type::kNvidia};
  // An aligned immediate binding may become unaligned on reuse.
  registry.add_binding_limited_variant<Op>(std::move(dense));
  // A packed forward with LSE could otherwise enable a training path with
  // an unrelated (and potentially much slower) VJP. Require explicit pairing.
  registry.add_binding_limited_variant<Op>({"nvidia.torch_cuda.flash_attn_varlen_func", Op::hash, Plan<false>::supports,
      [](const Context &, const Op::Args &, const Op::Attrs &) {
        return std::make_unique<Plan<false>>();
      }, Device::Type::kNvidia});
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_torch_cuda_flash_attention)

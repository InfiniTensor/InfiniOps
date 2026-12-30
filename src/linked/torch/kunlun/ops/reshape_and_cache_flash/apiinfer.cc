#include "linked/torch/kunlun/ops/reshape_and_cache_flash/apiinfer.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "base/reshape_and_cache_flash.h"
#include "linked/torch/kunlun/cache_layout.h"
#include "native/kunlun/launch2_declarations.h"
#include "native/kunlun/scratch_cache.h"

// Vendor `libapiinfer.so` (xflashinfer_ops package) exposes
// `infer_ops::reshape_and_cache` for 16-bit paged KV caches. No `infer_ops`
// header ships in the package, so declare the template signature resolved
// from the linked library. Trailing stride arguments are passed as zero to
// select the vendor's default head-major paged-cache layout.
#include <xpu/refactor/context/newcontext.h>
#include <xpu/refactor/core/dtype.h>

namespace infer_ops {

// ABI 11-15: the entry carries six trailing layout-stride arguments
// (cache stride, token stride and head stride for key/value). These are
// declared from the exported template symbol and validated at configure
// time by the linked required_symbols.
template <typename T, typename TID>
int reshape_and_cache(baidu::xpu::api::Context* ctx, const T* k, const T* v,
                      T* k_cache, T* v_cache, TID* slot_mapping,
                      std::int64_t num_tokens, std::int64_t num_blocks,
                      std::int64_t num_heads, std::int64_t k_head_size,
                      std::int64_t v_head_size, std::int64_t block_size,
                      std::int64_t k_cache_stride, std::int64_t v_cache_stride,
                      std::int64_t k_token_stride, std::int64_t v_token_stride,
                      std::int64_t k_head_stride, std::int64_t v_head_stride);

}  // namespace infer_ops

namespace infini::ops {

namespace {

// Passing zero for all six trailing ABI 11-15 stride arguments selects the
// vendor's default head-major paged-cache addressing used by the HND view
// gated in supports(). Passing non-zero strides tripped a 64+ token decode
// mismatch in the qwen3.8 integration; with no shipped infer_ops header this
// default is part of the linked symbol contract exercised by the HND tests.
constexpr std::int64_t kVendorDefaultStride = 0;

baidu::xpu::api::Context* ReshapeVendorContext() {
  thread_local baidu::xpu::api::Context* ctx = nullptr;
  if (ctx == nullptr) {
    ctx = baidu::xpu::api::create_context();
  }
  return ctx;
}

}  // namespace

bool Operator<ReshapeAndCacheFlash, Device::Type::kKunlun, 16>::capture_safe()
    const {
  return true;
}

bool Operator<ReshapeAndCacheFlash, Device::Type::kKunlun, 16>::supports(
    const Tensor& key, const Tensor& value, const Tensor& slots,
    const Tensor& k_scale, const Tensor& v_scale, const std::string& mode,
    const Tensor& key_cache, const Tensor& value_cache) {
  // The vendor kernel only instantiates 16-bit types and addresses caches in
  // dense head-major layout. Reject MLA latent pairs as well: the base
  // supports() contract restricts Kunlun to matching key/value head sizes.
  return ReshapeAndCacheFlash::supports(key, value, slots, k_scale, v_scale,
                                        mode, key_cache, value_cache) &&
         (key.dtype() == DataType::kBFloat16 ||
          key.dtype() == DataType::kFloat16) &&
         kunlun_layout::HeadMajorDenseCache(key_cache) &&
         kunlun_layout::HeadMajorDenseCache(value_cache);
}

void Operator<ReshapeAndCacheFlash, Device::Type::kKunlun, 16>::operator()(
    const Tensor key, const Tensor value, const Tensor slots,
    const Tensor /*k_scale*/, const Tensor /*v_scale*/,
    const std::string /*kv_cache_dtype*/, Tensor key_cache,
    Tensor value_cache) const {
  if (num_tokens_ == 0) {
    return;
  }

  assert((key.dtype() == DataType::kBFloat16 ||
          key.dtype() == DataType::kFloat16) &&
         "kunlun reshape_and_cache requires 16-bit key/value dtypes");
  assert(key.shape() == value.shape() &&
         "kunlun reshape_and_cache requires matching key/value shapes");
  assert(key.stride(2) == 1 && value.stride(2) == 1 &&
         "kunlun reshape_and_cache requires contiguous head dimensions");
  assert(kunlun_layout::HeadMajorDenseCache(key_cache) &&
         kunlun_layout::HeadMajorDenseCache(value_cache) &&
         "kunlun reshape_and_cache requires dense head-major caches");

  void* slots_raw = kunlun_scratch::Acquire(
      stream_ ? stream_ : nullptr, sizeof(int) * num_tokens_, "rac_slots");
  if (slots_raw == nullptr) {
    throw std::runtime_error(
        "kunlun reshape_and_cache slot buffer allocation failed");
  }
  int* slots_dev = static_cast<int*>(slots_raw);
  kunlun_launch::LaunchNarrowI64ToI32(slots_dev, slots.data(), num_tokens_,
                                      stream_);

  // Split or padded fused-QKV views are compacted on-device so the vendor
  // kernel reads dense [tokens, heads, dim] rows. LaunchCopy runs on the
  // caller's stream, which keeps the staging buffer ordered with the vendor
  // submission.
  const char* key_ptr = static_cast<const char*>(key.data());
  const char* value_ptr = static_cast<const char*>(value.data());
  const bool key_dense = kunlun_layout::DenseRows3D(key);
  const bool value_dense = kunlun_layout::DenseRows3D(value);
  if (!key_dense || !value_dense) {
    const int64_t tokens = key.size(0);
    const int64_t kv_heads = key.size(1);
    const int64_t dim = key.size(2);
    const int64_t elems_per_tensor = tokens * kv_heads * dim;
    const int64_t total_elems = 2 * elems_per_tensor;
    void* staging_raw =
        kunlun_scratch::Acquire(stream_ ? stream_ : nullptr,
                                total_elems * sizeof(uint16_t), "rac_staging");
    if (staging_raw == nullptr) {
      throw std::runtime_error(
          "kunlun reshape_and_cache staging allocation failed");
    }
    auto* staging = static_cast<uint16_t*>(staging_raw);
    const long long shape[3] = {tokens, kv_heads, dim};
    const long long out_strides[3] = {kv_heads * dim, dim, 1};
    if (!key_dense) {
      const long long in_strides[3] = {static_cast<long long>(key.strides()[0]),
                                       static_cast<long long>(key.strides()[1]),
                                       1};
      kunlun_launch::LaunchCopy(sizeof(uint16_t), staging, key.data(), 3, shape,
                                in_strides, out_strides, elems_per_tensor,
                                stream_ ? stream_ : nullptr);
      key_ptr = static_cast<const char*>(staging_raw);
    }
    if (!value_dense) {
      const long long in_strides[3] = {
          static_cast<long long>(value.strides()[0]),
          static_cast<long long>(value.strides()[1]), 1};
      uint16_t* value_staging = staging + elems_per_tensor;
      kunlun_launch::LaunchCopy(sizeof(uint16_t), value_staging, value.data(),
                                3, shape, in_strides, out_strides,
                                elems_per_tensor, stream_ ? stream_ : nullptr);
      value_ptr = reinterpret_cast<const char*>(value_staging);
    }
  }

  baidu::xpu::api::Context* ctx = ReshapeVendorContext();
  ctx->set_stream(stream_);

  int rc;
  if (key.dtype() == DataType::kBFloat16) {
    rc = infer_ops::reshape_and_cache<bfloat16, int>(
        ctx, reinterpret_cast<const bfloat16*>(key_ptr),
        reinterpret_cast<const bfloat16*>(value_ptr),
        static_cast<bfloat16*>(key_cache.data()),
        static_cast<bfloat16*>(value_cache.data()), slots_dev,
        static_cast<std::int64_t>(num_tokens_),
        static_cast<std::int64_t>(key_cache.size(0)),
        static_cast<std::int64_t>(num_heads_),
        static_cast<std::int64_t>(head_size_),
        static_cast<std::int64_t>(value_head_size_),
        static_cast<std::int64_t>(block_size_), kVendorDefaultStride,
        kVendorDefaultStride, kVendorDefaultStride, kVendorDefaultStride,
        kVendorDefaultStride, kVendorDefaultStride);
  } else {
    rc = infer_ops::reshape_and_cache<float16, int>(
        ctx, reinterpret_cast<const float16*>(key_ptr),
        reinterpret_cast<const float16*>(value_ptr),
        static_cast<float16*>(key_cache.data()),
        static_cast<float16*>(value_cache.data()), slots_dev,
        static_cast<std::int64_t>(num_tokens_),
        static_cast<std::int64_t>(key_cache.size(0)),
        static_cast<std::int64_t>(num_heads_),
        static_cast<std::int64_t>(head_size_),
        static_cast<std::int64_t>(value_head_size_),
        static_cast<std::int64_t>(block_size_), kVendorDefaultStride,
        kVendorDefaultStride, kVendorDefaultStride, kVendorDefaultStride,
        kVendorDefaultStride, kVendorDefaultStride);
  }
  if (rc != 0) {
    throw std::runtime_error("kunlun reshape_and_cache failed, rc=" +
                             std::to_string(rc));
  }
}

}  // namespace infini::ops

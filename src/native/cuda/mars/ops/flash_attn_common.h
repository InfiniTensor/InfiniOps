#ifndef INFINI_OPS_MARS_FLASH_ATTN_COMMON_H_
#define INFINI_OPS_MARS_FLASH_ATTN_COMMON_H_

#include <flash_attn/flash_attn.h>

#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>

#include "data_type.h"
#include "tensor.h"

namespace infini::ops::mars_flash_attn {

inline bool FitsDescriptor(const Tensor& t) {
  for (std::size_t i = 0; i < t.ndim(); ++i) {
    if (static_cast<uint64_t>(t.size(i)) > INT_MAX ||
        static_cast<uint64_t>(t.stride(i)) > INT_MAX)
      return false;
  }
  return true;
}

inline bool ValidScale(const std::optional<double>& scale) {
  return !scale || (std::isfinite(*scale) &&
                    std::abs(*scale) <= std::numeric_limits<float>::max());
}

inline bool ValidWorkspace(void* data, std::size_t available,
                           std::size_t required) {
  return data && required && available >= required &&
         reinterpret_cast<std::uintptr_t>(data) % alignof(float) == 0;
}

inline hcflashattnDataType_t ToHcDataType(DataType dtype) {
  switch (dtype) {
    case DataType::kFloat16:
      return HCFLASHATTN_DATATYPE_FP16;
    case DataType::kBFloat16:
      return HCFLASHATTN_DATATYPE_BF16;
    case DataType::kInt32:
      return HCFLASHATTN_DATATYPE_INT32;
    case DataType::kInt64:
      return HCFLASHATTN_DATATYPE_INT64;
    case DataType::kFloat32:
      return HCFLASHATTN_DATATYPE_FP32;
    case DataType::kFloat64:
      return HCFLASHATTN_DATATYPE_FP64;
    default:
      assert(false && "unsupported HPCC FlashAttention dtype");
      std::abort();
  }
}

inline Tensor_t MakeHcTensor(const Tensor& tensor) {
  void* data = const_cast<void*>(tensor.data());
  const auto dtype = ToHcDataType(tensor.dtype());
  const auto size = [&tensor](std::size_t index) {
    return static_cast<int>(tensor.size(index));
  };
  const auto stride = [&tensor](std::size_t index) {
    return static_cast<int>(tensor.stride(index));
  };
  switch (tensor.ndim()) {
    case 1:
      return make_tensor1d(data, dtype, size(0), stride(0));
    case 2:
      return make_tensor2d(data, dtype, size(0), size(1), stride(0), stride(1));
    case 3:
      return make_tensor3d(data, dtype, size(0), size(1), size(2), stride(0),
                           stride(1), stride(2));
    case 4:
      return make_tensor4d(data, dtype, size(0), size(1), size(2), size(3),
                           stride(0), stride(1), stride(2), stride(3));
    default:
      assert(false && "HPCC FlashAttention requires 1D-4D tensors");
      std::abort();
  }
}

inline void ReleaseHcTensor(Tensor_t& tensor) {
  if (tensor) {
    release_tensor(tensor);
    tensor = nullptr;
  }
}

inline hcStream_t ToHcStream(void* stream) {
  // InfiniRT stores the native Mars stream handle as an opaque pointer.
  return static_cast<hcStream_t>(stream);
}

inline void CheckHcStatus(hcflashattnStatus_t status, const char* call) {
  if (status == HCFLASHATTN_STATUS_SUCCESS) return;
  std::fprintf(stderr, "%s:%d %s: %s failed with HPCC status %d\n", __FILE__,
               __LINE__, __func__, call, static_cast<int>(status));
  assert(false && "HPCC FlashAttention launch failed");
  std::abort();
}

inline float SoftmaxScaleOrDefault(const std::optional<double>& scale,
                                   std::size_t head_size) {
  return static_cast<float>(
      scale.value_or(1.0 / std::sqrt(static_cast<double>(head_size))));
}

}  // namespace infini::ops::mars_flash_attn

#endif  // INFINI_OPS_MARS_FLASH_ATTN_COMMON_H_

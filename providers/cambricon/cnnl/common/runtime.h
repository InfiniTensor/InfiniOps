#pragma once

#include <infini/ops/runtime.h>
#include <infini/ops/detail/dtype.h>
#include <cnnl.h>
#include <cnrt.h>

#include <cassert>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace infini::ops::cambricon::cnnl {
// Both the compatibility API and the typed provider must stop on SDK
// failures, including in NDEBUG builds. Preserve existing call signatures.
template <bool> void check(bool ok, const char *operation) {
  if (!ok) throw std::runtime_error(operation);
}

struct HandleDeleter {
  void operator()(cnnlHandle_t handle) const noexcept { (void)cnnlDestroy(handle); }
};
struct DescriptorDeleter {
  void operator()(cnnlTensorDescriptor_t desc) const noexcept { (void)cnnlDestroyTensorDescriptor(desc); }
};
struct BufferDeleter {
  void operator()(void *ptr) const noexcept { (void)cnrtFree(ptr); }
};
using Handle = std::unique_ptr<std::remove_pointer_t<cnnlHandle_t>, HandleDeleter>;
using Descriptor = std::unique_ptr<std::remove_pointer_t<cnnlTensorDescriptor_t>, DescriptorDeleter>;
using DeviceBuffer = std::unique_ptr<void, BufferDeleter>;

inline cnnlDataType_t data_type(DataType dtype) {
  if (::infini::ops::detail::is_boolean_dtype(dtype)) return CNNL_DTYPE_BOOL;
  switch (dtype) {
  case DataType::kInt8: return CNNL_DTYPE_INT8;
  case DataType::kUInt8: return CNNL_DTYPE_UINT8;
  case DataType::kInt32: return CNNL_DTYPE_INT32;
  case DataType::kInt64: return CNNL_DTYPE_INT64;
  case DataType::kFloat16: return CNNL_DTYPE_HALF;
  case DataType::kBFloat16: return CNNL_DTYPE_BFLOAT16;
  case DataType::kFloat32: return CNNL_DTYPE_FLOAT;
  case DataType::kFloat64: return CNNL_DTYPE_DOUBLE;
  default: return CNNL_DTYPE_INVALID;
  }
}

template <bool Strict> Handle create_handle() {
  cnnlHandle_t raw = nullptr;
  const auto status = cnnlCreate(&raw);
  check<Strict>(status == CNNL_STATUS_SUCCESS && raw, "cnnlCreate");
  return Handle(raw);
}

template <bool Strict>
Descriptor create_descriptor(DataType dtype, int rank, const std::int64_t *shape,
                             const std::int64_t *strides) {
  const auto type = data_type(dtype);
  check<Strict>(type != CNNL_DTYPE_INVALID, "CNNL tensor descriptor does not support this dtype");
  cnnlTensorDescriptor_t raw = nullptr;
  const auto status = cnnlCreateTensorDescriptor(&raw);
  check<Strict>(status == CNNL_STATUS_SUCCESS && raw, "cnnlCreateTensorDescriptor");
  Descriptor result(raw);
  check<Strict>(cnnlSetTensorDescriptorEx_v2(result.get(), CNNL_LAYOUT_ARRAY, type, rank,
                                           shape, strides) == CNNL_STATUS_SUCCESS,
                "cnnlSetTensorDescriptorEx_v2");
  return result;
}

template <bool Strict> DeviceBuffer allocate(std::size_t bytes) {
  if (!bytes)
    return {};
  void *ptr = nullptr;
  const auto status = cnrtMalloc(&ptr, bytes);
  check<Strict>(status == cnrtSuccess && ptr, "cnrtMalloc");
  return DeviceBuffer(ptr);
}
} // namespace infini::ops::cambricon::cnnl

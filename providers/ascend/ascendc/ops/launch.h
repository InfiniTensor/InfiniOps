#pragma once
#include <infini/ops/source_provider.h>
#include <acl/acl_rt.h>
#include <cmath>
#include <cstring>

namespace infini::ops::ascend::vector {
inline bool active(const Context &ctx) {
  int ordinal = -1;
  const char *soc = aclrtGetSocName();
  return ctx.device.type() == Device::Type::kAscend && ctx.stream && soc &&
         std::strcmp(soc, "Ascend910B2C") == 0 && aclrtGetDevice(&ordinal) == ACL_SUCCESS &&
         ordinal >= 0 && ctx.device.index() == static_cast<std::size_t>(ordinal);
}
inline bool dense(const Tensor &x) { return !x.numel() || x.IsContiguous(); }
inline int type(const Tensor &t) {
  switch (t.dtype()) {
    case DataType::kFloat32: return 0;
    case DataType::kFloat16: return 1;
    case DataType::kBFloat16: return 2;
    case DataType::kInt64: return 3;
    case DataType::kInt32: return 4;
    case DataType::kInt8: return 5;
    case DataType::kBool: return 6;
    default: return -1;
  }
}
inline void *ptr(const Tensor &t) { return const_cast<void *>(t.data()); }
inline void check(uint32_t rc) {
  if (rc != ACL_SUCCESS) throw std::runtime_error("AscendC launch failed: " + std::to_string(rc));
}
} // namespace infini::ops::ascend::vector

namespace infini::ops::ascend::vector {
inline bool integral(const Tensor &t) {
  switch (t.dtype()) {
    case DataType::kInt8: case DataType::kInt16: case DataType::kInt32: case DataType::kInt64:
    case DataType::kUInt8: case DataType::kUInt16: case DataType::kUInt32: case DataType::kUInt64:
      return true;
    default: return false;
  }
}
inline bool wide(const Tensor &t) { return t.dtype() == DataType::kFloat64; }
inline bool raw_storage(const Tensor &t) { return wide(t) || integral(t); }
inline uint64_t bits64(double x) {
  uint64_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}
inline bool all_dense(std::initializer_list<const Tensor *> tensors) {
  for (const auto *t : tensors)
    if (t && !dense(*t)) return false;
  return true;
}
} // namespace infini::ops::ascend::vector

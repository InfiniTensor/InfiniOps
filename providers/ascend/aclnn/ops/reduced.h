#pragma once

#include <infini/ops/source_provider.h>
#include "../common/view_copy.h"
#include <aclnnop/aclnn_cast.h>
#include <memory>
#include <limits>
#include <optional>
#include <vector>

namespace infini::ops::ascend::reduced {
using Shape = std::vector<std::int64_t>;

inline bool low(DataType t) {
  return t == DataType::kFloat16 || t == DataType::kBFloat16;
}

inline bool available(const Context &c, std::initializer_list<const Tensor *> tensors) {
  int active = -1;
  if (!c.stream || !c.acquire_workspace || c.device.type() != Device::Type::kAscend ||
      aclrtGetDevice(&active) != ACL_SUCCESS || active != int(c.device.index())) return false;
  for (auto *t : tensors)
    if (t && (!t->numel() || t->ndim() > 8 || t->numel() > (t->IsContiguous() ? 65536 : 1024)))
      return false;
  return true;
}

template<auto Query, auto Run, class... Args>
void submit(const Context &c, const char *name, Args... args) {
  std::uint64_t bytes = 0;
  aclOpExecutor *executor = nullptr;
  aclnn::check(Query(args..., &bytes, &executor), name);
  if (!executor) throw std::runtime_error(std::string(name) + " returned no executor");
  const auto stream = static_cast<aclrtStream>(c.stream);
  ascend::aclnn::EagerWorkspace eager_;
  auto *scratch = eager_.get(c, bytes);
  aclnn::check(Run(scratch, bytes, executor, stream), name);
}

inline auto axes(const Shape &v) {
  std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> p(
      aclCreateIntArray(v.data(), v.size()), aclDestroyIntArray);
  if (!p) throw std::runtime_error("Ascend axis creation failed");
  return p;
}

template<class T> auto scalar(T value, aclDataType type) {
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> p(aclCreateScalar(&value, type), aclDestroyScalar);
  if (!p) throw std::runtime_error("Ascend scalar creation failed");
  return p;
}

inline aclDataType dtype(const Tensor &t) {
  return t.dtype() == DataType::kFloat64 ? ACL_DOUBLE : ToAclDtype(t.dtype());
}

// The lease covers every queued transfer on the caller's stream. Keep
// conversion and vendor computation in separate, densely described buffers.
class Buffer {
  WorkspaceLease lease_;
  Shape shape_;
  aclDataType type_;
  aclFormat format_;
  std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> descriptor_{nullptr, aclDestroyTensor};
public:
  Buffer(const Context &c, Shape shape, aclDataType type = ACL_FLOAT, aclFormat format = ACL_FORMAT_ND)
      : shape_(std::move(shape)), type_(type), format_(format) {
    if (shape_.empty()) shape_.push_back(1);
    Shape stride(shape_.size());
    std::size_t count = 1;
    for (auto j = shape_.size(); j-- > 0;) {
      stride[j] = count;
      count *= shape_[j];
    }
    const auto bytes = count * (type == ACL_INT64 || type == ACL_DOUBLE ? 8u :
                                type == ACL_FLOAT16 || type == ACL_BF16 ? 2u : 4u);
    lease_ = c.lease(bytes);
    if (!lease_.data || lease_.size_in_bytes < bytes)
      throw std::runtime_error("Ascend conversion needs device scratch");
    descriptor_.reset(aclCreateTensor(shape_.data(), shape_.size(), type, stride.data(), 0,
                                      format, shape_.data(), shape_.size(), data()));
    if (!descriptor_) throw std::runtime_error("Ascend conversion descriptor failed");
  }
  Buffer(const Context &c, const Tensor &t, aclDataType type = ACL_FLOAT)
      : Buffer(c, Shape(t.shape().begin(), t.shape().end()), type) {}
  void *data() const { return lease_.data.get(); }
  aclTensor *get() const { return descriptor_.get(); }
  void convert(const Context &c, const Buffer &src) const {
    submit<aclnnCastGetWorkspaceSize, aclnnCast>(c, "Ascend Cast", src.get(), type_, get());
  }
  void read(const Context &c, const Tensor &t) const {
    if (type_ == dtype(t)) return aclnn::transfer_view(c, t, data(), false);
    Buffer packed(c, shape_, dtype(t), format_);
    aclnn::transfer_view(c, t, packed.data(), false);
    convert(c, packed);
  }
  void write(const Context &c, const Tensor &t) const {
    if (type_ == dtype(t)) return aclnn::transfer_view(c, t, data(), true);
    Buffer packed(c, shape_, dtype(t), format_);
    packed.convert(c, *this);
    aclnn::transfer_view(c, t, packed.data(), true);
  }
};
} // namespace infini::ops::ascend::reduced

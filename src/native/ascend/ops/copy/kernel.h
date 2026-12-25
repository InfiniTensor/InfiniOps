#ifndef INFINI_OPS_ASCEND_COPY_KERNEL_H_
#define INFINI_OPS_ASCEND_COPY_KERNEL_H_

#include "acl/acl.h"
#include "base/copy.h"
#include "native/ascend/common.h"
#include "native/ascend/ops/copy/strided_copy.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<Copy, Device::Type::kAscend> : public Copy {
 public:
  Operator(const Tensor src, const bool non_blocking, Tensor out)
      : Copy(src, non_blocking, out),
        in_cache_(BroadcastView(src, out)),
        out_cache_(out) {}

  bool capture_safe() const override { return true; }

  void operator()(const Tensor src, const bool /*non_blocking*/,
                  Tensor out) const override {
    if (output_size_ == 0) return;

    auto stream = static_cast<aclrtStream>(stream_);
    auto t_in = in_cache_.get(const_cast<void*>(src.data()));
    auto t_out = out_cache_.get(out.data());

    ascend::CopyStrided(t_out, t_in, stream);
  }

 private:
  static Tensor BroadcastView(const Tensor src, const Tensor out) {
    return Tensor{const_cast<void*>(src.data()), out.shape(), src.dtype(),
                  src.device(), BroadcastStrides(src, out)};
  }

  // Descriptors must outlive the asynchronous ACLNN call. The cached
  // operator owns them, while each invocation still gets a fresh executor.
  mutable ascend::AclTensorCache in_cache_;

  mutable ascend::AclTensorCache out_cache_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_COPY_KERNEL_H_

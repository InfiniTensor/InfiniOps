#ifndef INFINI_OPS_MOORE_GEMM_GEMM_H_
#define INFINI_OPS_MOORE_GEMM_GEMM_H_

#include <optional>
#include <thread>

#include "native/cuda/moore/mudnn_utils.h"
#include "native/cuda/moore/runtime_.h"
#include "tensor.h"

namespace infini::ops::moore {

// Prepared vendor handles belong to the creating thread and device.
class GemmWorker {
 public:
  explicit GemmWorker(int device) : device_(device) {}

  bool Matches() const {
    using Backend = Runtime<Device::Type::kMoore>;
    int current = -1;
    return worker_ == std::this_thread::get_id() &&
           Backend::GetDevice(&current) == Backend::kSuccess &&
           current == device_;
  }

  void Check(const Tensor& a, const Tensor& b, const std::optional<Tensor>& c,
             const Tensor& y) const {
    if (!Matches() || y.device().index() != device_ ||
        a.device() != y.device() || b.device() != y.device() ||
        (c && c->device() != y.device()))
      Fail("GEMM worker or device mismatch", -1);
  }

 private:
  const int device_;
  const std::thread::id worker_ = std::this_thread::get_id();
};

}  // namespace infini::ops::moore

#endif

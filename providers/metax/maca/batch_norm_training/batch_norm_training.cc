#include "../../../common/checked_create.h"
#include <infini/ops/contracts/batch_norm_training.h>
#include "../common/context_guard.h"
#include "../common/mcdnn_completion.h"
#include <infini/ops/contracts/batch_norm_backward.h>
#include <infini/rt/device_guard.h>
#include <mcr/mc_runtime.h>
#include <mcdnn/mcdnn.h>
#include <climits>
#include <cstddef>
#include <exception>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef INFINIOPS_BN_STRIDED_BACKWARD
#include "../../../common/cuda_style/batch_norm/backward.cuh"
#endif

namespace {
using namespace infini::ops;
using provider_detail::checked_create;
using Forward = contracts::BatchNormTraining;
using Backward = contracts::BatchNormBackward;
constexpr auto device = Device::Type::kMetax;

void check(mcdnnStatus_t status, const char *where) {
  if (status != MCDNN_STATUS_SUCCESS)
    throw std::runtime_error(std::string(where) + ": " + mcdnnGetErrorString(status));
}
void check_submission(mcdnnStatus_t status, const Context &c, const char *where) {
  if (status == MCDNN_STATUS_SUCCESS) return;
  // A vendor error can follow partial asynchronous submission. Drain before
  // the failed Plan's descriptors/handle or caller workspace can be released.
  metax::McdnnCompletion::drain_or_stop(static_cast<mcStream_t>(c.stream), where);
  check(status, where);
}
bool active(const Context &c) {
  return metax::primary_stream(c);
}
bool tensors(const Context &c, std::initializer_list<const Tensor *> values) {
  for (const auto *t : values)
    if (!t || t->device() != c.device || t->dtype() != DataType::kFloat32 || !t->IsContiguous()) return false;
  return true;
}
bool shape(const Tensor &x) {
  if (x.ndim() != 4) return false;
  std::size_t count = 1;
  for (int i = 0; i < 4; ++i) {
    auto n = x.size(i);
    if (n <= 0 || static_cast<std::size_t>(n) > std::size_t(INT_MAX) / count) return false;
    count *= static_cast<std::size_t>(n);
  }
  return count == x.numel() && std::size_t(x.size(0))*x.size(2)*x.size(3) > 1;
}
bool same(const Tensor &x, const Tensor &y) {
  if (x.ndim() != y.ndim()) return false;
  for (int i = 0; i < x.ndim(); ++i) if (x.size(i) != y.size(i)) return false;
  return true;
}
bool channel(const Tensor &x, std::size_t n) { return x.ndim() == 1 && x.size(0) == n; }

class Resources {
 public:
  Resources(const Context &ctx, const Tensor &x) : lease_(ctx), stream_(ctx.stream), thread_(std::this_thread::get_id()) {
    try {
      checked_create(handle_, mcdnnCreate, check, "create mcDNN handle");
      check(mcdnnSetStream(handle_, reinterpret_cast<mcStream_t>(stream_)), "set mcDNN stream");
      checked_create(x_, mcdnnCreateTensorDescriptor, check, "create BN tensor descriptor");
      checked_create(bn_, mcdnnCreateTensorDescriptor, check, "create BN channel descriptor");
      check(mcdnnSetTensor4dDescriptor(x_, MCDNN_TENSOR_NCHW, MCDNN_DATA_FLOAT, int(x.size(0)), int(x.size(1)), int(x.size(2)), int(x.size(3))), "set BN tensor descriptor");
      check(mcdnnDeriveBNTensorDescriptor(bn_, x_, MCDNN_BATCHNORM_SPATIAL), "derive BN channel descriptor");
    } catch (...) { release(); throw; }
  }
  ~Resources() noexcept { release(); }
  Resources(const Resources &) = delete;
  void validate(const Context &c) const {
    lease_.validate(c);
    if (std::this_thread::get_id() != thread_)
      throw std::runtime_error("mcDNN BatchNorm plan requires its owning device and stream");
  }
  void begin() { completion_.begin(); }
  void record() { completion_.record(static_cast<mcStream_t>(stream_)); }
  mcdnnHandle_t handle() const { return handle_; }
  mcdnnTensorDescriptor_t x() const { return x_; }
  mcdnnTensorDescriptor_t bn() const { return bn_; }
 private:
  void release() noexcept {
    try {
      auto guard = lease_.enter();
      completion_.close(static_cast<bool>(guard));
      if (!guard) return;
      if (bn_ && mcdnnDestroyTensorDescriptor(bn_) != MCDNN_STATUS_SUCCESS) std::terminate();
      if (x_ && mcdnnDestroyTensorDescriptor(x_) != MCDNN_STATUS_SUCCESS) std::terminate();
      if (handle_ && mcdnnDestroy(handle_) != MCDNN_STATUS_SUCCESS) std::terminate();
      bn_ = nullptr; x_ = nullptr; handle_ = nullptr;
    } catch (...) { std::terminate(); }
  }
  metax::PrimaryStreamLease lease_;
  void *stream_; std::thread::id thread_;
  metax::McdnnCompletion completion_;
  mcdnnHandle_t handle_ = nullptr;
  mcdnnTensorDescriptor_t x_ = nullptr, bn_ = nullptr;
};
void *writable(const Tensor &t) { return const_cast<void *>(t.data()); }

class ForwardPlan final : public sdk::Implementation<Forward> {
 public:
  ForwardPlan(const Context &c, const Forward::Args &a) : r_(c, a.input) {}
  bool capture_safe() const override { return false; }
  void execute(const Context &c, const Forward::Args &a, const Forward::Attrs &v) override {
    r_.validate(c);
    r_.begin();
    static constexpr float one = 1, zero = 0;
    check_submission(mcdnnBatchNormalizationForwardTraining(r_.handle(), MCDNN_BATCHNORM_SPATIAL, &one, &zero,
      r_.x(), a.input.data(), r_.x(), writable(a.out), r_.bn(), writable(*a.weight), writable(*a.bias),
      v.momentum, writable(a.running_mean), writable(a.running_variance), v.epsilon,
      writable(a.saved_mean), writable(a.saved_invstd)), c, "submit mcDNN BN training");
    r_.record();
  }
 private: Resources r_;
};
class BackwardPlan final : public sdk::Implementation<Backward> {
 public:
  BackwardPlan(const Context &c, const Backward::Args &a) : r_(c, a.input) {}
  bool capture_safe() const override { return false; }
  void execute(const Context &c, const Backward::Args &a, const Backward::Attrs &v) override {
    r_.validate(c);
    r_.begin();
    static constexpr float one = 1, zero = 0;
    check_submission(mcdnnBatchNormalizationBackward(r_.handle(), MCDNN_BATCHNORM_SPATIAL, &one, &zero, &one, &zero,
      r_.x(), a.input.data(), r_.x(), a.grad_out.data(), r_.x(), writable(*a.grad_input), r_.bn(),
      a.weight->data(), writable(*a.grad_weight), writable(*a.grad_bias), *v.epsilon,
      a.saved_mean.data(), a.saved_invstd.data()), c, "submit mcDNN BN backward");
    r_.record();
  }
 private: Resources r_;
};
bool vendor_backward(const Context &c, const Backward::Args &a, const Backward::Attrs &v) {
  return a.weight && a.grad_input && a.grad_weight && a.grad_bias && v.epsilon && *v.epsilon == 1e-5 &&
         tensors(c, {&a.input, &a.grad_out, &a.saved_mean, &a.saved_invstd, &*a.weight,
                     &*a.grad_input, &*a.grad_weight, &*a.grad_bias});
}

#ifdef INFINIOPS_BN_STRIDED_BACKWARD
class StridedPlan final : public sdk::Implementation<Backward> {
 public:
  // The SDK rechecks provider eligibility on every run. No handles or
  // scratch are retained, so submit on the caller's current stream.
  bool capture_safe() const override { return false; }
  void execute(const Context &c, const Backward::Args &a, const Backward::Attrs &) override {
    if (!a.grad_input && !a.grad_weight && !a.grad_bias) return;
    const auto stream = static_cast<mcStream_t>(c.stream);
    if (a.grad_input) cuda_style::batch_norm::launch<true>(stream, a);
    else cuda_style::batch_norm::launch<false>(stream, a);
    if (const auto error = mcPeekAtLastError(); error != mcSuccess)
      throw std::runtime_error(mcGetErrorString(error));
  }
};
#endif

struct metax_maca_batch_norm_training final {
  static void publish(sdk::Registry &r);
};

void metax_maca_batch_norm_training::publish(sdk::Registry &r) {
  const auto no=[] { return Support::No("mcDNN BN requires affine contiguous FP32 NCHW, complete outputs and fixed epsilon/momentum"); };
  const std::string f="metax.mcdnn.batch_norm_training";
  r.add<Forward>({f, Forward::hash, [=](const Context &c,const Forward::Args &a,const Forward::Attrs &v) {
    bool ok=active(c)&&shape(a.input)&&a.weight&&a.bias&&v.epsilon==1e-5&&v.momentum==0.1;
    if (ok) { auto n=a.input.size(1); ok=tensors(c,{&a.input,&a.out,&*a.weight,&*a.bias,&a.running_mean,&a.running_variance,&a.saved_mean,&a.saved_invstd})&&same(a.input,a.out)&&channel(*a.weight,n)&&channel(*a.bias,n)&&channel(a.running_mean,n)&&channel(a.running_variance,n)&&channel(a.saved_mean,n)&&channel(a.saved_invstd,n); }
    return ok?Support::Yes():no();
  }, [](const Context &c,const Forward::Args &a,const Forward::Attrs &) { return std::make_unique<ForwardPlan>(c,a); },device});
  r.set_default<Forward>(device,f);
  const std::string b="metax.mcdnn.batch_norm_backward_v2";
  r.add<Backward>({b, Backward::hash, [=](const Context &c,const Backward::Args &a,const Backward::Attrs &v) {
    if (!active(c) || !shape(a.input))
      return Support::No("BatchNorm backward requires an owning stream and int32 NCHW dimensions");
#ifdef INFINIOPS_BN_STRIDED_BACKWARD
    return Support::Yes();
#else
    return vendor_backward(c, a, v) ? Support::Yes() : no();
#endif
  }, [](const Context &c, const Backward::Args &a, const Backward::Attrs &v)
      -> std::unique_ptr<sdk::Kernel<Backward>> {
#ifdef INFINIOPS_BN_STRIDED_BACKWARD
    if (!vendor_backward(c, a, v)) return std::make_unique<StridedPlan>();
#endif
    return std::make_unique<BackwardPlan>(c, a);
  },device});
  r.set_default<Backward>(device,b);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_batch_norm_training)

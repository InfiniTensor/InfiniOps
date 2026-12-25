#include "../../../common/checked_create.h"
#include "../../../common/workspace.h"
#include <infini/ops/contracts/batch_norm_training.h>
#include <infini/ops/contracts/batch_norm_backward.h>
#include <infini/rt/device_guard.h>
#include <cuda_runtime.h>
#include <miopen/miopen.h>
#include <climits>
#include <cstddef>
#include <exception>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>

#ifdef INFINIOPS_BN_STRIDED_BACKWARD
namespace infini::ops::hygon {
void batch_norm_gradients(void *stream, const contracts::BatchNormBackward::Args &args);
}
#endif

namespace {
using namespace infini::ops;
using provider_detail::checked_create;
using Forward = contracts::BatchNormTraining;
using Backward = contracts::BatchNormBackward;
constexpr auto device = Device::Type::kHygon;

void check(miopenStatus_t status, const char *where) {
  if (status != miopenStatusSuccess)
    throw std::runtime_error(std::string(where) + ": " + miopenGetErrorString(status));
}
void check_submission(miopenStatus_t status, const Context &c, const char *where) {
  if (status == miopenStatusSuccess) return;
  // A vendor error can follow partial asynchronous submission. Drain before
  // the failed Plan's descriptors/handle or caller workspace can be released.
  const auto drained = cudaStreamSynchronize(static_cast<cudaStream_t>(c.stream));
  if (drained != cudaSuccess)
    throw std::runtime_error(std::string(where) + ": " + miopenGetErrorString(status) +
                             "; drain failed: " + cudaGetErrorString(drained));
  check(status, where);
}
bool active(const Context &c) {
  int ordinal = -1;
  hipDevice_t owner = -1;
  return c.device.type() == device && c.stream && cudaGetDevice(&ordinal) == cudaSuccess &&
         ordinal >= 0 && ordinal == c.device.index() &&
         hipStreamGetDevice(static_cast<hipStream_t>(c.stream), &owner) == hipSuccess &&
         owner == ordinal;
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
  Resources(const Context &ctx, const Tensor &x) : index_(ctx.device.index()), stream_(ctx.stream) {
    try {
      checked_create(handle_, miopenCreate, check, "create MIOpen handle");
      check(miopenSetStream(handle_, reinterpret_cast<miopenAcceleratorQueue_t>(stream_)), "set MIOpen stream");
      checked_create(x_, miopenCreateTensorDescriptor, check, "create BN tensor descriptor");
      checked_create(bn_, miopenCreateTensorDescriptor, check, "create BN channel descriptor");
      check(miopenSet4dTensorDescriptor(x_, miopenFloat, int(x.size(0)), int(x.size(1)), int(x.size(2)), int(x.size(3))), "set BN tensor descriptor");
      check(miopenDeriveBNTensorDescriptor(bn_, x_, miopenBNSpatial), "derive BN channel descriptor");
    } catch (...) { release(); throw; }
  }
  ~Resources() noexcept { release(); }
  Resources(const Resources &) = delete;
  void validate(const Context &c, bool allow_rebind = false) {
    if (!active(c) || c.device.index() != index_ || (!allow_rebind && c.stream != stream_))
      throw std::runtime_error("MIOpen BatchNorm plan requires its owning device and stream");
    if (c.stream != stream_) {
      check(miopenSetStream(handle_, reinterpret_cast<miopenAcceleratorQueue_t>(c.stream)),
            "rebind MIOpen BatchNorm stream");
      stream_ = c.stream;
    }
  }
  miopenHandle_t handle() const { return handle_; }
  miopenTensorDescriptor_t x() const { return x_; }
  miopenTensorDescriptor_t bn() const { return bn_; }
 private:
  void release() noexcept {
    try {
      infini::rt::DeviceGuard guard(infini::rt::Device::Type::kHygon, index_, true);
      if (bn_ && miopenDestroyTensorDescriptor(bn_) != miopenStatusSuccess) std::terminate();
      if (x_ && miopenDestroyTensorDescriptor(x_) != miopenStatusSuccess) std::terminate();
      if (handle_ && miopenDestroy(handle_) != miopenStatusSuccess) std::terminate();
      bn_ = nullptr; x_ = nullptr; handle_ = nullptr;
    } catch (...) { std::terminate(); }
  }
  int index_; void *stream_;
  miopenHandle_t handle_ = nullptr;
  miopenTensorDescriptor_t x_ = nullptr, bn_ = nullptr;
};
void *writable(const Tensor &t) { return const_cast<void *>(t.data()); }

class ForwardPlan final : public sdk::Implementation<Forward> {
 public:
  ForwardPlan(const Context &c, const Forward::Args &a) : r_(c, a.input) {}
  bool capture_safe() const override { return false; }
  void execute(const Context &c, const Forward::Args &a, const Forward::Attrs &v) override {
    r_.validate(c); float one=1, zero=0;
    check_submission(miopenBatchNormalizationForwardTraining(r_.handle(), miopenBNSpatial, &one, &zero,
      r_.x(), a.input.data(), r_.x(), writable(a.out), r_.bn(), writable(*a.weight), writable(*a.bias),
      v.momentum, writable(a.running_mean), writable(a.running_variance), v.epsilon,
      writable(a.saved_mean), writable(a.saved_invstd)), c, "submit MIOpen BN training");
  }
 private: Resources r_;
};
class BackwardPlan final : public sdk::Implementation<Backward> {
 public:
  BackwardPlan(const Context &c, const Backward::Args &a)
      : r_(c, a.input), bytes_(sizeof(float) * a.input.size(1) *
                                (!a.weight + !a.grad_weight + !a.grad_bias)) {}
  bool capture_safe() const override { return false; }
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  void execute(const Context &c, const Backward::Args &a, const Backward::Attrs &v) override {
    const float one=1, zero=0;
    auto view = [](const std::optional<Tensor> &t) { return t ? &*t : nullptr; };
    provider_detail::check_workspace(c, bytes_, alignof(float),
        {&a.input, &a.grad_out, &a.saved_mean, &a.saved_invstd, view(a.weight),
         &*a.grad_input, view(a.grad_weight), view(a.grad_bias)});
    r_.validate(c, bytes_ != 0);
    // MIOpen requires all channel vectors. Use separate caller-owned slices
    // for missing ones, with gamma=1 initialized on the submission stream.
    auto *next = static_cast<float *>(c.workspace);
    const auto channels = a.input.size(1);
    auto slice = [&] { auto *p = next; next += channels; return p; };
    const void *weight = a.weight ? a.weight->data() : next;
    if (!a.weight && hipMemsetD32Async(slice(), 0x3f800000, channels,
                                       static_cast<hipStream_t>(c.stream)) != hipSuccess)
      throw std::runtime_error("initialize MIOpen BatchNorm unit weight");
    void *dw = a.grad_weight ? writable(*a.grad_weight) : slice();
    void *db = a.grad_bias ? writable(*a.grad_bias) : slice();
    check_submission(miopenBatchNormalizationBackward(r_.handle(), miopenBNSpatial, &one, &zero, &one, &zero,
      r_.x(), a.input.data(), r_.x(), a.grad_out.data(), r_.x(), writable(*a.grad_input), r_.bn(),
      weight, dw, db, *v.epsilon,
      a.saved_mean.data(), a.saved_invstd.data()), c, "submit MIOpen BN backward");
  }
 private:
  Resources r_;
  std::size_t bytes_;
};
bool vendor_backward(const Context &c, const Backward::Args &a, const Backward::Attrs &v) {
#ifndef INFINIOPS_BN_STRIDED_BACKWARD
  if (!a.weight || !a.grad_weight || !a.grad_bias) return false;
#endif
  // Do not allocate a full NCHW scratch output for parameter-only gradients.
  return a.grad_input && v.epsilon && *v.epsilon == 1e-5 &&
         tensors(c, {&a.input, &a.grad_out, &a.saved_mean, &a.saved_invstd, &*a.grad_input}) &&
         (!a.weight || a.weight->IsContiguous()) &&
         (!a.grad_weight || a.grad_weight->IsContiguous()) &&
         (!a.grad_bias || a.grad_bias->IsContiguous());
}

#ifdef INFINIOPS_BN_STRIDED_BACKWARD
class StridedPlan final : public sdk::Implementation<Backward> {
 public:
  // The SDK rechecks provider eligibility on every run. No handles or
  // scratch are retained, so submit on the caller's current stream.
  bool capture_safe() const override { return false; }
  void execute(const Context &c, const Backward::Args &a, const Backward::Attrs &) override {
    if (!a.grad_input && !a.grad_weight && !a.grad_bias) return;
    hygon::batch_norm_gradients(c.stream, a);
  }
};
#endif

struct hygon_dtk_batch_norm_training final {
  static void publish(sdk::Registry &r);
};

void hygon_dtk_batch_norm_training::publish(sdk::Registry &r) {
  const auto no=[] { return Support::No("MIOpen BN requires affine contiguous FP32 NCHW, complete outputs and fixed epsilon/momentum"); };
  const std::string f="hygon.miopen.batch_norm_training";
  r.add<Forward>({f, Forward::hash, [=](const Context &c,const Forward::Args &a,const Forward::Attrs &v) {
    bool ok=active(c)&&shape(a.input)&&a.weight&&a.bias&&v.epsilon==1e-5&&v.momentum==0.1;
    if (ok) { auto n=a.input.size(1); ok=tensors(c,{&a.input,&a.out,&*a.weight,&*a.bias,&a.running_mean,&a.running_variance,&a.saved_mean,&a.saved_invstd})&&same(a.input,a.out)&&channel(*a.weight,n)&&channel(*a.bias,n)&&channel(a.running_mean,n)&&channel(a.running_variance,n)&&channel(a.saved_mean,n)&&channel(a.saved_invstd,n); }
    return ok?Support::Yes():no();
  }, [](const Context &c,const Forward::Args &a,const Forward::Attrs &) { return std::make_unique<ForwardPlan>(c,a); },device});
  r.set_default<Forward>(device,f);
  const std::string b="hygon.miopen.batch_norm_backward_v2";
  r.add<Backward>({b, Backward::hash, [=](const Context &c,const Backward::Args &a,const Backward::Attrs &v) {
    if (!active(c) || !shape(a.input))
      return Support::No("BatchNorm backward requires an owning stream and int32 NCHW dimensions");
#ifdef INFINIOPS_BN_STRIDED_BACKWARD
    return Support::Yes();
#else
    return vendor_backward(c, a, v) ? Support::Yes() : no();
#endif
  }, [](const Context &c, const Backward::Args &a, const Backward::Attrs &v)
      -> std::unique_ptr<sdk::Implementation<Backward>> {
#ifdef INFINIOPS_BN_STRIDED_BACKWARD
    if (!vendor_backward(c, a, v)) return std::make_unique<StridedPlan>();
#endif
    return std::make_unique<BackwardPlan>(c, a);
  },device});
  r.set_default<Backward>(device,b);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_batch_norm_training)

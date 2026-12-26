#include "../../../common/deterministic_convolution_backward/groups.h"
#include "../../../common/checked_create.h"
#include "../../../common/workspace.h"
#include <infini/ops/contracts/convolution_backward.h>
#include <infini/rt/device_guard.h>
#include <cuda_runtime.h>
#include <miopen/miopen.h>
#include "deterministic.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using provider_detail::checked_create;
using Contract = contracts::ConvolutionBackward;
constexpr auto device = Device::Type::kHygon;
void check(miopenStatus_t status, const char *operation) {
  if (status != miopenStatusSuccess)
    throw std::runtime_error(std::string(operation) + ": " + miopenGetErrorString(status));
}
bool active(const Context &context) {
  int ordinal = -1;
  hipDevice_t owner = -1;
  return context.device.type() == device && context.stream &&
         cudaGetDevice(&ordinal) == cudaSuccess && ordinal == context.device.index() &&
         hipStreamGetDevice(static_cast<hipStream_t>(context.stream), &owner) == hipSuccess &&
         owner == ordinal;
}
bool tensor(const Context &context, const Tensor &value) {
  if (value.device() != context.device || value.dtype() != DataType::kFloat32 ||
      !value.IsContiguous() || value.ndim() != 4) return false;
  std::size_t count = 1;
  for (int i = 0; i < 4; ++i) {
    const auto extent = value.size(i);
    if (extent <= 0 || std::size_t(extent) > std::size_t(INT_MAX) / count) return false;
    count *= std::size_t(extent);
  }
  return count == value.numel();
}
bool same(const Tensor &a, const Tensor &b) {
  if (a.ndim() != b.ndim()) return false;
  for (int i = 0; i < a.ndim(); ++i) if (a.size(i) != b.size(i)) return false;
  return true;
}
Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto no = [] { return Support::No("MIOpen convolution backward requires contiguous FP32, dense or depthwise groups, dilation=1 gradients"); };
  if (!active(context) || !convolution_detail::supported_groups(args, attrs) || (args.grad_bias && !args.grad_bias->IsContiguous()) ||
      (!args.grad_input && !args.grad_weight && !args.grad_bias) || attrs.stride.size() != 2 ||
      attrs.padding.size() != 2 || attrs.dilation.size() != 2) return no();
  if (!tensor(context, args.input) || !tensor(context, args.weight) || !tensor(context, args.grad_out) ||
      (args.grad_input && (!tensor(context, *args.grad_input) || !same(args.input, *args.grad_input))) ||
      (args.grad_weight && (!tensor(context, *args.grad_weight) || !same(args.weight, *args.grad_weight)))) return no();
  if ((attrs.groups == 1 && args.input.size(1) != args.weight.size(1)) || args.grad_out.size(0) != args.input.size(0) ||
      args.grad_out.size(1) != args.weight.size(0)) return no();
  for (int i = 0; i < 2; ++i) {
    if (attrs.dilation[i] != 1 || attrs.stride[i] <= 0 || attrs.stride[i] > INT_MAX ||
        attrs.padding[i] < 0 || attrs.padding[i] > INT_MAX / 2 ||
        args.input.size(i + 2) > std::size_t(INT_MAX - 2 * attrs.padding[i])) return no();
    const auto padded = std::int64_t(args.input.size(i + 2)) + 2 * attrs.padding[i];
    const auto extent = padded - std::int64_t(args.weight.size(i + 2));
    if (extent < 0 || extent / attrs.stride[i] + 1 != args.grad_out.size(i + 2)) return no();
  }
  return Support::Yes();
}
HygonConvGeometry geometry(const Contract::Args &a, const Contract::Attrs &v) {
  return {int(a.input.size(0)), int(a.input.size(1)), int(a.weight.size(0)),
          int(a.input.size(2)), int(a.input.size(3)), int(a.grad_out.size(2)),
          int(a.grad_out.size(3)), int(a.weight.size(2)), int(a.weight.size(3)),
          int(v.stride[0]), int(v.stride[1]), int(v.padding[0]), int(v.padding[1]), v.groups != 1};
}
class DeterministicPlan final : public sdk::Implementation<Contract> {
 public:
  DeterministicPlan(const Context &c, HygonConvGeometry geometry)
      : device_(c.device), stream_(c.stream), geometry_(geometry) {}
  bool capture_safe() const override { return false; }
  Support binding_support(const Context &c) const override {
    if (c.device != device_ || c.stream != stream_)
      return Support::No("convolution backward requires the prepared device and stream");
    return Support::Yes();
  }
  void execute(const Context &c, const Contract::Args &a, const Contract::Attrs &) override {
    if (!active(c) || c.device != device_ || c.stream != stream_)
      throw std::runtime_error("deterministic convolution backward requires owning device and stream");
    auto stream = static_cast<cudaStream_t>(stream_);
    const auto status = hygon_deterministic_conv_backward(
        static_cast<const float *>(a.input.data()), static_cast<const float *>(a.weight.data()),
        static_cast<const float *>(a.grad_out.data()),
        a.grad_input ? const_cast<float *>(static_cast<const float *>(a.grad_input->data())) : nullptr,
        a.grad_input ? int(a.grad_input->numel()) : 0,
        a.grad_weight ? const_cast<float *>(static_cast<const float *>(a.grad_weight->data())) : nullptr,
        a.grad_weight ? int(a.grad_weight->numel()) : 0,
        a.grad_bias ? static_cast<float *>(const_cast<void *>(a.grad_bias->data())) : nullptr, geometry_, stream);
    if (status != cudaSuccess) {
      const auto drain = cudaStreamSynchronize(stream);
      std::string message = cudaGetErrorString(status);
      if (drain != cudaSuccess) message += std::string("; drain failed: ") + cudaGetErrorString(drain);
      throw std::runtime_error(message);
    }
  }
 private:
  Device device_;
  void *stream_;
  HygonConvGeometry geometry_;
};
class Plan final : public sdk::Implementation<Contract> {
 public:
  Plan(const Context &c, const Contract::Args &a, const Contract::Attrs &v)
      : index_(c.device.index()), stream_(c.stream), data_(bool(a.grad_input)),
        weight_(bool(a.grad_weight)) {
    try {
      checked_create(handle_, miopenCreate, check, "create handle");
      check(miopenSetStream(handle_,reinterpret_cast<miopenAcceleratorQueue_t>(stream_)),"set stream");
      checked_create(x_, miopenCreateTensorDescriptor, check, "create input descriptor");
      checked_create(dy_, miopenCreateTensorDescriptor, check, "create gradient descriptor");
      checked_create(w_, miopenCreateTensorDescriptor, check, "create weight descriptor");
      set(x_, a.input);
      set(dy_, a.grad_out);
      set(w_, a.weight);
      checked_create(conv_, miopenCreateConvolutionDescriptor, check, "create convolution descriptor");
      check(miopenInitConvolutionDescriptor(conv_,miopenConvolution,int(v.padding[0]),int(v.padding[1]),int(v.stride[0]),int(v.stride[1]),1,1),"initialize convolution descriptor");
      check(miopenSetConvolutionGroupCount(conv_,1),"set groups");
      if (data_) choose_data();
      if (weight_) choose_weight();
    } catch (...) {
      release();
      throw;
    }
  }
  ~Plan() noexcept override { release(); }
  std::size_t workspace_size_in_bytes() const override { return workspace_; }
  bool capture_safe() const override { return false; }
  Support binding_support(const Context &c) const override {
    if (c.device.index() != index_ || c.stream != stream_)
      return Support::No("convolution backward requires the prepared device and stream");
    return Support::Yes();
  }
  void execute(const Context &c, const Contract::Args &a, const Contract::Attrs &) override {
    if (!active(c) || c.device.index() != index_ || c.stream != stream_)
      throw std::runtime_error("MIOpen convolution backward plan requires owning device and stream");
    provider_detail::check_workspace(c, workspace_, alignof(float),
        {&a.input, &a.weight, &a.grad_out, a.grad_input ? &*a.grad_input : nullptr,
         a.grad_weight ? &*a.grad_weight : nullptr});
    if (data_)
      submitted(miopenConvolutionBackwardDataImmediate(handle_, dy_, a.grad_out.data(), w_,
          a.weight.data(), conv_, x_, const_cast<void *>(a.grad_input->data()), c.workspace,
          workspace_, data_id_), c, "backward data");
    if (weight_)
      submitted(miopenConvolutionBackwardWeightsImmediate(handle_, dy_, a.grad_out.data(), x_,
          a.input.data(), conv_, w_, const_cast<void *>(a.grad_weight->data()), c.workspace,
          workspace_, weight_id_), c, "backward weights");
    const auto status = cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("MIOpen convolution backward synchronize: ") + cudaGetErrorString(status));
  }
 private:
  static void set(miopenTensorDescriptor_t descriptor, const Tensor &tensor) {
    check(miopenSet4dTensorDescriptor(descriptor, miopenFloat, int(tensor.size(0)),
        int(tensor.size(1)), int(tensor.size(2)), int(tensor.size(3))), "set tensor descriptor");
  }
  static void submitted(miopenStatus_t status, const Context &context, const char *operation) {
    if (status == miopenStatusSuccess) return;
    const auto drain = cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream));
    if (drain != cudaSuccess)
      throw std::runtime_error(std::string(operation) + ": " + miopenGetErrorString(status) +
                               "; drain failed: " + cudaGetErrorString(drain));
    check(status, operation);
  }
  void choose_data() {
    std::size_t count = 0, got = 0, bytes = 0;
    check(miopenConvolutionBackwardDataGetSolutionCount(handle_, dy_, w_, conv_, x_, &count), "query data solution count");
    if (!count) throw std::runtime_error("MIOpen convolution backward data has no solution");
    std::vector<miopenConvSolution_t> solutions(count);
    check(miopenConvolutionBackwardDataGetSolution(handle_, dy_, w_, conv_, x_, count, &got, solutions.data()), "query data solutions");
    if (!got || got > count) throw std::runtime_error("MIOpen convolution backward data returned invalid solution count");
    data_id_ = solutions[0].solution_id;
    check(miopenConvolutionBackwardDataGetSolutionWorkspaceSize(handle_, dy_, w_, conv_, x_, data_id_, &bytes), "query data workspace");
    workspace_ = std::max(workspace_, bytes);
  }
  void choose_weight() {
    std::size_t count = 0, got = 0, bytes = 0;
    check(miopenConvolutionBackwardWeightsGetSolutionCount(handle_, dy_, x_, conv_, w_, &count), "query weight solution count");
    if (!count) throw std::runtime_error("MIOpen convolution backward weights has no solution");
    std::vector<miopenConvSolution_t> solutions(count);
    check(miopenConvolutionBackwardWeightsGetSolution(handle_, dy_, x_, conv_, w_, count, &got, solutions.data()), "query weight solutions");
    if (!got || got > count) throw std::runtime_error("MIOpen convolution backward weights returned invalid solution count");
    weight_id_ = solutions[0].solution_id;
    check(miopenConvolutionBackwardWeightsGetSolutionWorkspaceSize(handle_, dy_, x_, conv_, w_, weight_id_, &bytes), "query weight workspace");
    workspace_ = std::max(workspace_, bytes);
  }
  void release() noexcept {
    try {
      infini::rt::DeviceGuard guard(infini::rt::Device::Type::kHygon, index_, true);
      if (conv_ && miopenDestroyConvolutionDescriptor(conv_) != miopenStatusSuccess) std::terminate();
      if (w_ && miopenDestroyTensorDescriptor(w_) != miopenStatusSuccess) std::terminate();
      if (dy_ && miopenDestroyTensorDescriptor(dy_) != miopenStatusSuccess) std::terminate();
      if (x_ && miopenDestroyTensorDescriptor(x_) != miopenStatusSuccess) std::terminate();
      if (handle_ && miopenDestroy(handle_) != miopenStatusSuccess) std::terminate();
      conv_ = nullptr;
      w_ = nullptr;
      dy_ = nullptr;
      x_ = nullptr;
      handle_ = nullptr;
    } catch (...) {
      std::terminate();
    }
  }
  int index_;
  void *stream_;
  bool data_, weight_;
  std::size_t workspace_ = 0;
  std::uint64_t data_id_ = 0, weight_id_ = 0;
  miopenHandle_t handle_ = nullptr;
  miopenTensorDescriptor_t x_ = nullptr, dy_ = nullptr, w_ = nullptr;
  miopenConvolutionDescriptor_t conv_ = nullptr;
};
struct hygon_dtk_convolution_backward final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_convolution_backward::publish(sdk::Registry &registry) {
  const std::string id = "hygon.miopen.convolution_backward";
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &c, const Contract::Args &a, const Contract::Attrs &v) {
        const auto g = geometry(a, v);
        if (v.deterministic || v.groups != 1 || a.grad_bias)
          return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<DeterministicPlan>(c, g));
        return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<Plan>(c, a, v));
      }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_convolution_backward)

#include <infini/ops/contracts/conv2d.h>

#include "bias.h"

#include <cuda.h>
#include <cudnn.h>

#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace infini::ops;
using Contract = contracts::Conv2d;
constexpr auto device = Device::Type::kNvidia;
constexpr auto int_limit = std::numeric_limits<int>::max();

void check(cudnnStatus_t status, const char *operation) {
  if (status != CUDNN_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": " + cudnnGetErrorString(status));
}

void report_cleanup(const char *operation, int status) noexcept {
  if (status)
    std::fprintf(stderr, "InfiniOps cuDNN Conv2d %s failed (%d)\n", operation, status);
}

CUcontext current_context(const Context &context) {
  CUcontext current{};
  CUcontext stream_context{};
  CUdevice ordinal{};
  if (context.device.type() != device || !context.stream ||
      cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current ||
      cuCtxGetDevice(&ordinal) != CUDA_SUCCESS || ordinal < 0 ||
      static_cast<std::size_t>(ordinal) != context.device.index() ||
      cuStreamGetCtx(static_cast<CUstream>(context.stream), &stream_context) != CUDA_SUCCESS ||
      stream_context != current)
    return nullptr;
  return current;
}

class Handle {
 public:
  static std::shared_ptr<Handle> acquire(CUcontext context, CUdevice ordinal) {
    // A worker reuses its handle across eager plans. Each live Plan also owns
    // a reference, including when completion outlasts the worker.
    static thread_local std::map<CUdevice, std::shared_ptr<Handle>> handles;
    const auto found = handles.find(ordinal);
    if (found != handles.end()) {
      if (found->second->context_ != context)
        throw std::invalid_argument("cuDNN Conv2d requires the owning primary context");
      return found->second;
    }
    auto owner = std::shared_ptr<Handle>(new Handle(context, ordinal));
    handles.emplace(ordinal, owner);
    return owner;
  }

  ~Handle() noexcept {
    const auto pushed = cuCtxPushCurrent(context_);
    report_cleanup("selecting context", pushed);
    if (pushed == CUDA_SUCCESS) {
      report_cleanup("destroying handle", cudnnDestroy(value_));
      CUcontext popped{};
      report_cleanup("restoring context", cuCtxPopCurrent(&popped));
    }
    report_cleanup("releasing primary context", cuDevicePrimaryCtxRelease(ordinal_));
  }

  cudnnHandle_t get(CUcontext context) const {
    if (context != context_ || worker_ != std::this_thread::get_id())
      throw std::invalid_argument("cuDNN Conv2d Plan requires its original CUDA context and worker");
    return value_;
  }

 private:
  Handle(CUcontext current, CUdevice ordinal)
      : ordinal_(ordinal), worker_(std::this_thread::get_id()) {
    if (cuDevicePrimaryCtxRetain(&context_, ordinal_) != CUDA_SUCCESS)
      throw std::runtime_error("cuDNN Conv2d could not retain the primary context");
    try {
      if (context_ != current)
        throw std::invalid_argument("cuDNN Conv2d requires the primary context");
      check(cudnnCreate(&value_), "create cuDNN handle");
    } catch (...) {
      if (value_) report_cleanup("cleaning failed handle", cudnnDestroy(value_));
      report_cleanup("releasing primary context", cuDevicePrimaryCtxRelease(ordinal_));
      throw;
    }
  }

  CUdevice ordinal_;
  std::thread::id worker_;
  CUcontext context_{};
  cudnnHandle_t value_{};
};

template <class T, auto Create, auto Destroy> class Descriptor {
 public:
  Descriptor() {
    const auto status = Create(&value_);
    if (status != CUDNN_STATUS_SUCCESS) {
      if (value_) report_cleanup("cleaning failed descriptor", Destroy(value_));
      check(status, "create cuDNN descriptor");
    }
  }
  ~Descriptor() noexcept { report_cleanup("destroying descriptor", Destroy(value_)); }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
  T get() const noexcept { return value_; }

 private:
  T value_{};
};

using TensorDescriptor = Descriptor<cudnnTensorDescriptor_t, cudnnCreateTensorDescriptor,
                                    cudnnDestroyTensorDescriptor>;
using FilterDescriptor = Descriptor<cudnnFilterDescriptor_t, cudnnCreateFilterDescriptor,
                                    cudnnDestroyFilterDescriptor>;
using ConvDescriptor = Descriptor<cudnnConvolutionDescriptor_t, cudnnCreateConvolutionDescriptor,
                                  cudnnDestroyConvolutionDescriptor>;

bool fits_dimensions(const Tensor &tensor) {
  if (tensor.ndim() != 4 || tensor.dtype() != DataType::kFloat32 ||
      !tensor.IsContiguous())
    return false;
  std::size_t elements = 1;
  for (const auto dimension : tensor.shape()) {
    if (dimension == 0 || dimension > int_limit / elements) return false;
    elements *= dimension;
  }
  return true;
}

Support supports(const Context &context, const Contract::Args &args,
                 const Contract::Attrs &attrs) {
  if (attrs.groups != 1 || !fits_dimensions(args.input) ||
      !fits_dimensions(args.weight) || !fits_dimensions(args.out))
    return Support::No("cuDNN Conv2d requires nonempty contiguous FP32 NCHW, groups=1");
  if (args.bias) {
    const auto k = args.weight.size(2);
    if ((k != 1 && k != 3 && k != 5) || k != args.weight.size(3) ||
        attrs.stride[0] != 1 || attrs.stride[1] != 1 ||
        attrs.dilation[0] != 1 || attrs.dilation[1] != 1 ||
        attrs.padding[0] > static_cast<int>(k / 2) || attrs.padding[1] > static_cast<int>(k / 2))
      return Support::No("biased cuDNN Conv2d requires unit stride/dilation and a 1, 3 or 5 square filter");
    // Keep small jobs on the single-launch ordered convolution. Both counts
    // fit int32, so the dense multiply count fits uint64_t.
    constexpr std::uint64_t min_products = 1u << 24;
    const auto taps = args.weight.numel() / args.weight.size(0);
    if (!args.bias->IsContiguous() ||
        static_cast<std::uint64_t>(args.out.numel()) * taps < min_products)
      return Support::No("cuDNN Conv2d requires dense bias and at least 2^24 products");
  }
  // The public contract has already checked positivity, vector sizes,
  // output geometry and storage overlap. Guard the vendor integer domain.
  for (std::size_t axis = 0; axis < 2; ++axis) {
    const auto pad = attrs.padding[axis];
    const auto stride = attrs.stride[axis];
    const auto dilation = attrs.dilation[axis];
    if (pad > int_limit || stride > int_limit || dilation > int_limit ||
        static_cast<std::int64_t>(args.input.size(axis + 2)) + 2 * pad > int_limit ||
        (static_cast<std::int64_t>(args.weight.size(axis + 2)) - 1) * dilation >= int_limit)
      return Support::No("cuDNN Conv2d geometry exceeds the vendor int32 range");
  }
  if (!current_context(context))
    return Support::No("cuDNN Conv2d requires an explicit stream in the active CUDA context");
  return Support::Yes();
}

void set_tensor(const TensorDescriptor &descriptor, const Tensor &tensor) {
  check(cudnnSetTensor4dDescriptor(descriptor.get(), CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                  tensor.size(0), tensor.size(1), tensor.size(2), tensor.size(3)),
        "set cuDNN tensor descriptor");
}

class Conv2dPlan final : public sdk::Implementation<Contract> {
 public:
  Conv2dPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : owner_(Handle::acquire(current_context(context), context.device.index())) {
    set_tensor(input_, args.input);
    set_tensor(output_, args.out);
    const auto &w = args.weight;
    check(cudnnSetFilter4dDescriptor(weight_.get(), CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
                                    w.size(0), w.size(1), w.size(2), w.size(3)),
          "set cuDNN filter descriptor");
    check(cudnnSetConvolution2dDescriptor(
              convolution_.get(), attrs.padding[0], attrs.padding[1], attrs.stride[0],
              attrs.stride[1], attrs.dilation[0], attrs.dilation[1], CUDNN_CROSS_CORRELATION,
              CUDNN_DATA_FLOAT),
          "set cuDNN convolution descriptor");
    check(cudnnSetConvolutionMathType(convolution_.get(), CUDNN_FMA_MATH),
          "set cuDNN FP32 math");
  }

  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    const auto handle = owner_->get(current_context(context));
    check(cudnnSetStream(handle, static_cast<cudaStream_t>(context.stream)), "set cuDNN stream");
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    check(cudnnConvolutionForward(handle, &alpha, input_.get(), args.input.data(), weight_.get(),
                                  args.weight.data(), convolution_.get(),
                                  CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, nullptr, 0, &beta,
                                  output_.get(), const_cast<void *>(args.out.data())),
          "submit cuDNN Conv2d");
    // Conv2d permits FP32 reduction reordering. Keep the ordered Convolution
    // contract separate and never retry after submitting the convolution.
    if (args.bias)
      nvidia::cudnn::add_channel_bias(static_cast<cudaStream_t>(context.stream),
          static_cast<float *>(const_cast<void *>(args.out.data())),
          static_cast<const float *>(args.bias->data()), args.out.numel(),
          args.out.size(1), args.out.size(2) * args.out.size(3));
  }

 private:
  std::shared_ptr<Handle> owner_;
  TensorDescriptor input_, output_;
  FilterDescriptor weight_;
  ConvDescriptor convolution_;
};

struct nvidia_cudnn_conv2d final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cudnn_conv2d::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cudnn.conv2d";
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<Conv2dPlan>(context, args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cudnn_conv2d)

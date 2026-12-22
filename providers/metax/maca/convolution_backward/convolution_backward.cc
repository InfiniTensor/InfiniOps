#include "../../../common/checked_create.h"
#include <infini/ops/contracts/convolution_backward.h>
#include "../common/context_guard.h"
#include "../common/mcdnn_completion.h"
#include <infini/rt/device_guard.h>
#include <mcr/mc_runtime.h>
#include <mcdnn/mcdnn.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace infini::ops;
using provider_detail::checked_create;
using Contract = contracts::ConvolutionBackward;
constexpr auto device = Device::Type::kMetax;

void check(mcdnnStatus_t status) {
  if (status != MCDNN_STATUS_SUCCESS)
    throw std::runtime_error(mcdnnGetErrorString(status));
}

bool valid(const Context &context, const Tensor &tensor) {
  if (tensor.device() != context.device || tensor.dtype() != DataType::kFloat32 ||
      !tensor.IsContiguous() || tensor.ndim() != 4) return false;
  std::size_t count = 1;
  for (int i = 0; i < 4; ++i) {
    const auto dim = tensor.size(i);
    if (!dim || dim > std::size_t(INT_MAX) / count) return false;
    count *= dim;
  }
  return count == tensor.numel();
}

Support qualify(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  if (context.device.type() != device || !context.stream || !valid(context, args.input) ||
      !valid(context, args.weight) || !valid(context, args.grad_out) || args.grad_bias ||
      (!args.grad_input && !args.grad_weight) || attrs.groups != 1 || attrs.stride.size() != 2 ||
      attrs.padding.size() != 2 || attrs.dilation.size() != 2)
    return Support::No("MetaX convolution backward requires contiguous FP32 NCHW, groups 1, dx or dw and no db");
  if ((args.grad_input && !valid(context, *args.grad_input)) ||
      (args.grad_weight && !valid(context, *args.grad_weight)))
    return Support::No("MetaX convolution gradients require same-device contiguous FP32");
  for (int i = 0; i < 2; ++i) {
    if (attrs.stride[i] <= 0 || attrs.stride[i] > INT_MAX || attrs.padding[i] < 0 ||
        attrs.padding[i] > INT_MAX / 2 || attrs.dilation[i] != 1 ||
        args.input.size(i + 2) > std::size_t(INT_MAX - 2 * attrs.padding[i]) ||
        args.weight.size(i + 2) > INT_MAX)
      return Support::No("MetaX convolution geometry exceeds supported int32 domain");
  }
  if (!metax::primary_stream(context))
    return Support::No("MetaX convolution backward requires primary context and matching stream");
  return Support::Yes();
}


struct Geometry {
  int batch, cin, cout, h, w, oh, ow, kh, kw;
  int sh, sw, ph, pw;
};

constexpr int reduction_threads = 256;

__global__ void deterministic_input_gradient(
    const float *weight, const float *dy, float *dx, Geometry g, int count) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<long long>(gridDim.x) * blockDim.x) {
    const int x = i % g.w, y = i / g.w % g.h;
    const int ic = i / (g.w * g.h) % g.cin, n = i / (g.w * g.h * g.cin);
    const int ty = y + g.ph, tx = x + g.pw;
    const int y_start = ty < g.kh ? 0 : (ty - g.kh) / g.sh + 1;
    const int x_start = tx < g.kw ? 0 : (tx - g.kw) / g.sw + 1;
    const int y_end = min(g.oh - 1, ty / g.sh), x_end = min(g.ow - 1, tx / g.sw);
    float sum = 0.0f;
    for (int oc = 0; oc < g.cout; ++oc)
      for (int oy = y_start; oy <= y_end; ++oy)
        for (int ox = x_start; ox <= x_end; ++ox) {
          const int fy = ty - oy * g.sh, fx = tx - ox * g.sw;
          sum = fmaf(weight[((oc * g.cin + ic) * g.kh + fy) * g.kw + fx],
                     dy[((n * g.cout + oc) * g.oh + oy) * g.ow + ox], sum);
        }
    dx[i] = sum;
  }
}

__global__ void deterministic_weight_gradient(
    const float *input, const float *dy, float *dw, Geometry g, int count) {
  __shared__ float partial[reduction_threads];
  const int lane = threadIdx.x;
  const int positions = g.batch * g.oh * g.ow;
  for (long long i = blockIdx.x; i < count; i += gridDim.x) {
    const int fx = i % g.kw, fy = i / g.kw % g.kh;
    const int ic = i / (g.kw * g.kh) % g.cin, oc = i / (g.kw * g.kh * g.cin);
    float sum = 0.0f;
    for (long long j = lane; j < positions; j += reduction_threads) {
      const int ox = j % g.ow, oy = j / g.ow % g.oh, n = j / (g.ow * g.oh);
      const long long y = static_cast<long long>(oy) * g.sh - g.ph + fy;
      const long long x = static_cast<long long>(ox) * g.sw - g.pw + fx;
      if (y >= 0 && y < g.h && x >= 0 && x < g.w)
        sum = fmaf(input[((n * g.cin + ic) * g.h + y) * g.w + x],
                   dy[((n * g.cout + oc) * g.oh + oy) * g.ow + ox], sum);
    }
    partial[lane] = sum;
    __syncthreads();
    for (int offset = reduction_threads / 2; offset > 0; offset /= 2) {
      if (lane < offset) partial[lane] += partial[lane + offset];
      __syncthreads();
    }
    if (lane == 0) dw[i] = partial[0];
    __syncthreads();
  }
}

class DeterministicPlan final : public sdk::Kernel<Contract> {
public:
  explicit DeterministicPlan(const Context &context)
      : lease_(context), stream_(context.stream) {}

  bool capture_safe() const override { return false; }
  void execute(const Context &context, const Contract::Args &a,
               const Contract::Attrs &v) override {
    lease_.validate(context);
    const Geometry g{
        int(a.input.size(0)), int(a.input.size(1)), int(a.weight.size(0)),
        int(a.input.size(2)), int(a.input.size(3)), int(a.grad_out.size(2)),
        int(a.grad_out.size(3)), int(a.weight.size(2)), int(a.weight.size(3)),
        int(v.stride[0]), int(v.stride[1]), int(v.padding[0]), int(v.padding[1])};
    auto stream = static_cast<mcStream_t>(stream_);
    const auto *dy = static_cast<const float *>(a.grad_out.data());
    auto check_launch = [&] {
      const auto status = mcGetLastError();
      if (status == mcSuccess) return;
      const auto drained = mcStreamSynchronize(stream);
      std::string message = mcGetErrorString(status);
      if (drained != mcSuccess) message += std::string("; drain failed: ") + mcGetErrorString(drained);
      throw std::runtime_error(message);
    };
    if (a.grad_input) {
      const int count = a.grad_input->numel();
      const int blocks = std::min(65535, (count - 1) / reduction_threads + 1);
      deterministic_input_gradient<<<blocks, reduction_threads, 0, stream>>>(
          static_cast<const float *>(a.weight.data()), dy,
          const_cast<float *>(static_cast<const float *>(a.grad_input->data())), g, count);
      check_launch();
    }
    if (a.grad_weight) {
      const int count = a.grad_weight->numel();
      deterministic_weight_gradient<<<std::min(65535, count), reduction_threads, 0, stream>>>(
          static_cast<const float *>(a.input.data()), dy,
          const_cast<float *>(static_cast<const float *>(a.grad_weight->data())), g, count);
      check_launch();
    }
  }
private:
  metax::PrimaryStreamLease lease_;
  void *stream_;
};

class Plan final : public sdk::Kernel<Contract> {
public:
  Plan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : lease_(context), stream_(context.stream), thread_(std::this_thread::get_id()) {
    try {
      checked_create(handle_, mcdnnCreate, check);
      check(mcdnnSetStream(handle_, static_cast<mcStream_t>(stream_)));
      checked_create(input_, mcdnnCreateTensorDescriptor, check);
      checked_create(grad_out_, mcdnnCreateTensorDescriptor, check);
      checked_create(weight_, mcdnnCreateFilterDescriptor, check);
      checked_create(conv_, mcdnnCreateConvolutionDescriptor, check);
      check(mcdnnSetTensor4dDescriptor(input_, MCDNN_TENSOR_NCHW, MCDNN_DATA_FLOAT,
          args.input.size(0), args.input.size(1), args.input.size(2), args.input.size(3)));
      check(mcdnnSetTensor4dDescriptor(grad_out_, MCDNN_TENSOR_NCHW, MCDNN_DATA_FLOAT,
          args.grad_out.size(0), args.grad_out.size(1), args.grad_out.size(2), args.grad_out.size(3)));
      check(mcdnnSetFilter4dDescriptor(weight_, MCDNN_DATA_FLOAT, MCDNN_TENSOR_NCHW,
          args.weight.size(0), args.weight.size(1), args.weight.size(2), args.weight.size(3)));
      check(mcdnnSetConvolution2dDescriptor(conv_, attrs.padding[0], attrs.padding[1],
          attrs.stride[0], attrs.stride[1], 1, 1, MCDNN_CROSS_CORRELATION, MCDNN_DATA_FLOAT));
      check(mcdnnSetConvolutionMathType(conv_, MCDNN_FMA_MATH));
      if (args.grad_input) {
        mcdnnConvolutionBwdDataAlgoPerf_t candidates[8]{};
        int count = 0;
        check(mcdnnGetConvolutionBackwardDataAlgorithm_v7(handle_, weight_, grad_out_, conv_, input_, 8, &count, candidates));
        if (count < 0 || count > 8) throw std::runtime_error("invalid backward data algorithm count");
        int i = 0;
        while (i < count && candidates[i].status != MCDNN_STATUS_SUCCESS) ++i;
        if (i == count) throw std::invalid_argument("no supported backward data algorithm");
        data_algo_ = candidates[i].algo;
        check(mcdnnGetConvolutionBackwardDataWorkspaceSize(handle_, weight_, grad_out_, conv_, input_, data_algo_, &data_workspace_));
      }
      if (args.grad_weight) {
        mcdnnConvolutionBwdFilterAlgoPerf_t candidates[8]{};
        int count = 0;
        check(mcdnnGetConvolutionBackwardFilterAlgorithm_v7(handle_, input_, grad_out_, conv_, weight_, 8, &count, candidates));
        if (count < 0 || count > 8) throw std::runtime_error("invalid backward filter algorithm count");
        int i = 0;
        while (i < count && candidates[i].status != MCDNN_STATUS_SUCCESS) ++i;
        if (i == count) throw std::invalid_argument("no supported backward filter algorithm");
        filter_algo_ = candidates[i].algo;
        check(mcdnnGetConvolutionBackwardFilterWorkspaceSize(handle_, input_, grad_out_, conv_, weight_, filter_algo_, &filter_workspace_));
      }
    } catch (...) { destroy(); throw; }
  }
  ~Plan() override { destroy(); }
  std::size_t workspace_size_in_bytes() const override { return std::max(data_workspace_, filter_workspace_); }
  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    lease_.validate(context);
    if (std::this_thread::get_id() != thread_)
      throw std::runtime_error("MetaX convolution backward requires its owning device, thread and stream");
    if (workspace_size_in_bytes() && (!context.workspace || context.workspace_size_in_bytes < workspace_size_in_bytes()))
      throw std::invalid_argument("MetaX convolution backward workspace too small");
    auto stream = static_cast<mcStream_t>(context.stream);
    completion_.begin();
    check(mcdnnSetStream(handle_, stream));
    static constexpr float one = 1, zero = 0;
    auto submit = [&](mcdnnStatus_t status, const char *where) {
      if (status == MCDNN_STATUS_SUCCESS) return;
      metax::McdnnCompletion::drain_or_stop(stream, where);
      throw std::runtime_error(std::string(where) + ": " + mcdnnGetErrorString(status));
    };
    if (args.grad_input)
      submit(mcdnnConvolutionBackwardData(handle_, &one, weight_, args.weight.data(), grad_out_, args.grad_out.data(), conv_, data_algo_, context.workspace, data_workspace_, &zero, input_, const_cast<void *>(args.grad_input->data())), "convolution backward data");
    if (args.grad_weight)
      submit(mcdnnConvolutionBackwardFilter(handle_, &one, input_, args.input.data(), grad_out_, args.grad_out.data(), conv_, filter_algo_, context.workspace, filter_workspace_, &zero, weight_, const_cast<void *>(args.grad_weight->data())), "convolution backward filter");
    completion_.record(stream);
  }
private:
  void destroy() noexcept {
    try {
      auto guard = lease_.enter();
      completion_.close(static_cast<bool>(guard));
      if (!guard) return;
      if (conv_ && mcdnnDestroyConvolutionDescriptor(conv_) != MCDNN_STATUS_SUCCESS) std::terminate();
      if (weight_ && mcdnnDestroyFilterDescriptor(weight_) != MCDNN_STATUS_SUCCESS) std::terminate();
      if (grad_out_ && mcdnnDestroyTensorDescriptor(grad_out_) != MCDNN_STATUS_SUCCESS) std::terminate();
      if (input_ && mcdnnDestroyTensorDescriptor(input_) != MCDNN_STATUS_SUCCESS) std::terminate();
      if (handle_ && mcdnnDestroy(handle_) != MCDNN_STATUS_SUCCESS) std::terminate();
    } catch (...) { std::terminate(); }
  }
  metax::PrimaryStreamLease lease_;
  metax::McdnnCompletion completion_;
  mcdnnHandle_t handle_ = nullptr;
  mcdnnTensorDescriptor_t input_ = nullptr, grad_out_ = nullptr;
  mcdnnFilterDescriptor_t weight_ = nullptr;
  mcdnnConvolutionDescriptor_t conv_ = nullptr;
  mcdnnConvolutionBwdDataAlgo_t data_algo_{};
  mcdnnConvolutionBwdFilterAlgo_t filter_algo_{};
  std::size_t data_workspace_ = 0, filter_workspace_ = 0;
  void *stream_;
  std::thread::id thread_;
};

void register_provider(sdk::Registry &registry) {
  const std::string id = "metax.mcdnn.convolution_backward";
  registry.add<Contract>({id, Contract::hash, qualify,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        if (attrs.deterministic)
          return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<DeterministicPlan>(context));
        return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<Plan>(context, args, attrs));
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(metax_mcdnn_convolution_backward, register_provider)

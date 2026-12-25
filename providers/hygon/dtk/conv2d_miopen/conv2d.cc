#include "../../../common/checked_create.h"
#include <infini/ops/contracts/conv2d.h>
#include <infini/rt/device_guard.h>
#include <cuda_runtime.h>
#include <miopen/miopen.h>
#include <climits>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using provider_detail::checked_create;
using Contract = contracts::Conv2d;
constexpr auto device = Device::Type::kHygon;

void check(miopenStatus_t status, const char *where) {
  if (status != miopenStatusSuccess)
    throw std::runtime_error(std::string("Hygon MIOpen Conv2d ") + where + ": " +
                             miopenGetErrorString(status));
}

// An unavailable algorithm can be rejected during planning only. Execution
// failures always propagate, including a late unsupported-operation status.
void check_solution(miopenStatus_t status) {
  if (status == miopenStatusNotImplemented || status == miopenStatusUnsupportedOp)
    throw std::invalid_argument("MIOpen does not implement this Conv2d geometry");
  check(status, "solution query");
}

bool active(const Context &ctx) {
  if (ctx.device.type() != device || !ctx.stream) return false;
  int ordinal = -1;
  const auto error = cudaGetDevice(&ordinal);
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
  return ordinal == ctx.device.index();
}

Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &v) {
  if (!active(ctx) || a.bias || v.groups != 1 || v.stride.size() != 2 ||
      v.padding.size() != 2 || v.dilation.size() != 2)
    return Support::No("MIOpen Conv2d requires the active device, a stream, one group and no bias");
  for (const auto *t : {&a.input, &a.weight, &a.out}) {
    if (t->device() != ctx.device || t->dtype() != DataType::kFloat32 || t->ndim() != 4 ||
        !t->IsContiguous() || !t->numel() || t->numel() > INT_MAX)
      return Support::No("MIOpen Conv2d requires contiguous nonempty FP32 NCHW/OIHW within int32");
  }
  for (int i = 0; i < 2; ++i) {
    if (v.dilation[i] != 1 || v.stride[i] <= 0 || v.stride[i] > INT_MAX ||
        v.padding[i] < 0 || v.padding[i] > INT_MAX / 2 ||
        a.input.size(i + 2) > std::size_t(INT_MAX - 2 * v.padding[i]))
      return Support::No("MIOpen Conv2d requires unit dilation and int32 padded geometry");
  }
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
 public:
  Plan(const Context &ctx, const Contract::Args &a, const Contract::Attrs &v)
      : ordinal_(ctx.device.index()) {
    try {
      checked_create(handle_, miopenCreate, check, "create");
      check(miopenSetStream(handle_, reinterpret_cast<miopenAcceleratorQueue_t>(ctx.stream)), "set stream");
      describe(input_, a.input);
      describe(weight_, a.weight);
      describe(output_, a.out);
      checked_create(conv_, miopenCreateConvolutionDescriptor, check, "create convolution");
      check(miopenInitConvolutionDescriptor(conv_, miopenConvolution, int(v.padding[0]),
            int(v.padding[1]), int(v.stride[0]), int(v.stride[1]), 1, 1), "geometry");
      std::size_t count = 0;
      check_solution(miopenConvolutionForwardGetSolutionCount(handle_, weight_, input_, conv_,
                                                               output_, &count));
      if (!count) throw std::invalid_argument("No MIOpen forward solution");
      miopenConvSolution_t best{};
      std::size_t returned = 0;
      check_solution(miopenConvolutionForwardGetSolution(handle_, weight_, input_, conv_, output_,
                                                        1, &returned, &best));
      if (returned != 1) throw std::runtime_error("Inconsistent MIOpen forward solution count");
      id_ = best.solution_id;
      check_solution(miopenConvolutionForwardGetSolutionWorkspaceSize(
          handle_, weight_, input_, conv_, output_, id_, &workspace_));
    } catch (...) {
      release();
      throw;
    }
  }
  Plan(const Plan &) = delete;
  Plan &operator=(const Plan &) = delete;
  ~Plan() override { release(); }
  std::size_t workspace_size_in_bytes() const override { return workspace_; }
  bool capture_safe() const override { return false; }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    if (!active(ctx) || ctx.device.index() != ordinal_)
      throw std::runtime_error("MIOpen Conv2d requires an active stream on its preparing device");
    if (workspace_ && (!ctx.workspace || ctx.workspace_size_in_bytes < workspace_))
      throw std::invalid_argument("Insufficient MIOpen Conv2d workspace");
    // Plans are non-reentrant. The caller orders successive submissions,
    // including when a prepared plan moves to another stream.
    check(miopenSetStream(handle_, reinterpret_cast<miopenAcceleratorQueue_t>(ctx.stream)),
          "bind execution stream");
    // Only descriptors are prepared. Read the current weight and output
    // pointers every time, including after optimizer updates and rebinding.
    check(miopenConvolutionForwardImmediate(handle_, weight_, a.weight.data(), input_,
          a.input.data(), conv_, output_, const_cast<void *>(a.out.data()), ctx.workspace,
          workspace_, id_), "submission");
  }

 private:
  static void describe(miopenTensorDescriptor_t &desc, const Tensor &t) {
    checked_create(desc, miopenCreateTensorDescriptor, check, "create descriptor");
    check(miopenSet4dTensorDescriptor(desc, miopenFloat, int(t.size(0)), int(t.size(1)),
                                      int(t.size(2)), int(t.size(3))), "dimensions");
  }
  void release() noexcept {
    infini::rt::DeviceGuard guard(device, ordinal_, true);
    if (conv_ && miopenDestroyConvolutionDescriptor(conv_) != miopenStatusSuccess) std::terminate();
    for (auto desc : {output_, weight_, input_})
      if (desc && miopenDestroyTensorDescriptor(desc) != miopenStatusSuccess) std::terminate();
    if (handle_ && miopenDestroy(handle_) != miopenStatusSuccess) std::terminate();
  }
  const int ordinal_;
  std::size_t workspace_ = 0;
  std::uint64_t id_ = 0;
  miopenHandle_t handle_{};
  miopenTensorDescriptor_t input_{}, weight_{}, output_{};
  miopenConvolutionDescriptor_t conv_{};
};

struct hygon_dtk_conv2d_miopen final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_conv2d_miopen::publish(sdk::Registry &registry) {
  const auto id = std::string("hygon.miopen.conv2d:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &v) {
        return std::make_unique<Plan>(ctx, a, v);
      }, device});
  registry.set_default<Contract>(device, id);
}
}  // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_conv2d_miopen)

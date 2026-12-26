#include <infini/ops/contracts/addmm.h>

#include "../../../common/cuda_style/addmm/layout.cuh"
#include "../../../common/cuda_style/gemm/layout.h"
#include "../../../common/workspace.h"
#include "../gemm/handle_policy.h"
#include "../gemm/submission.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

// As in DTK foreach, use the galaxyhip C ABI here. HIP headers conflict
// with the CUDA compatibility frontend used to compile this device TU.
extern "C" int hipStreamGetDevice(void *stream, int *device);

namespace {
using namespace infini::ops;
using Contract = contracts::Addmm;
constexpr auto device = Device::Type::kHygon;

struct Blas {
  using BlasHandle = cublasHandle_t;
  static constexpr auto kSuccess = cudaSuccess;
  static constexpr auto GetDevice = cudaGetDevice;
  static constexpr auto SetDevice = cudaSetDevice;
  static cublasStatus_t BlasCreate(BlasHandle *handle) {
    BlasHandle raw{};
    auto status = cublasCreate(&raw);
    if (status != CUBLAS_STATUS_SUCCESS || !raw) return status;
    status = cublasSetMathMode(raw, CUBLAS_DEFAULT_MATH);
    if (status != CUBLAS_STATUS_SUCCESS) {
      // Creation succeeded, so a failed configuration still owns the handle.
      if (cublasDestroy(raw) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("could not release unconfigured Addmm BLAS handle");
      return status;
    }
    *handle = raw;
    return status;
  }
  static constexpr auto BlasDestroy = cublasDestroy;
};

Support supports(const Context &context, const Contract::Args &args,
                 const Contract::Attrs &) {
  int current = -1;
  if (context.device.type() != device || cudaGetDevice(&current) != cudaSuccess ||
      current < 0 || current != context.device.index())
    return Support::No("DTK Addmm requires its owning device");
  int owner = -1;
  if (context.stream && (hipStreamGetDevice(context.stream, &owner) != 0 || owner != current))
    return Support::No("DTK Addmm requires a stream owned by the active device");
  for (const auto *t : {&args.bias, &args.input, &args.other, &args.out})
    if (t->device() != context.device || t->dtype() != DataType::kFloat32 ||
        reinterpret_cast<std::uintptr_t>(t->data()) % alignof(float))
      return Support::No("DTK Addmm requires float-aligned FP32 tensors on the context device");
  constexpr auto limit = std::numeric_limits<int>::max();
  if (args.input.size(0) > limit || args.input.size(1) > limit || args.out.size(1) > limit)
    return Support::No("DTK Addmm requires int32 dimensions");
  auto remaining = std::numeric_limits<std::size_t>::max() / sizeof(float);
  for (const auto *t : {&args.input, &args.other, &args.out}) {
    if (cuda_style::fits_gemm_layout(*t, 1)) continue;
    if (t->numel() > remaining)
      return Support::No("DTK Addmm packed operands exceed the workspace size range");
    remaining -= t->numel();
  }
  return Support::Yes();
}

__global__ void initialize_row_bias(float *out, const float *bias,
                                    std::size_t count, std::size_t columns) {
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    out[i] = bias[i % columns];
}

bool use_row_bias_sgemm(const Contract::Args &args) {
  return args.bias.ndim() == 1 && args.bias.size(0) == args.out.size(1) &&
         args.bias.stride(0) == 1 && args.input.stride(1) == 1 &&
         args.input.stride(0) == args.input.size(1) &&
         args.other.stride(0) == 1 && args.other.stride(1) == args.input.size(1) &&
         args.out.stride(1) == 1 && args.out.stride(0) == args.out.size(1);
}

class AddmmPlan final : public sdk::Implementation<Contract> {
 public:
  AddmmPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : owner_(context.device.index()) {
    if (!args.out.numel() || !args.input.size(1) || attrs.alpha == 0.f) return;
    fast_ = attrs.alpha == 1.f && attrs.beta == 1.f && use_row_bias_sgemm(args);
    // The explicit transposed SGEMM uses its own leading dimensions, even
    // for K=1 where both strides of the weight may be one.
    if (fast_) return;
    if (!cuda_style::fits_gemm_layout(args.input, 1)) left_ = args.input.numel();
    if (!cuda_style::fits_gemm_layout(args.other, 1)) right_ = args.other.numel();
    if (!cuda_style::fits_gemm_layout(args.out, 1)) result_ = args.out.numel();
    gemm_.emplace(left_ ? compact(args.input, nullptr) : args.input,
                  right_ ? compact(args.other, nullptr) : args.other,
                  result_ ? compact(args.out, nullptr) : args.out, false);
  }

  bool capture_safe() const override { return false; }
  std::size_t workspace_size_in_bytes() const override { return (left_ + right_ + result_) * sizeof(float); }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (!args.out.numel()) return;
    if (!fast_ && !gemm_) return cuda_style::addmm_copy(context, args.bias, args.out, attrs.beta);
    provider_detail::check_workspace(context, workspace_size_in_bytes(), alignof(float),
                                     {&args.input, &args.other, &args.bias, &args.out});
    static thread_local hygon::GemmHandlePool<Blas> handles;
    const auto handle = handles.get(owner_);
    hygon::GemmSubmission::bind_stream(handle, static_cast<cudaStream_t>(context.stream));
    if (fast_) {
      const auto rows = args.out.size(0), columns = args.out.size(1);
      const auto count = rows * columns;
      const auto blocks = static_cast<unsigned>(std::min<std::size_t>((count + 255) / 256, 65535));
      initialize_row_bias<<<blocks, 256, 0, static_cast<cudaStream_t>(context.stream)>>>(
          static_cast<float *>(const_cast<void *>(args.out.data())),
          static_cast<const float *>(args.bias.data()), count, columns);
      const auto error = cudaGetLastError();
      if (error != cudaSuccess)
        throw std::runtime_error(std::string("initializing Addmm bias failed: ") + cudaGetErrorString(error));
      const float one = 1.f;
      hygon::check_gemm_status(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
          static_cast<int>(columns), static_cast<int>(rows), static_cast<int>(args.input.size(1)),
          &one, static_cast<const float *>(args.other.data()), static_cast<int>(args.input.size(1)),
          static_cast<const float *>(args.input.data()), static_cast<int>(args.input.size(1)), &one,
          static_cast<float *>(const_cast<void *>(args.out.data())), static_cast<int>(columns)),
          "submitting Addmm SGEMM");
      return;
    }
    // Pack only non-BLAS views in the caller's workspace. Initializing
    // C with unscaled bias lets GEMM apply both coefficients in FP32.
    auto *work = static_cast<float *>(context.workspace);
    const auto lhs = left_ ? compact(args.input, work) : args.input;
    const auto rhs = right_ ? compact(args.other, work + left_) : args.other;
    if (left_) cuda_style::addmm_copy(context, args.input, lhs, 1.f);
    if (right_) cuda_style::addmm_copy(context, args.other, rhs, 1.f);
    const auto out = result_ ? compact(args.out, work + left_ + right_) : args.out;
    if (attrs.beta != 0.f) cuda_style::addmm_copy(context, args.bias, out, 1.f);
    gemm_->run(handle, lhs, rhs, out, 0, 0, attrs.alpha, attrs.beta);
    if (result_) cuda_style::addmm_copy(context, out, args.out, 1.f);
  }

 private:
  static Tensor compact(const Tensor &x, void *ptr) {
    return Tensor(ptr, x.shape(), x.dtype(), x.device());
  }
  std::optional<hygon::GemmSubmission> gemm_;
  std::size_t left_ = 0, right_ = 0, result_ = 0;
  bool fast_ = false;
  int owner_;
};

} // namespace

#ifdef INFINIOPS_ADDMM_GFX936
#include "vision.cuh"
#endif

namespace {
struct hygon_dtk_addmm final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_addmm::publish(sdk::Registry &registry) {
  registry.add<Contract>({"hygon.dtk.addmm.gemm_add.f32", Contract::hash, supports,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<AddmmPlan>(context, args, attrs);
      }, device});
#ifdef INFINIOPS_ADDMM_GFX936
  registry.add_domain<Contract>({"hygon.dtk.addmm.vision.bf16", Contract::hash,
      VisionProjection::supports,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<VisionProjection>();
      }, device});
#endif
  registry.set_default<Contract>(device, "hygon.dtk.addmm.gemm_add.f32");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_addmm)

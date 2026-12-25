#include "../../../common/checked_create.h"
#include <infini/ops/contracts/addmm.h>
#include "../../../common/workspace.h"

#include "../gemm/submission.h"
#include <optional>
#include <cublasLt.h>
#include <cuda.h>

#include <cstdio>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace infini::ops::nvidia {
void addmm_copy(const Context &, const Tensor &, const Tensor &, float);
}

namespace {
using namespace infini::ops;
using Contract = contracts::Addmm;
constexpr auto device = Device::Type::kNvidia;

void check(cublasStatus_t status, const char *operation) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": cuBLASLt status " +
                             std::to_string(static_cast<int>(status)));
}
void cleanup(const char *operation, int status) noexcept {
  if (status) std::fprintf(stderr, "InfiniOps Addmm %s failed (%d)\n", operation, status);
}

CUcontext active_context(const Context &context) {
  CUcontext current{}, stream_context{};
  CUdevice ordinal = -1;
  if (context.device.type() != device || !context.stream ||
      cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current ||
      cuCtxGetDevice(&ordinal) != CUDA_SUCCESS || ordinal < 0 ||
      static_cast<std::size_t>(ordinal) != context.device.index() ||
      cuStreamGetCtx(static_cast<CUstream>(context.stream), &stream_context) != CUDA_SUCCESS ||
      stream_context != current)
    return nullptr;
  return current;
}

// Plans retain this worker/context owner. The lookup itself holds no GPU
// resources, and cannot keep a retired context alive as a global cache.
class LtOwner {
 public:
  static std::shared_ptr<LtOwner> acquire(const Context &context) {
    const auto current = active_context(context);
    if (!current) throw std::invalid_argument("Addmm requires its owning CUDA context and stream");
    static thread_local std::map<CUcontext, std::weak_ptr<LtOwner>> owners;
    for (auto i = owners.begin(); i != owners.end();)
      if (i->second.expired()) i = owners.erase(i); else ++i;
    if (auto value = owners[current].lock()) return value;
    auto result = std::shared_ptr<LtOwner>(new LtOwner(context, current));
    owners[current] = result;
    return result;
  }
  ~LtOwner() noexcept {
    const auto entered = cuCtxPushCurrent(context_);
    cleanup("selecting handle context", entered);
    if (entered != CUDA_SUCCESS) return;
    cleanup("destroying Lt handle", cublasLtDestroy(handle_));
    CUcontext previous{};
    cleanup("restoring handle context", cuCtxPopCurrent(&previous));
    cleanup("releasing primary context", cuDevicePrimaryCtxRelease(ordinal_));
  }
  cublasLtHandle_t get(const Context &context) const {
    if (worker_ != std::this_thread::get_id() || active_context(context) != context_)
      throw std::invalid_argument("Addmm Plan requires its original worker and CUDA context");
    return handle_;
  }
  CUcontext context() const { return context_; }

 private:
  LtOwner(const Context &context, CUcontext current)
      : ordinal_(static_cast<CUdevice>(context.device.index())), worker_(std::this_thread::get_id()) {
    if (cuDevicePrimaryCtxRetain(&context_, ordinal_) != CUDA_SUCCESS)
      throw std::runtime_error("Addmm could not retain the primary CUDA context");
    if (context_ != current) {
      cleanup("releasing unqualified context", cuDevicePrimaryCtxRelease(ordinal_));
      throw std::invalid_argument("Addmm requires the owning primary CUDA context");
    }
    try {
      provider_detail::checked_create(handle_, cublasLtCreate, check, "create Addmm Lt handle");
    } catch (...) {
      cleanup("releasing failed handle context", cuDevicePrimaryCtxRelease(ordinal_));
      throw;
    }
  }
  CUdevice ordinal_;
  CUcontext context_{};
  std::thread::id worker_;
  cublasLtHandle_t handle_{};
};

bool float_aligned(const Tensor &tensor) {
  return reinterpret_cast<std::uintptr_t>(tensor.data()) % alignof(float) == 0;
}

bool fused_layout(const Contract::Args &a, const Contract::Attrs &attrs) {
  return attrs.full_fp32 && attrs.alpha == 1.f && attrs.beta == 1.f &&
         a.out.numel() && a.input.size(1) && a.bias.ndim() == 1 &&
         a.bias.size(0) == a.out.size(1) && a.bias.stride(0) == 1 &&
         a.input.IsContiguous() && a.out.IsContiguous() &&
         (a.other.IsContiguous() || (a.other.stride(0) == 1 &&
          a.other.stride(1) == static_cast<Tensor::Stride>(a.input.size(1))));
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  constexpr auto limit = std::numeric_limits<int>::max();
  if (args.input.size(0) > limit || args.input.size(1) > limit || args.out.size(1) > limit)
    return Support::No("Addmm requires int32 dimensions");
  for (const auto *tensor : {&args.input, &args.other, &args.bias, &args.out})
    if (tensor->dtype() != DataType::kFloat32 || tensor->device() != context.device ||
        !float_aligned(*tensor) || tensor->numel() > std::numeric_limits<std::size_t>::max() / (3 * sizeof(float)))
      return Support::No("Addmm requires FP32 operands on the context device with float-aligned storage");
  if (!active_context(context))
    return Support::No("Addmm requires an explicit stream in its active CUDA context");
  return Support::Yes();
}

// Keep the fused Lt epilogue for compact linear layers. Other FP32 layouts
// share the existing GEMM submission and never allocate outside Plan workspace.
class BroadcastPlan final : public sdk::Implementation<Contract> {
 public:
  BroadcastPlan(const Contract::Args &a, const Contract::Attrs &attrs) {
    if (!a.out.numel() || !a.input.size(1) || attrs.alpha == 0.f) return;
    if (!nvidia::gemm_blas_layout(a.input)) left_ = a.input.numel();
    if (!nvidia::gemm_blas_layout(a.other)) right_ = a.other.numel();
    if (!nvidia::gemm_blas_layout(a.out)) result_ = a.out.numel();
    gemm_.emplace(left_ ? compact(a.input, nullptr) : a.input,
                  right_ ? compact(a.other, nullptr) : a.other,
                  result_ ? compact(a.out, nullptr) : a.out, false);
  }
  std::size_t workspace_size_in_bytes() const override { return (left_ + right_ + result_) * sizeof(float); }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    if (!a.out.numel()) return;
    if (!gemm_) return nvidia::addmm_copy(ctx, a.bias, a.out, attrs.beta);
    provider_detail::check_workspace(ctx, workspace_size_in_bytes(), alignof(float),
                                     {&a.input, &a.other, &a.bias, &a.out});
    const auto handle = gemm_->bind_stream(ctx.stream);
    auto *work = static_cast<float *>(ctx.workspace);
    const auto lhs = left_ ? compact(a.input, work) : a.input;
    const auto rhs = right_ ? compact(a.other, work + left_) : a.other;
    const auto dst = result_ ? compact(a.out, work + left_ + right_) : a.out;
    if (left_) nvidia::addmm_copy(ctx, a.input, lhs, 1.f);
    if (right_) nvidia::addmm_copy(ctx, a.other, rhs, 1.f);
    // beta=0 must not propagate NaNs or infinities from the bias.
    if (attrs.beta != 0.f) nvidia::addmm_copy(ctx, a.bias, dst, 1.f);
    gemm_->submit(handle, lhs, rhs, dst, attrs.alpha, attrs.beta, 0, 0, true);
    if (result_) nvidia::addmm_copy(ctx, dst, a.out, 1.f);
  }
 private:
  static Tensor compact(const Tensor &x, void *ptr) {
    return Tensor(ptr, x.shape(), x.dtype(), x.device());
  }
  std::optional<nvidia::GemmSubmission> gemm_;
  std::size_t left_ = 0, right_ = 0, result_ = 0;
};

class AddmmPlan final : public sdk::Implementation<Contract> {
 public:
  AddmmPlan(const Context &context, const Contract::Args &args)
      : owner_(LtOwner::acquire(context)) {
    try {
      provider_detail::checked_create(operation_, [&](auto *out) {
        return cublasLtMatmulDescCreate(out, CUBLAS_COMPUTE_32F, CUDA_R_32F);
      }, check, "create Addmm descriptor");
      const bool compact = args.other.IsContiguous();
      const cublasOperation_t trans_a = compact ? CUBLAS_OP_N : CUBLAS_OP_T;
      const cublasOperation_t trans_b = CUBLAS_OP_N;
      check(cublasLtMatmulDescSetAttribute(operation_, CUBLASLT_MATMUL_DESC_TRANSA,
            &trans_a, sizeof(trans_a)), "set Addmm weight transpose");
      check(cublasLtMatmulDescSetAttribute(operation_, CUBLASLT_MATMUL_DESC_TRANSB,
            &trans_b, sizeof(trans_b)), "set Addmm input transpose");
      const auto epilogue = CUBLASLT_EPILOGUE_BIAS;
      check(cublasLtMatmulDescSetAttribute(operation_, CUBLASLT_MATMUL_DESC_EPILOGUE,
            &epilogue, sizeof(epilogue)), "set Addmm bias epilogue");
      const auto m = args.input.size(0), k = args.input.size(1), n = args.out.size(1);
      // Column-major transposed output: weight^T [N,K] times input^T [K,M].
      provider_detail::checked_create(weight_, [&](auto *out) {
        if (compact) return cublasLtMatrixLayoutCreate(out, CUDA_R_32F, n, k, n);
        return cublasLtMatrixLayoutCreate(out, CUDA_R_32F, k, n, k);
      }, check, "describe Addmm weight");
      provider_detail::checked_create(input_, [&](auto *out) {
        return cublasLtMatrixLayoutCreate(out, CUDA_R_32F, k, m, k);
      }, check, "describe Addmm input");
      provider_detail::checked_create(output_, [&](auto *out) {
        return cublasLtMatrixLayoutCreate(out, CUDA_R_32F, n, m, n);
      }, check, "describe Addmm output");
      provider_detail::checked_create(preference_, cublasLtMatmulPreferenceCreate, check, "create Addmm preference");
      constexpr std::size_t cap = INFINIOPS_NVIDIA_CUBLASLT_WORKSPACE_LIMIT_BYTES;
      check(cublasLtMatmulPreferenceSetAttribute(preference_, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &cap, sizeof(cap)), "set Addmm workspace budget");
      const std::uint32_t alignment = alignof(float);
      for (const auto attribute : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                                  CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                                  CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                                  CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES})
        check(cublasLtMatmulPreferenceSetAttribute(preference_, attribute,
              &alignment, sizeof(alignment)), "set Addmm binding alignment");
      cublasLtMatmulHeuristicResult_t result{};
      int count = 0;
      check(cublasLtMatmulAlgoGetHeuristic(owner_->get(context), operation_, weight_, input_,
            output_, output_, preference_, 1, &result, &count), "prepare Addmm heuristic");
      if (count != 1 || result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > cap)
        throw std::invalid_argument("no Lt Addmm algorithm within the configured workspace budget");
      algorithm_ = result.algo;
      workspace_ = result.workspaceSize;
    } catch (...) {
      release_descriptors();
      throw;
    }
  }
  ~AddmmPlan() noexcept override { release_descriptors(); }
  bool capture_safe() const override { return false; }
  std::size_t workspace_size_in_bytes() const override { return workspace_; }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    const auto handle = owner_->get(context);
    // The caller orders sequential runs. The handle checks the active
    // CUDA context and ownership of this stream at every submission.
    for (const auto *tensor : {&args.input, &args.other, &args.bias, &args.out})
      if (!tensor->data() || !float_aligned(*tensor))
        throw std::invalid_argument("Lt Addmm binding requires nonnull float-aligned storage");
    provider_detail::check_workspace(context, workspace_, 256,
                                     {&args.input, &args.other, &args.bias, &args.out});
    const void *bias = args.bias.data();
    check(cublasLtMatmulDescSetAttribute(operation_, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
          &bias, sizeof(bias)), "bind Addmm bias");
    constexpr float alpha = 1.f, beta = 0.f;
    auto *out = const_cast<void *>(args.out.data());
    // A submission failure can follow queued work: never choose another
    // algorithm or provider here. The caller retires Plan/workspace on failure.
    check(cublasLtMatmul(handle, operation_, &alpha, args.other.data(), weight_, args.input.data(), input_,
          &beta, out, output_, out, output_, &algorithm_, workspace_ ? context.workspace : nullptr,
          workspace_, static_cast<cudaStream_t>(context.stream)), "submit Lt Addmm");
  }

 private:
  void release_descriptors() noexcept {
    if (!operation_ && !input_ && !weight_ && !output_ && !preference_) return;
    const auto entered = cuCtxPushCurrent(owner_->context());
    cleanup("selecting descriptor context", entered);
    if (entered != CUDA_SUCCESS) return;
    if (preference_) cleanup("destroying preference", cublasLtMatmulPreferenceDestroy(preference_));
    if (output_) cleanup("destroying output layout", cublasLtMatrixLayoutDestroy(output_));
    if (input_) cleanup("destroying input layout", cublasLtMatrixLayoutDestroy(input_));
    if (weight_) cleanup("destroying weight layout", cublasLtMatrixLayoutDestroy(weight_));
    if (operation_) cleanup("destroying matmul descriptor", cublasLtMatmulDescDestroy(operation_));
    preference_ = nullptr; output_ = nullptr; input_ = nullptr; weight_ = nullptr; operation_ = nullptr;
    CUcontext previous{};
    cleanup("restoring descriptor context", cuCtxPopCurrent(&previous));
  }
  std::shared_ptr<LtOwner> owner_;
  cublasLtMatmulDesc_t operation_{};
  cublasLtMatrixLayout_t weight_{}, input_{}, output_{};
  cublasLtMatmulPreference_t preference_{};
  cublasLtMatmulAlgo_t algorithm_{};
  std::size_t workspace_ = 0;
};

struct nvidia_cublas_addmm final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cublas_addmm::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cublaslt.addmm.f32";
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
          -> std::unique_ptr<sdk::Implementation<Contract>> {
        if (!fused_layout(args, attrs)) return std::make_unique<BroadcastPlan>(args, attrs);
        return std::make_unique<AddmmPlan>(context, args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cublas_addmm)

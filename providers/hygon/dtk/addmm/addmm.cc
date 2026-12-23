#include <infini/ops/contracts/addmm.h>

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/add/exact_alias.h"
#include "../add_v2/qualification.h"
#include "../gemm/policy.h"
#include "../gemm/submission.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Addmm;
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;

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
                 const Contract::Attrs &attrs) {
  if (args.out.dtype() != DataType::kFloat32 || attrs.alpha != 1.f || attrs.beta != 1.f ||
      !args.input.size(0) || !args.input.size(1) || !args.other.size(1))
    return Support::No("Hygon composed Addmm requires a nonempty FP32 product and alpha=beta=1");
  int current = -1;
  if (Backend::GetDevice(&current) != Backend::kSuccess) current = -1;
  auto valid = hygon::qualify_gemm(context, {args.input, args.other, args.out}, current);
  if (!valid) return valid;
  // The second operation is an exact nonbroadcast alias of the GEMM output.
  // Qualify it before any submission; no retry follows a partial execution.
  return hygon::qualify_add(context, args.out, args.bias, args.out);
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
  AddmmPlan(const Context &context, const Contract::Args &args)
      : gemm_(args.input, args.other, args.out, false),
        fast_(use_row_bias_sgemm(args)), owner_(context.device.index()) {
    if (!fast_) add_ = std::make_unique<cuda_style::ExactAliasAddSubmission<Backend>>(
        args.out, args.bias, args.out);
  }

  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    static thread_local hygon::GemmHandlePool<Blas> handles;
    const auto handle = handles.get(owner_);
    gemm_.bind_stream(handle, static_cast<cudaStream_t>(context.stream));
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
    gemm_.run(handle, args.input, args.other, args.out, 0, 0, 1.f, 0.f);
    add_->run(static_cast<Backend::Stream>(context.stream), args.out.data(),
              args.bias.data(), const_cast<void *>(args.out.data()), 1.0);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
      throw std::runtime_error(std::string("submitting Addmm bias failed: ") +
                               cudaGetErrorString(error));
  }

 private:
  hygon::GemmSubmission gemm_;
  std::unique_ptr<cuda_style::ExactAliasAddSubmission<Backend>> add_;
  bool fast_;
  int owner_;
};

void register_addmm(sdk::Registry &registry) {
  registry.add<Contract>({"hygon.dtk.addmm.gemm_add.f32", Contract::hash, supports,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<AddmmPlan>(context, args);
      }, device});
  registry.set_default<Contract>(device, "hygon.dtk.addmm.gemm_add.f32");
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(hygon_dtk_addmm, register_addmm)

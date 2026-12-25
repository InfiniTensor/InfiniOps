#include <infini/ops/contracts/rms_norm_residual_fp32.h>

#include <common/maca_bfloat16.h>
#include <mcr/mc_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "../stream_context.h"

namespace {
using namespace infini::ops;
using Contract = contracts::RmsNormResidualFp32;
using BFloat = __maca_bfloat16;
constexpr auto device = Device::Type::kMetax;
constexpr unsigned threads = 256;
constexpr unsigned max_blocks = 65535;

__device__ float as_float(BFloat value) { return __bfloat162float(value); }
__device__ float as_float(float value) { return value; }

template <class T>
__device__ T rounded(float value);
template <>
__device__ float rounded<float>(float value) { return value; }
template <>
__device__ BFloat rounded<BFloat>(float value) { return __float2bfloat16(value); }

template <class Input, class Residual>
__device__ float residual_sum(const Input *input, const Residual *residual,
                             const BFloat *post_bf16, const float *post_fp32,
                             std::size_t index) {
  const float sum = as_float(input[index]) + as_float(residual[index]);
  if (post_bf16) return sum + as_float(post_bf16[index]);
  if (post_fp32) return sum + post_fp32[index];
  return sum;
}

template <class Input, class Residual, class Saved>
__global__ void residual_rms_norm(const Input *input, const Residual *residual,
                                 const Input *weight, const BFloat *post_bf16,
                                 const float *post_fp32, Input *out, Saved *saved,
                                 std::size_t rows, std::size_t width, float eps) {
  __shared__ float partial[threads];
  __shared__ float inv_rms;
  // A CTA owns each row. Grid-stride rows keep the launch valid for large batches.
  for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const auto base = row * width;
    float squared = 0.0f;
    for (std::size_t col = threadIdx.x; col < width; col += blockDim.x) {
      const auto index = base + col;
      const auto value = residual_sum(input, residual, post_bf16, post_fp32, index);
      saved[index] = rounded<Saved>(value);
      squared += value * value;
    }
    partial[threadIdx.x] = squared;
    __syncthreads();
    for (unsigned stride = threads / 2; stride; stride /= 2) {
      if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
      __syncthreads();
    }
    if (threadIdx.x == 0) inv_rms = rsqrtf(partial[0] / static_cast<float>(width) + eps);
    __syncthreads();
    for (std::size_t col = threadIdx.x; col < width; col += blockDim.x) {
      const auto index = base + col;
      // Recompute the unrounded FP32 value, never read the saved BF16 output.
      const auto value = residual_sum(input, residual, post_bf16, post_fp32, index);
      const float normalized = value * inv_rms;
      out[index] = rounded<Input>(normalized * as_float(weight[col]));
    }
    __syncthreads();
  }
}

bool supported_residual_dtype(DataType type) {
  return type == DataType::kBFloat16 || type == DataType::kFloat32;
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  // The contract validates byte spans, shape, epsilon and disjoint outputs.
  if (!supported_residual_dtype(args.input.dtype()) || args.weight.dtype() != args.input.dtype() ||
      !supported_residual_dtype(args.residual.dtype()) ||
      (args.post_residual && !supported_residual_dtype(args.post_residual->dtype())))
    return Support::No("MetaX residual RMSNorm needs matching BF16 or FP32 input and weight, and BF16 or FP32 residuals");
  constexpr auto max_elements = static_cast<std::size_t>(
      std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float);
  if (args.input.numel() > max_elements || args.weight.numel() > max_elements)
    return Support::No("MetaX residual RMSNorm exceeds the supported byte span");
  if (!metax::owns_stream(context))
    return Support::No("MetaX residual RMSNorm requires an owning device stream");
  return Support::Yes();
}

template <class Input, class Residual, class Saved>
void launch(const Context &context, const Contract::Args &args, float eps) {
  const auto rows = args.input.size(0);
  const auto blocks = static_cast<unsigned>(std::min<std::size_t>(rows, max_blocks));
  const BFloat *post_bf16 = nullptr;
  const float *post_fp32 = nullptr;
  if (args.post_residual) {
    if (args.post_residual->dtype() == DataType::kFloat32)
      post_fp32 = static_cast<const float *>(args.post_residual->data());
    else
      post_bf16 = static_cast<const BFloat *>(args.post_residual->data());
  }
  residual_rms_norm<Input, Residual, Saved>
      <<<blocks, threads, 0, static_cast<mcStream_t>(context.stream)>>>(
          static_cast<const Input *>(args.input.data()),
          static_cast<const Residual *>(args.residual.data()),
          static_cast<const Input *>(args.weight.data()), post_bf16, post_fp32,
          static_cast<Input *>(const_cast<void *>(args.out.data())),
          static_cast<Saved *>(const_cast<void *>(args.residual_out.data())),
          rows, args.input.size(1), eps);
}

template <class Residual>
void launch_for_output(const Context &context, const Contract::Args &args, float eps) {
  if (args.input.dtype() == DataType::kFloat32)
    launch<float, Residual, float>(context, args, eps);
  else if (args.residual_out.dtype() == DataType::kFloat32)
    launch<BFloat, Residual, float>(context, args, eps);
  else
    launch<BFloat, Residual, BFloat>(context, args, eps);
}

class Plan final : public sdk::Implementation<Contract> {
public:
  // This plan issues a single kernel with fixed launch geometry. Tensor
  // addresses stay bound, and every replay reads the current device data.
  explicit Plan(const Contract::Args &args)
      : capture_(args.input.numel() != 0) {}

  bool capture_safe() const override { return capture_; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (!args.input.numel()) return;
    const auto pending = mcPeekAtLastError();
    if (pending != mcSuccess)
      throw std::runtime_error(std::string("before MetaX residual RMSNorm: ") + mcGetErrorString(pending));
    const auto eps = static_cast<float>(attrs.eps);
    if (args.residual.dtype() == DataType::kFloat32)
      launch_for_output<float>(context, args, eps);
    else
      launch_for_output<BFloat>(context, args, eps);
    const auto error = mcPeekAtLastError();
    if (error != mcSuccess)
      throw std::runtime_error(std::string("MetaX residual RMSNorm launch: ") + mcGetErrorString(error));
  }

private:
  const bool capture_;
};

struct metax_maca_rms_norm_residual_fp32 final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_rms_norm_residual_fp32::publish(sdk::Registry &registry) {
  const std::string id = "metax.maca.rms_norm_residual_fp32";
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<Plan>(args);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_rms_norm_residual_fp32)

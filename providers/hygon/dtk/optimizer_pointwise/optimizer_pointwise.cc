#include <infini/ops/contracts/sqrt.h>
#include <infini/ops/contracts/mul_scalar.h>

#include <infini/ops/contracts/lerp_scalar.h>
#include <infini/ops/contracts/addcmul_scalar.h>
#include <infini/ops/contracts/addcdiv_scalar.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;
enum class Operation { Mul, Sqrt, Lerp, Addcmul, Addcdiv };

constexpr int kMaxStridedRank = 8;
constexpr unsigned kScaleThreads = 256;
constexpr unsigned kScaleMaxBlocks = 65535;

struct ScaleLayout {
  unsigned rank;
  std::size_t extent[kMaxStridedRank];
  std::size_t input_stride[kMaxStridedRank];
};

__global__ void scale_strided(const float *input, float *output, std::size_t count,
                              float factor, ScaleLayout layout) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    std::size_t linear = i;
    std::size_t offset = 0;
    for (unsigned axis = layout.rank; axis > 0; --axis) {
      const unsigned dimension = axis - 1;
      offset += (linear % layout.extent[dimension]) * layout.input_stride[dimension];
      linear /= layout.extent[dimension];
    }
    output[i] = input[offset] * factor;
  }
}

template <Operation Op>
__global__ void pointwise(const float *input, const float *left, const float *right,
                          float *output, std::size_t count, float scalar) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    const float x = input[i];
    if constexpr (Op == Operation::Sqrt) output[i] = sqrtf(x);

    else if constexpr (Op == Operation::Mul) output[i] = x * scalar;
    else if constexpr (Op == Operation::Lerp) {
      const float delta = left[i] - x;
      output[i] = fabsf(scalar) < 0.5f ? x + scalar * delta : left[i] - delta * (1.0f - scalar);
    } else if constexpr (Op == Operation::Addcmul) {
      if (scalar == 1.0f) output[i] = fmaf(left[i], right[i], x);
      else {
        const float product = left[i] * right[i];
        output[i] = fmaf(scalar, product, x);
      }
    } else {
      const float quotient = left[i] / right[i];
      output[i] = fmaf(scalar, quotient, x);
    }
  }
}

bool owns_device(const Context &context) {
  int current = -1;
  return context.stream && context.device.type() == device &&
         cudaGetDevice(&current) == cudaSuccess && current == context.device.index();
}

bool eligible(const Context &context, std::initializer_list<const Tensor *> tensors) {
  if (!owns_device(context)) return false;
  const auto shape = (*tensors.begin())->shape();
  for (const auto *tensor : tensors)
    if (tensor->shape() != shape || tensor->device() != context.device || tensor->dtype() != DataType::kFloat32 || !tensor->IsContiguous())
      return false;
  return true;
}

bool scalar_supported(double value) {
  if (!std::isfinite(value)) return true;
  if (std::fabs(value) > std::numeric_limits<float>::max()) return false;
  return value == 0.0 || static_cast<float>(value) != 0.0f;
}

template <Operation Op>
void launch(const Context &context, const Tensor &input, const Tensor *left, const Tensor *right,
            const Tensor &out, double scalar) {
  const auto count = out.numel();
  if (!count) return;
  const auto blocks = static_cast<unsigned>(std::min<std::size_t>(65535, 1 + (count - 1) / 256));
  pointwise<Op><<<blocks, 256, 0, static_cast<cudaStream_t>(context.stream)>>>(
      static_cast<const float *>(input.data()), left ? static_cast<const float *>(left->data()) : nullptr,
      right ? static_cast<const float *>(right->data()) : nullptr,
      static_cast<float *>(const_cast<void *>(out.data())), count, static_cast<float>(scalar));
  auto status = cudaPeekAtLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

Support supports_scale(const Context &context, const contracts::MulScalar::Args &args,
                       const contracts::MulScalar::Attrs &attrs) {
  if (!owns_device(context) || args.input.device() != context.device ||
      args.out.device() != context.device || args.input.dtype() != DataType::kFloat32 ||
      args.out.dtype() != DataType::kFloat32 || !args.out.IsContiguous() ||
      !scalar_supported(attrs.alpha))
    return Support::No("Hygon MulScalar requires FP32 tensors on the active device and contiguous output");
  if (!args.input.IsContiguous() && args.input.ndim() > kMaxStridedRank)
    return Support::No("Hygon MulScalar strided input rank exceeds the device launch layout");
  return Support::Yes();
}

class MulPlan final : public sdk::Implementation<contracts::MulScalar> {
  void execute(const Context &context, const contracts::MulScalar::Args &args,
               const contracts::MulScalar::Attrs &attrs) override {
    if (args.input.IsContiguous()) {
      launch<Operation::Mul>(context, args.input, nullptr, nullptr, args.out, attrs.alpha);
      return;
    }
    const std::size_t count = args.out.numel();
    if (count == 0) return;
    ScaleLayout layout{};
    layout.rank = static_cast<unsigned>(args.input.ndim());
    for (unsigned i = 0; i < layout.rank; ++i) {
      layout.extent[i] = args.input.size(i);
      layout.input_stride[i] = args.input.stride(i);
    }
    const unsigned blocks = static_cast<unsigned>(
        std::min<std::size_t>(kScaleMaxBlocks, 1 + (count - 1) / kScaleThreads));
    const auto stream = static_cast<cudaStream_t>(context.stream);
    scale_strided<<<blocks, kScaleThreads, 0, stream>>>(
        static_cast<const float *>(args.input.data()),
        static_cast<float *>(const_cast<void *>(args.out.data())),
        count, static_cast<float>(attrs.alpha), layout);
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("launch Hygon strided MulScalar: ") + cudaGetErrorString(status));
  }
};
class SqrtPlan final : public sdk::Implementation<contracts::Sqrt> {
  void execute(const Context &c, const contracts::Sqrt::Args &a, const contracts::Sqrt::Attrs &) override {
    launch<Operation::Sqrt>(c, a.input, nullptr, nullptr, a.out, 0);
  }
};
class LerpPlan final : public sdk::Implementation<contracts::LerpScalar> {
  void execute(const Context &c, const contracts::LerpScalar::Args &a, const contracts::LerpScalar::Attrs &attrs) override {
    launch<Operation::Lerp>(c, a.input, &a.end, nullptr, a.out, attrs.weight);
  }
};
template <class Contract, Operation Op>
class TernaryPlan final : public sdk::Implementation<Contract> {
  void execute(const Context &c, const typename Contract::Args &a, const typename Contract::Attrs &attrs) override {
    launch<Op>(c, a.input, &a.left, &a.right, a.out, attrs.value);
  }
};

template <class Contract, class Eligible, class Prepare>
void add(sdk::Registry &r, const char *name, Eligible eligible_fn, Prepare prepare) {
  const auto id = std::string(name) + ':' + Contract::hash;
  r.add<Contract>({id, Contract::hash, eligible_fn, prepare, device});
  r.set_default<Contract>(device, id);
}
struct hygon_dtk_optimizer_pointwise final {
  static void publish(sdk::Registry &r);
};

void hygon_dtk_optimizer_pointwise::publish(sdk::Registry &r) {
  auto no = [] { return Support::No("Hygon optimizer pointwise requires contiguous FP32 tensors on the active device"); };
  add<contracts::MulScalar>(r, "hygon.dtk.mul_scalar",
      supports_scale,
      [](const Context &, const auto &, const auto &) { return std::make_unique<MulPlan>(); });
  add<contracts::Sqrt>(r, "hygon.dtk.sqrt",
      [=](const Context &c, const auto &a, const auto &) { return eligible(c, {&a.input, &a.out}) ? Support::Yes() : no(); },
      [](const Context &, const auto &, const auto &) { return std::make_unique<SqrtPlan>(); });
  add<contracts::LerpScalar>(r, "hygon.dtk.lerp_scalar",
      [=](const Context &c, const auto &a, const auto &attrs) { return scalar_supported(attrs.weight) && eligible(c, {&a.input, &a.end, &a.out}) ? Support::Yes() : no(); },
      [](const Context &, const auto &, const auto &) { return std::make_unique<LerpPlan>(); });
  add<contracts::AddcmulScalar>(r, "hygon.dtk.addcmul_scalar",
      [=](const Context &c, const auto &a, const auto &attrs) { return scalar_supported(attrs.value) && eligible(c, {&a.input, &a.left, &a.right, &a.out}) ? Support::Yes() : no(); },
      [](const Context &, const auto &, const auto &) { return std::make_unique<TernaryPlan<contracts::AddcmulScalar, Operation::Addcmul>>(); });
  add<contracts::AddcdivScalar>(r, "hygon.dtk.addcdiv_scalar",
      [=](const Context &c, const auto &a, const auto &attrs) { return scalar_supported(attrs.value) && eligible(c, {&a.input, &a.left, &a.right, &a.out}) ? Support::Yes() : no(); },
      [](const Context &, const auto &, const auto &) { return std::make_unique<TernaryPlan<contracts::AddcdivScalar, Operation::Addcdiv>>(); });
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_optimizer_pointwise)

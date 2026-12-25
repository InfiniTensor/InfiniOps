#include <infini/ops/contracts/sqrt.h>
#include <infini/ops/contracts/div_scalar.h>
#include <infini/ops/contracts/lerp_scalar.h>
#include <infini/ops/contracts/addcmul_scalar.h>
#include <infini/ops/contracts/addcdiv_scalar.h>
#include <mcr/mc_runtime.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
enum class Operation { Sqrt, Div, Lerp, Addcmul, Addcdiv };

template <Operation Op>
__global__ void pointwise(const float *input, const float *left, const float *right,
                          float *output, std::size_t count, float scalar) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    const float x = input[i];
    if constexpr (Op == Operation::Sqrt) output[i] = sqrtf(x);
    else if constexpr (Op == Operation::Div) output[i] = x / scalar;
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

bool eligible(const Context &context, std::initializer_list<const Tensor *> tensors) {
  int current = -1;
  if (!context.stream || context.device.type() != device || mcGetDevice(&current) != mcSuccess || current != context.device.index())
    return false;
  for (const auto *tensor : tensors)
    if (tensor->device() != context.device || tensor->dtype() != DataType::kFloat32 || !tensor->IsContiguous())
      return false;
  return true;
}

template <Operation Op>
void launch(const Context &context, const Tensor &input, const Tensor *left, const Tensor *right,
            const Tensor &out, double scalar) {
  const auto count = out.numel();
  if (!count) return;
  const auto blocks = static_cast<unsigned>(std::min<std::size_t>(65535, 1 + (count - 1) / 256));
  pointwise<Op><<<blocks, 256, 0, static_cast<mcStream_t>(context.stream)>>>(
      static_cast<const float *>(input.data()), left ? static_cast<const float *>(left->data()) : nullptr,
      right ? static_cast<const float *>(right->data()) : nullptr,
      static_cast<float *>(const_cast<void *>(out.data())), count, static_cast<float>(scalar));
  auto status = mcPeekAtLastError();
  if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
}

class SqrtPlan final : public sdk::Implementation<contracts::Sqrt> {
  void execute(const Context &c, const contracts::Sqrt::Args &a, const contracts::Sqrt::Attrs &) override {
    launch<Operation::Sqrt>(c, a.input, nullptr, nullptr, a.out, 0);
  }
};
class DivPlan final : public sdk::Implementation<contracts::DivScalar> {
  void execute(const Context &c, const contracts::DivScalar::Args &a, const contracts::DivScalar::Attrs &attrs) override {
    launch<Operation::Div>(c, a.input, nullptr, nullptr, a.out, attrs.divisor);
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
struct metax_maca_optimizer_pointwise final {
  static void publish(sdk::Registry &r);
};

void metax_maca_optimizer_pointwise::publish(sdk::Registry &r) {
  auto no = [] { return Support::No("MetaX optimizer pointwise requires contiguous FP32 tensors on the active device"); };
  add<contracts::Sqrt>(r, "metax.maca.sqrt",
      [=](const Context &c, const auto &a, const auto &) { return eligible(c, {&a.input, &a.out}) ? Support::Yes() : no(); },
      [](const Context &, const auto &, const auto &) { return std::make_unique<SqrtPlan>(); });
  add<contracts::DivScalar>(r, "metax.maca.div_scalar",
      [=](const Context &c, const auto &a, const auto &) { return eligible(c, {&a.input, &a.out}) ? Support::Yes() : no(); },
      [](const Context &, const auto &, const auto &) { return std::make_unique<DivPlan>(); });
  add<contracts::LerpScalar>(r, "metax.maca.lerp_scalar",
      [=](const Context &c, const auto &a, const auto &) { return eligible(c, {&a.input, &a.end, &a.out}) ? Support::Yes() : no(); },
      [](const Context &, const auto &, const auto &) { return std::make_unique<LerpPlan>(); });
  add<contracts::AddcmulScalar>(r, "metax.maca.addcmul_scalar",
      [=](const Context &c, const auto &a, const auto &) { return eligible(c, {&a.input, &a.left, &a.right, &a.out}) ? Support::Yes() : no(); },
      [](const Context &, const auto &, const auto &) { return std::make_unique<TernaryPlan<contracts::AddcmulScalar, Operation::Addcmul>>(); });
  add<contracts::AddcdivScalar>(r, "metax.maca.addcdiv_scalar",
      [=](const Context &c, const auto &a, const auto &) { return eligible(c, {&a.input, &a.left, &a.right, &a.out}) ? Support::Yes() : no(); },
      [](const Context &, const auto &, const auto &) { return std::make_unique<TernaryPlan<contracts::AddcdivScalar, Operation::Addcdiv>>(); });
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_optimizer_pointwise)

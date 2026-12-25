#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/mul_scalar.h>

#include "../common/numeric.h"
#include "submission.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace infini::ops::cpu {
namespace {
bool contiguous_bytes(const Tensor &tensor, std::size_t &bytes) {
  if (tensor.shape().size() != tensor.strides().size())
    return false;
  const auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) /
                     tensor.element_size();
  bool empty = false;
  for (std::size_t i = 0; i < tensor.ndim(); ++i) {
    if (tensor.stride(i) < 0 || tensor.size(i) > limit)
      return false;
    empty = empty || tensor.size(i) == 0;
  }
  if (empty) {
    bytes = 0;
    return true;
  }
  std::size_t count = 1;
  for (std::size_t i = tensor.ndim(); i-- > 0;) {
    const auto size = tensor.size(i);
    if ((size > 1 && tensor.stride(i) != static_cast<std::ptrdiff_t>(count)) ||
        size > limit / count)
      return false;
    count *= size;
  }
  bytes = count * tensor.element_size();
  return true;
}

bool valid_address(const Tensor &tensor, std::size_t bytes) {
  const auto ptr = reinterpret_cast<std::uintptr_t>(tensor.data());
  return !bytes || (ptr && ptr % tensor.element_size() == 0 &&
                    ptr <= std::numeric_limits<std::uintptr_t>::max() - bytes);
}

bool valid_storage(const Tensor &input, const Tensor &out, std::size_t bytes) {
  if (!valid_address(input, bytes) || !valid_address(out, bytes))
    return false;
  const auto src = reinterpret_cast<std::uintptr_t>(input.data());
  const auto dst = reinterpret_cast<std::uintptr_t>(out.data());
  const bool overlap = bytes && src < dst + bytes && dst < src + bytes;
  return !overlap || (src == dst && input.strides() == out.strides());
}

Tensor metadata_only(Tensor tensor) {
  tensor.data() = nullptr;
  return tensor;
}

float float_alpha(double alpha) {
  if (std::isfinite(alpha) && std::fabs(alpha) > std::numeric_limits<float>::max())
    return std::copysign(std::numeric_limits<float>::infinity(), alpha);
  return static_cast<float>(alpha);
}

template <class T>
void submit_scalar_mul(const Tensor &input, const Tensor &out, std::size_t bytes, float multiplier) {
  const auto *src = static_cast<const T *>(input.data());
  auto *dst = static_cast<T *>(const_cast<void *>(out.data()));
  const auto count = bytes / sizeof(T);
#pragma omp parallel for
  for (std::size_t i = 0; i < count; ++i) {
    const float product = numeric_cast<float>(src[i]) * multiplier;
    if constexpr (std::is_same_v<T, infini::rt::BFloat16>) {
      // The scalar path canonicalizes NaNs independently of Cast and tensor Mul.
      dst[i] = std::isnan(product) ? T{std::uint16_t{0x7FC0}} : numeric_cast<T>(product);
    } else {
      dst[i] = numeric_cast<T>(product);
    }
  }
}
} // namespace

void submit_mul(const void *input, const void *other, void *out, DataType dtype,
                std::size_t count, std::size_t rank, BinaryLayout layout) {
  visit_numeric(dtype, [&](auto type) {
    using T = typename decltype(type)::type;
    using Compute = std::conditional_t<reduced_float<T>, float, T>;
    const auto *a = static_cast<const T *>(input);
    const auto *b = static_cast<const T *>(other);
    auto *c = static_cast<T *>(out);
#pragma omp parallel for
    for (std::size_t i = 0; i < count; ++i) {
      const auto ai = layout.input_contiguous ? i : strided_index(i, rank, layout.shape, layout.input_strides);
      const auto bi = layout.other_contiguous ? i : strided_index(i, rank, layout.shape, layout.other_strides);
      const auto ci = layout.out_contiguous ? i : strided_index(i, rank, layout.shape, layout.out_strides);
      c[ci] = numeric_cast<T>(numeric_cast<Compute>(a[ai]) * numeric_cast<Compute>(b[bi]));
    }
  });
}

bool ScalarMul::supports(const Tensor &input, const Tensor &out) {
  const auto type = input.dtype();
  if (input.device().type() != Device::Type::kCpu || input.device() != out.device() ||
      type != out.dtype() || input.shape() != out.shape() ||
      (type != DataType::kFloat32 && type != DataType::kFloat16 && type != DataType::kBFloat16))
    return false;
  std::size_t input_bytes = 0, out_bytes = 0;
  return contiguous_bytes(input, input_bytes) && contiguous_bytes(out, out_bytes) &&
         input_bytes == out_bytes && valid_storage(input, out, input_bytes);
}

ScalarMul::ScalarMul(const Tensor &input, double alpha, const Tensor &out)
    : input_(metadata_only(input)), out_(metadata_only(out)), alpha_(alpha) {
  if (!supports(input, out))
    throw std::invalid_argument("CPU scalar Mul: unsupported dtype/device/layout or alias");
  contiguous_bytes(input, bytes_);
}

void ScalarMul::run(const Tensor &input, double alpha, const Tensor &out) const {
  const std::equal_to<Tensor> same_metadata;
  if (!same_metadata(input, input_) || !same_metadata(out, out_) || std::memcmp(&alpha, &alpha_, sizeof(alpha)))
    throw std::invalid_argument("CPU scalar Mul: call metadata or alpha changed after Make");
  if (!valid_storage(input, out, bytes_))
    throw std::invalid_argument("CPU scalar Mul: call pointer or alias changed after Make");
  if (!bytes_)
    return;
  const float multiplier = float_alpha(alpha_);
  switch (input_.dtype()) {
  case DataType::kFloat32:
    return submit_scalar_mul<float>(input, out, bytes_, multiplier);
  case DataType::kFloat16:
    return submit_scalar_mul<infini::rt::Float16>(input, out, bytes_, multiplier);
  case DataType::kBFloat16:
    return submit_scalar_mul<infini::rt::BFloat16>(input, out, bytes_, multiplier);
  default:
    throw std::logic_error("unexpected prepared CPU scalar Mul dtype");
  }
}
} // namespace infini::ops::cpu

namespace {
using namespace infini::ops;
using Mul = contracts::Mul;
using MulScalar = contracts::MulScalar;
constexpr auto device = Device::Type::kCpu;

class MulPlan final : public sdk::Implementation<Mul> {
 public:
  explicit MulPlan(const Mul::Args &a) : geometry_(a.input, a.other, a.out) {}

  void execute(const Context &, const Mul::Args &a, const Mul::Attrs &) override {
    cpu::submit_mul(a.input.data(), a.other.data(), const_cast<void *>(a.out.data()),
                    geometry_.dtype(), geometry_.elements(), geometry_.rank(), geometry_.layout());
  }
 private:
  const cpu::BinaryGeometry geometry_;
};

class ScalarPlan final : public sdk::Implementation<MulScalar> {
 public:
  ScalarPlan(const MulScalar::Args &a, const MulScalar::Attrs &attrs)
      : submission_(a.input, attrs.alpha, a.out) {}
  void execute(const Context &, const MulScalar::Args &a, const MulScalar::Attrs &attrs) override {
    submission_.run(a.input, attrs.alpha, a.out);
  }
 private:
  cpu::ScalarMul submission_;
};

bool supported_context(const Context &ctx) {
  return ctx.device.type() == device && ctx.device.index() == 0 && !ctx.stream;
}

struct cpu_native_mul final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_mul::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_CPU_MUL_FROZEN_PROFILE
  const auto tensor_id = std::string("lm.native.cpu.mul.0:") + Mul::hash;
  const auto scalar_id = std::string("lm.native.cpu.mul.0:") + MulScalar::hash;
#else
  const std::string tensor_id = "cpu.native.mul";
  const std::string scalar_id = "cpu.native.mul_scalar";
#endif
  registry.add<Mul>({tensor_id, Mul::hash,
      [](const Context &ctx, const Mul::Args &, const Mul::Attrs &) {
        return supported_context(ctx) ? Support::Yes() : Support::No("pinned CPU Mul requires device 0 and null stream");
      },
      [](const Context &, const Mul::Args &a, const Mul::Attrs &) { return std::make_unique<MulPlan>(a); },
      device});
  registry.add<MulScalar>({scalar_id, MulScalar::hash,
      [](const Context &ctx, const MulScalar::Args &a, const MulScalar::Attrs &) {
        if (!supported_context(ctx))
          return Support::No("pinned CPU scalar Mul requires device 0 and null stream");
        if (!cpu::ScalarMul::supports(a.input, a.out))
          return Support::No("CPU scalar Mul: unsupported dtype/device/layout or alias");
        return Support::Yes();
      },
      [](const Context &, const MulScalar::Args &a, const MulScalar::Attrs &attrs) {
        return std::make_unique<ScalarPlan>(a, attrs);
      }, device});
#ifdef INFINIOPS_CPU_MUL_FROZEN_PROFILE
  registry.set_default<Mul>(device, tensor_id);
  registry.set_default<MulScalar>(device, scalar_id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_mul)

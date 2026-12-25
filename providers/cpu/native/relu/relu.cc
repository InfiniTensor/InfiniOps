#include <infini/ops/contracts/relu.h>

#include "../common/numeric.h"
#include "submission.h"

namespace infini::ops::cpu {
void submit_relu(const void *input, void *out, DataType dtype, UnaryLayout layout, bool snapshot_input) {
  visit_numeric(dtype, [&](auto type) {
    using T = typename decltype(type)::type;
    using Compute = std::conditional_t<reduced_float<T>, float, T>;
    const auto *src = static_cast<const T *>(input);
    auto *dst = static_cast<T *>(out);
    std::vector<T> copy;
    if (snapshot_input) {
      copy.resize(layout.elements);
#pragma omp parallel for
      for (std::size_t i = 0; i < layout.elements; ++i) {
        auto si = layout.input_contiguous ? i : strided_index(i, layout.rank, layout.input_shape, layout.input_strides);
        copy[i] = src[si];
      }
      src = copy.data();
      layout.input_contiguous = true;
    }

#pragma omp parallel for
    for (std::size_t i = 0; i < layout.elements; ++i) {
      const auto si = layout.input_contiguous ? i : strided_index(i, layout.rank, layout.input_shape, layout.input_strides);
      const auto di = layout.out_contiguous ? i : strided_index(i, layout.rank, layout.out_shape, layout.out_strides);
      if constexpr (std::is_unsigned_v<Compute>) {
        dst[di] = src[si];
      } else {
        dst[di] = numeric_cast<Compute>(src[si]) < Compute{0} ? numeric_cast<T>(Compute{0}) : src[si];
      }
    }
  });
}
} // namespace infini::ops::cpu

namespace {
using namespace infini::ops;
using Contract = contracts::Relu;
constexpr auto device = Device::Type::kCpu;

class ReluPlan final : public sdk::Implementation<Contract> {
 public:
  explicit ReluPlan(const Contract::Args &a)
      : geometry_(a.input, a.out), same_layout_(a.input.strides() == a.out.strides()) {
    if (a.out.numel()) {
      rules::unary_detail::byte_span(a.input, input_bytes_);
      rules::unary_detail::byte_span(a.out, out_bytes_);
    }
  }

  void execute(const Context &, const Contract::Args &a, const Contract::Attrs &) override {
    const auto input = reinterpret_cast<std::uintptr_t>(a.input.data());
    const auto out = reinterpret_cast<std::uintptr_t>(a.out.data());
    // Validation bounds both ranges and their alignment. Only the live address bindings can overlap.
    const bool snapshot = (input != out || !same_layout_) &&
        input < out + out_bytes_ && out < input + input_bytes_;
    cpu::submit_relu(a.input.data(), const_cast<void *>(a.out.data()), geometry_.dtype(),
                     geometry_.layout(), snapshot);
  }

 private:
  const cpu::UnaryGeometry geometry_;
  const bool same_layout_;
  std::size_t input_bytes_ = 0, out_bytes_ = 0;
};

struct cpu_native_relu final {
  static void publish(sdk::Registry &registry);
};

void cpu_native_relu::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_CPU_RELU_FROZEN_PROFILE
  const auto id = std::string("lm.native.cpu.relu.0:") + Contract::hash;
#else
  const std::string id = "cpu.native.relu";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &, const Contract::Attrs &) {
        return ctx.device.type() == device && ctx.device.index() == 0 && !ctx.stream
            ? Support::Yes() : Support::No("CPU ReLU requires device 0 and a null stream");
      },
      [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
        return std::make_unique<ReluPlan>(a);
      },
      device});
#ifdef INFINIOPS_CPU_RELU_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cpu_native_relu)

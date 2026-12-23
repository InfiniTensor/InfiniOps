#include "../../../../providers/hygon/dtk/topk_softmax/qualification.h"

#include <array>
#include <iostream>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::TopkSoftmax;
constexpr auto backend = Device::Type::kHygon;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

struct Buffers {
  std::array<float, 12> logits{};
  std::array<float, 4> weights{}, bias{};
  std::array<std::uint32_t, 4> indices{};
  std::array<std::int32_t, 4> token_indices{};
  std::array<std::uint8_t, 2> padding{};

  Contract::Args views(Device device, Tensor::Strides strides = {4, 1}) {
    return {Tensor(logits.data(), {2, 4}, DataType::kFloat32, device, strides),
            Tensor(bias.data(), {4}, DataType::kFloat32, device),
            Tensor(padding.data(), {2}, DataType::kBool, device),
            Tensor(weights.data(), {2, 2}, DataType::kFloat32, device),
            Tensor(indices.data(), {2, 2}, DataType::kUInt32, device),
            Tensor(token_indices.data(), {2, 2}, DataType::kInt32, device)};
  }
};

class ObservePlan final : public sdk::Kernel<Contract> {
public:
  explicit ObservePlan(const void *&observed) : observed_(observed) {}
  void execute(const Context &, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    require(attrs.renormalize && attrs.softcap == 0.5f && attrs.min_sum == 0.125f,
            "the prepared attrs must reach the live submission unchanged");
    observed_ = args.weights.data();
  }

private:
  const void *&observed_;
};
} // namespace

int main() {
  const Device device(backend, 0);
  const Context context(device);
  const auto args_for_bounds = [&](Tensor::Size tokens, Tensor::Size experts, Tensor::Size k) {
    return Contract::Args{Tensor(nullptr, {tokens, experts}, DataType::kFloat32, device),
                          std::nullopt, std::nullopt,
                          Tensor(nullptr, {tokens, k}, DataType::kFloat32, device),
                          Tensor(nullptr, {tokens, k}, DataType::kUInt32, device),
                          Tensor(nullptr, {tokens, k}, DataType::kInt32, device)};
  };
  require(bool(hygon::qualify_topk_softmax_layout(args_for_bounds(65535, 4, 2))),
          "last token grid row must be supported");
  require(!hygon::qualify_topk_softmax_layout(args_for_bounds(65536, 4, 2)),
          "oversize token grid must be rejected");
  require(!hygon::qualify_topk_softmax_layout(args_for_bounds(65535, 40000, 40000)),
          "rank by token index must fit int32");
  const void *observed = nullptr;
  sdk::Registry registry;
  registry.add<Contract>({"test.hygon.topk_softmax", Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return hygon::qualify_topk_softmax_layout(args);
      },
      [&](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<ObservePlan>(observed);
      }, backend});
  registry.freeze();
  Buffers first, second;
  const Contract::Attrs attrs{true, 0.5f, 0.125f};
  const auto rejected = registry.can_prepare<Contract>(context, first.views(device, {5, 1}), attrs);
  require(!rejected && rejected.reason == "Hygon TopkSoftmax requires contiguous storage",
          "the host Plan must enforce the pinned contiguous input domain");
  auto plan = registry.prepare<Contract>(context, first.views(device), attrs);
  require(!plan.workspace_size_in_bytes() && !plan.capture_safe(),
          "Hygon typed routing retains its workspace and capture policy");
  plan.run(context, second.views(device));
  require(observed == second.weights.data(), "execution must use the rebound output address");
  bool rejected_attrs = false;
  try {
    plan.run(context, first.views(device), {true, 0.5f, 0.25f});
  } catch (const std::invalid_argument &) {
    rejected_attrs = true;
  }
  require(rejected_attrs && observed == second.weights.data(),
          "changed attributes must be rejected before submission");
  std::cout << "HYGON_TOPK_SOFTMAX_QUALIFICATION_AND_PLAN_PASSED\n";
}

#include <infini/ops/contracts/add_v2.h>
#include <infini/ops/contracts/fused_add_rms_norm.h>
#include <infini/ops/contracts/rms_norm.h>
#include <infini/ops/experimental/session.h>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_assembled_providers(Registry &);
}

namespace infini::ops::examples {
INFINIOPS_INTERNAL void register_composed_norm_using_host(sdk::Registry &);
}

namespace {
using namespace infini::ops;
using Contract = contracts::FusedAddRmsNorm;

struct Fixture {
  std::vector<float> initial, expected;
  Tensor::Shape shape;
  Tensor::Strides strides;
};
struct Case {
  const char *name;
  DataType dtype;
  Fixture input, residual, weight;
  float epsilon;
};
#include "cases.h"

Tensor view(std::vector<float> &storage, const Fixture &fixture, Device device) {
  auto strides = fixture.strides;
  if (strides.empty()) {
    strides.resize(fixture.shape.size());
    std::ptrdiff_t stride = 1;
    for (auto i = fixture.shape.size(); i > 0; --i) {
      strides[i - 1] = stride;
      stride *= fixture.shape[i - 1];
    }
  }
  return Tensor(storage.data(), fixture.shape, DataType::kFloat32, device,
                strides);
}

void equal(const std::vector<float> &actual, const std::vector<float> &expected) {
  if (actual.size() != expected.size())
    throw std::runtime_error("unexpected fixture storage size");
  for (std::size_t i = 0; i < actual.size(); ++i)
    if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > 1e-6f)
      throw std::runtime_error("composed norm differs from the public golden");
}

void check(const sdk::Registry &registry, const Case &fixture) {
  const Context context(Device(Device::Type::kCpu));
  const Contract::Attrs attrs{fixture.epsilon};
  const Policy policy{"external.cpu.fused_add_rms_norm.composed"};
  if (fixture.dtype != DataType::kFloat32) {
    // Never reinterpret FP16/BF16 goldens as FP32 execution data.
    auto metadata = [&](const Fixture &value) {
      if (value.strides.empty())
        return Tensor(nullptr, value.shape, fixture.dtype, context.device);
      return Tensor(nullptr, value.shape, fixture.dtype, context.device, value.strides);
    };
    Contract::Args request{metadata(fixture.input), metadata(fixture.residual), std::nullopt};
    if (!fixture.weight.initial.empty())
      request.weight.emplace(metadata(fixture.weight));
    auto support = registry.can_prepare<Contract>(context, request, attrs, policy);
    if (support || support.reason != "composed norm requires CPU float32")
      throw std::runtime_error("unexpected low-precision support: " + support.reason);
    std::cout << fixture.name << " rejected as expected (FP32-only package)\n";
    return;
  }
  auto x = fixture.input.initial, r = fixture.residual.initial,
       w = fixture.weight.initial;
  const auto bind = [&](auto &source, auto &residual) {
    std::optional<Tensor> weight;
    if (!w.empty())
      weight.emplace(view(w, fixture.weight, context.device));
    return Contract::Args{view(source, fixture.input, context.device),
                          view(residual, fixture.residual, context.device),
                          weight};
  };
  auto args = bind(x, r);
  const Tensor transposed(x.data(), {2, 2}, DataType::kFloat32,
                          context.device, {1, 2});
  if (registry.can_prepare<Contract>(context,
          {transposed, args.residual, args.weight}, attrs, policy))
    throw std::runtime_error("composed support ignored the norm stride constraint");
  equal(r, fixture.residual.initial);

  auto plan = registry.prepare<Contract>(context, args, attrs, policy);
  if (plan.capture_safe() || plan.workspace_size_in_bytes() ||
      plan.provider_id() != policy.provider_id)
    throw std::runtime_error("unexpected composed plan metadata");
  plan.run(context, args);
  equal(x, fixture.input.expected);
  equal(r, fixture.residual.expected);
  equal(w, fixture.weight.expected);

  auto rebound_x = fixture.input.initial, rebound_r = fixture.residual.initial;
  auto rebound = bind(rebound_x, rebound_r);
  plan.run(context, rebound);
  equal(rebound_x, fixture.input.expected);
  equal(rebound_r, fixture.residual.expected);

  auto rejected_r = fixture.residual.initial;
  auto rejected_x = fixture.input.initial;
  const Contract::Args rejected{
      Tensor(nullptr, fixture.input.shape, DataType::kFloat32, context.device,
             fixture.input.strides),
      view(rejected_r, fixture.residual, context.device), args.weight};
  try {
    plan.run(context, rejected);
    throw std::runtime_error("null output binding was accepted");
  } catch (const std::invalid_argument &) {
    equal(rejected_x, fixture.input.initial);
    equal(rejected_r, fixture.residual.initial);
  }
  std::cout << fixture.name << " passed (golden, padding, rebind, rejected binding)\n";
}
using Add = contracts::AddV2;
using Norm = contracts::RmsNorm;

// Private child implementations restricted to this dense 1x2 test fixture.
struct PrivateAdd final : sdk::Kernel<Add> {
  void execute(const Context &, const Add::Args &args, const Add::Attrs &attrs) override {
    const auto *x = static_cast<const float *>(args.input.data());
    const auto *r = static_cast<const float *>(args.other.data());
    auto output = args.out;
    auto *out = static_cast<float *>(output.data());
    for (std::size_t i = 0; i < 2; ++i)
      out[i] = x[i] + static_cast<float>(attrs.alpha) * r[i];
  }
};

struct PrivateNorm final : sdk::Kernel<Norm> {
  void execute(const Context &, const Norm::Args &args, const Norm::Attrs &attrs) override {
    const auto *r = static_cast<const float *>(args.input.data());
    const auto *w = static_cast<const float *>(args.weight.data());
    auto output = args.out;
    auto *out = static_cast<float *>(output.data());
    const float scale = 1.F / std::sqrt((r[0] * r[0] + r[1] * r[1]) / 2 + attrs.eps);
    for (std::size_t i = 0; i < 2; ++i)
      out[i] = r[i] * w[i] * scale;
  }
};

template <class Child, class Implementation>
void add_child(sdk::Registry &registry, std::string id, const void *rejected_out = nullptr) {
  registry.add<Child>({
      std::move(id), Child::hash,
      [rejected_out](const Context &, const auto &bindings, const auto &) {
        return rejected_out && bindings.out.data() == rejected_out
            ? Support::No("private child rejected rebound output")
            : Support::Yes();
      },
      [](const Context &, const auto &, const auto &) { return std::make_unique<Implementation>(); },
      Device::Type::kCpu});
}

void check_private_children() {
  const Context context(Device(Device::Type::kCpu));
  const Contract::Attrs attrs{0.01f};
  const Device device = context.device;
  std::vector<float> x{1, 2}, r{3, 4}, w{2, 1};
  std::vector<float> rejected_input{1, 2}, untouched_residual{3, 4};
  const Contract::Args args{Tensor(x.data(), {1, 2}, DataType::kFloat32, device),
                            Tensor(r.data(), {1, 2}, DataType::kFloat32, device),
                            Tensor(w.data(), {2}, DataType::kFloat32, device)};
  {
    sdk::Registry incomplete;
    sdk::register_assembled_providers(incomplete);
    incomplete.freeze();
    if (incomplete.can_prepare<Contract>(context, args, attrs))
      throw std::runtime_error("missing private children fell back to the host");
  }
  auto prepared = [&] {
    sdk::Registry private_registry;
    sdk::register_assembled_providers(private_registry);
    add_child<Add, PrivateAdd>(private_registry, "test.private.add");
    add_child<Norm, PrivateNorm>(private_registry, "test.private.norm", rejected_input.data());
    const Policy recipe{"external.cpu.fused_add_rms_norm.composed"};
    private_registry.freeze_with_candidates({recipe.provider_id});
    namespace tuning = experimental::tuning;
    tuning::SelectionSession request(private_registry,
        {"fixture", tuning::ExecutionMode::Eager, 0}, [](const Context &) noexcept {});
    const auto probe = request.probe<Contract>(context, args, attrs, {}, recipe);
    if (private_registry.can_prepare<Contract>(context, args, attrs) ||
        probe.route != tuning::Route::Decomposition || !probe.eligible ||
        request.probe<Contract>(context, args, attrs, {"missing"}, recipe).eligible)
      throw std::runtime_error("unexpected coverage or explicit selection changed");
    return request.prepare<Contract>(context, args, attrs, {}, recipe);
  }();
  prepared.run(context, args);
  const float root = std::sqrt(26.F + attrs.epsilon);
  equal(r, {4, 6});
  equal(x, {8 / root, 6 / root});
  std::cout << "PASS private children after Registry destruction\n";
  const Contract::Args bad_rebind{
      Tensor(rejected_input.data(), {1, 2}, DataType::kFloat32, device),
      Tensor(untouched_residual.data(), {1, 2}, DataType::kFloat32, device), args.weight};
  try {
    prepared.run(context, bad_rebind);
    throw std::runtime_error("private child accepted a rejected rebound");
  } catch (const std::invalid_argument &error) {
    if (std::string(error.what()) != "private child rejected rebound output")
      throw;
    equal(rejected_input, {1, 2});
    equal(untouched_residual, {3, 4});
  }
  std::cout << "PASS rebound checked before any child wrote output\n";

  for (const bool cycle_during_query : {true, false}) {
    sdk::Registry cyclic;
    cyclic.add_composed<Contract>(
        "test.cycle", Device::Type::kCpu,
        [](const Context &, const auto &, const auto &) { return Support::Yes(); },
        [cycle_during_query](const sdk::Registry &owner, const Context &ctx,
                            const auto &bindings, const auto &attributes) {
          return cycle_during_query ? owner.can_prepare<Contract>(ctx, bindings, attributes)
                                    : Support::Yes();
        },
        [](const sdk::Registry &owner, const Context &ctx, const auto &bindings,
           const auto &attributes) {
          owner.prepare<Contract>(ctx, bindings, attributes);
          return std::unique_ptr<sdk::Kernel<Contract>>{};
        });
    cyclic.freeze();
    const auto support = cyclic.can_prepare<Contract>(context, args, attrs);
    if (cycle_during_query && (support || support.reason.find("dependency cycle") == std::string::npos))
      throw std::runtime_error("child support cycle was not rejected");
    try {
      cyclic.prepare<Contract>(context, args, attrs);
      throw std::runtime_error("cyclic composition prepared");
    } catch (const std::invalid_argument &error) {
      if (std::string(error.what()).find("dependency cycle") == std::string::npos)
        throw;
    }
  }
  std::cout << "PASS composition cycles during qualification and preparation\n";
}
} // namespace

int main() {
  try {
    const auto before = sdk::global_registry().provider_ids<Contract>();
    sdk::Registry external;
    examples::register_composed_norm_using_host(external);
    external.freeze();
    for (const auto &fixture : cases)
      check(external, fixture);
    check_private_children();
    if (sdk::global_registry().provider_ids<Contract>() != before)
      throw std::runtime_error("composition changed the installed host defaults");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

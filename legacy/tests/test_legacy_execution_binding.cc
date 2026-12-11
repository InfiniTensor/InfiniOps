#include <infini/ops.h>

#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

// This is an object-protocol test with instrumented native stand-ins. It does
// not qualify a real kernel, GPU platform, model, or performance result.
namespace infini::ops::binding_test {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class Call> void invalid(Call call, const std::string &reason) {
  try {
    call();
  } catch (const std::invalid_argument &error) {
    require(std::string(error.what()).find(reason) != std::string::npos,
            "rejection had the wrong reason");
    return;
  }
  throw std::runtime_error("expected invalid_argument was not raised");
}
struct ProbeConfig final : Config {
  int marker = 17;
  std::shared_ptr<int> owner = std::make_shared<int>(1);
  std::unique_ptr<Config> Clone() const override {
    return std::make_unique<ProbeConfig>(*this);
  }
};
struct ProbeHandle final : Handle {
  std::shared_ptr<int> owner = std::make_shared<int>(1);
  mutable int allocations = 0;
  std::unique_ptr<Handle> Clone() const override {
    return std::make_unique<ProbeHandle>(*this);
  }
  WorkspaceLease acquire_workspace(std::size_t) const override {
    ++allocations;
    throw std::runtime_error("prepared execution acquired transient workspace");
  }
};
struct ResourceStats {
  int clones = 0;
  int destroyed_clones = 0;
  int allocations = 0;
  int released_leases = 0;
  bool throw_clone = false;
  bool empty_clone = false;
  bool empty_lease = false;
  bool expect_live_lease = false;
  std::size_t lease_bytes = 64;
  std::weak_ptr<void> last_lease;
};
struct ResourceHandle final : Handle {
  std::shared_ptr<ResourceStats> stats = std::make_shared<ResourceStats>();
  std::shared_ptr<int> owner = std::make_shared<int>(1);
  std::array<void *, 3> clone_streams{};
  void *clone_workspace = nullptr;
  std::size_t clone_workspace_bytes = 0;
  int marker = 0;
  bool is_clone = false;
  bool change_clone_stream = false;
  bool change_clone_workspace = false;
  ~ResourceHandle() override {
    if (is_clone)
      ++stats->destroyed_clones;
  }
  std::unique_ptr<Handle> Clone() const override {
    ++stats->clones;
    if (stats->throw_clone)
      throw std::runtime_error("source Handle Clone failed");
    if (stats->empty_clone)
      return {};
    auto result = std::make_unique<ResourceHandle>(*this);
    result->is_clone = true;
    ++result->marker;
    if (change_clone_stream)
      result->set_stream(clone_streams.at(result->marker));
    if (change_clone_workspace) {
      result->set_workspace(clone_workspace);
      result->set_workspace_size_in_bytes(clone_workspace_bytes);
    }
    return result;
  }
  WorkspaceLease acquire_workspace(std::size_t bytes) const override {
    ++stats->allocations;
    require(bytes == 32, "allocator received a different native budget");
    if (stats->empty_lease)
      return {};
    auto tracker = stats;
    std::shared_ptr<void> allocation(
        new unsigned char[stats->lease_bytes], [tracker](void *pointer) {
          delete[] static_cast<unsigned char *>(pointer);
          ++tracker->released_leases;
        });
    stats->last_lease = allocation;
    return {std::move(allocation), stats->lease_bytes};
  }
};
struct Counters {
  int prepared = 0;
  int destroyed = 0;
  int entered = 0;
  int workspace_checks = 0;
  int queries = 0;
  bool query_allowed = true;
  bool short_constructor_allowed = true;
  const void *last_object = nullptr;
  void *last_stream = nullptr;
  void *last_workspace = nullptr;
  std::size_t last_workspace_bytes = 0;
  bool last_handle_present = false;
  void *last_handle_stream = nullptr;
  void *last_handle_workspace = nullptr;
  std::size_t last_handle_workspace_bytes = 0;
  int last_handle_marker = -1;
  std::weak_ptr<int> last_handle_owner;
  bool throw_after_write = false;
};

template <class Family>
struct ConstructorState : compat::StoredExecution<Family> {
  inline static int destroyed = 0;
  ConstructorState()
      : compat::StoredExecution<Family>(Device(Device::Type::kCpu)) {}
  ~ConstructorState() override { ++destroyed; }
  std::size_t workspace_size_in_bytes() const override { return 0; }
  bool capture_safe() const override { return false; }
  bool has_binding() const override { return false; }
  void reset_owner() noexcept override {}
  void run_binding(const Context &, const typename Family::Args &,
                   const typename Family::InvocationState &) override {
    throw std::runtime_error("constructor fixture must never execute");
  }
};
using AddConstructorState = ConstructorState<compat::ExecutionFamily<Add>>;
using RmsConstructorState = ConstructorState<compat::ExecutionFamily<RmsNorm>>;
struct MultipleFamilies final : AddConstructorState, RmsConstructorState {};

template <int Id> class AddNative final : public Add {
public:
  inline static Counters counters{};
  static bool supports(const Config &config, Tensor input, Tensor other,
                       double alpha, Tensor out) {
    ++counters.queries;
    // Deliberately a constructor-domain query, not an execution predicate.
    // The already selected native object can execute other live alpha values.
    return counters.query_allowed &&
           (typeid(config) == typeid(Config) ||
            dynamic_cast<const ProbeConfig *>(&config)) &&
           alpha <= 2 && input.dtype() == DataType::kFloat32 &&
           input.shape() == other.shape() && input.shape() == out.shape();
  }
  static bool supports(const Config &config, Tensor input, Tensor other,
                       Tensor out) {
    if (!counters.short_constructor_allowed) {
      ++counters.queries;
      return false;
    }
    return supports(config, input, other, 1.0, out);
  }
  AddNative(const Config &config, Tensor input, Tensor other, double alpha,
            Tensor out)
      : Add(input, other, alpha, out),
        marker_(dynamic_cast<const ProbeConfig *>(&config)
                    ? dynamic_cast<const ProbeConfig &>(config).marker
                    : -1) {
    ++counters.prepared;
  }
  AddNative(const Config &config, Tensor input, Tensor other, Tensor out)
      : AddNative(config, input, other, 1.0, out) {}
  ~AddNative() override { ++counters.destroyed; }
  std::size_t workspace_size_in_bytes() const override { return 32; }
  bool capture_safe() const override { return true; }
  void operator()(Tensor input, Tensor other, double alpha,
                  Tensor out) const override {
    ++counters.workspace_checks;
    if (!workspace_ || workspace_size_in_bytes_ < 32)
      throw std::invalid_argument("native workspace is missing or too small");
    ++counters.entered;
    counters.last_object = this;
    counters.last_stream = stream_;
    counters.last_workspace = workspace_;
    counters.last_workspace_bytes = workspace_size_in_bytes_;
    counters.last_handle_present = bool(handle_ptr_);
    counters.last_handle_stream = handle_ptr_ ? handle_ptr_->stream() : nullptr;
    counters.last_handle_workspace =
        handle_ptr_ ? handle_ptr_->workspace() : nullptr;
    counters.last_handle_workspace_bytes =
        handle_ptr_ ? handle_ptr_->workspace_size_in_bytes() : 0;
    const auto *resource =
        dynamic_cast<const ResourceHandle *>(handle_ptr_.get());
    counters.last_handle_marker = resource ? resource->marker : -1;
    counters.last_handle_owner =
        resource ? resource->owner : std::weak_ptr<int>{};
    if (resource && resource->stats->expect_live_lease)
      require(!resource->stats->last_lease.expired(),
              "workspace lease was released before native execution");
    if constexpr (Id == 1)
      require(handle_ptr_ && handle_ptr_->stream() == stream_ &&
                  handle_ptr_->workspace() == workspace_ &&
                  handle_ptr_->workspace_size_in_bytes() ==
                      workspace_size_in_bytes_,
              "canonical native Handle and execution fields diverged");
    const auto *config = dynamic_cast<const ProbeConfig *>(config_ptr_.get());
    require((config && config->marker == marker_ && config->owner) ||
                (!config && config_ptr_ &&
                 typeid(*config_ptr_) == typeid(Config) && marker_ == -1),
            "native lost its owning typed Config snapshot");
    auto *result = static_cast<float *>(out.data());
    if (alpha == 13)
      throw std::invalid_argument("native rejected live alpha");
    if (alpha == 99 || counters.throw_after_write) {
      result[0] = -99;
      throw std::runtime_error("native failed after write");
    }
    const auto *left = static_cast<const float *>(input.data());
    const auto *right = static_cast<const float *>(other.data());
    for (std::size_t n = 0; n < out.numel(); ++n)
      result[n] = left[n] + static_cast<float>(alpha) * right[n];
  }

private:
  int marker_;
};
using PinnedAdd = AddNative<0>;
using OrdinaryAdd = AddNative<1>;
using OtherAdd = AddNative<2>;

class RmsNative final : public RmsNorm {
public:
  inline static Counters counters{};
  static bool supports(Tensor input, Tensor weight, float, Tensor out) {
    return input.dtype() == DataType::kFloat32 && input.ndim() == 2 &&
           input.shape() == out.shape() && weight.numel() == out.size(-1);
  }
  static bool supports(Tensor input, Tensor weight, Tensor out) {
    return supports(input, weight, 1e-6f, out);
  }
  RmsNative(Tensor input, Tensor weight, float eps, Tensor out)
      : RmsNorm(input, weight, eps, out) {
    ++counters.prepared;
  }
  RmsNative(Tensor input, Tensor weight, Tensor out)
      : RmsNative(input, weight, 1e-6f, out) {}
  ~RmsNative() override { ++counters.destroyed; }
  void operator()(Tensor input, Tensor weight, float eps,
                  Tensor out) const override {
    ++counters.entered;
    counters.last_object = this;
    const auto *x = static_cast<const float *>(input.data());
    const auto *w = static_cast<const float *>(weight.data());
    auto *y = static_cast<float *>(out.data());
    float squares = 0;
    for (std::size_t n = 0; n < out.numel(); ++n)
      squares += x[n] * x[n];
    const float factor = 1.f / std::sqrt(squares / out.numel() + eps);
    for (std::size_t n = 0; n < out.numel(); ++n)
      y[n] = x[n] * w[n] * factor;
  }
};
} // namespace infini::ops::binding_test

namespace infini::ops::sdk {
const Registry &global_registry() {
  static auto registry = [] {
    auto value = std::make_unique<Registry>();
    // The test deliberately supplies the migration qualification tag to fake
    // native objects, so it can inspect the selected object's exact lifetime.
    compat::Binding<Add>::add<binding_test::PinnedAdd>(
        *value, "test.pinned.add", Device::Type::kCpu, 0,
        compat::legacy_interface_only);
    compat::Binding<Add>::add<binding_test::OrdinaryAdd>(
        *value, "test.ordinary.add", Device::Type::kCpu, 1);
    compat::Binding<Add>::add<binding_test::OtherAdd>(
        *value, "test.other.add", Device::Type::kCpu, 2,
        compat::legacy_interface_only);
    compat::Binding<RmsNorm>::add<binding_test::RmsNative>(
        *value, "test.pinned.rms", Device::Type::kCpu, 0,
        compat::legacy_interface_only);
    value->freeze();
    return value;
  }();
  return *registry;
}
} // namespace infini::ops::sdk

int main() {
  try {
    using namespace infini::ops;
    using namespace infini::ops::binding_test;
    const Device cpu(Device::Type::kCpu);
    {
      invalid([] { Operator<Add> empty{std::unique_ptr<compat::PlanState>{}}; },
              "prepared execution family differs from operator");
      const auto rms_destroyed = RmsConstructorState::destroyed;
      invalid(
          [] {
            Operator<Add> wrong_key{std::make_unique<RmsConstructorState>()};
          },
          "prepared execution family differs from operator");
      require(RmsConstructorState::destroyed == rms_destroyed + 1,
              "wrong-Key constructor did not release rejected state");

      auto multiple = std::make_unique<MultipleFamilies>();
      auto *wrong_branch = static_cast<compat::PlanState *>(
          static_cast<RmsConstructorState *>(multiple.get()));
      auto *cross_cast =
          dynamic_cast<compat::StoredExecution<compat::ExecutionFamily<Add>> *>(
              wrong_branch);
      require(cross_cast &&
                  static_cast<compat::PlanState *>(cross_cast) != wrong_branch,
              "multiple-inheritance fixture did not use a different base "
              "subobject");
      const auto add_destroyed = AddConstructorState::destroyed;
      const auto both_destroyed = RmsConstructorState::destroyed;
      multiple.release();
      invalid(
          [&] {
            Operator<Add> wrong_path{
                std::unique_ptr<compat::PlanState>(wrong_branch)};
          },
          "prepared execution family differs from operator");
      require(AddConstructorState::destroyed == add_destroyed + 1 &&
                  RmsConstructorState::destroyed == both_destroyed + 1,
              "wrong-subobject rejection did not destroy the complete state");

      auto correct_owner = std::make_unique<MultipleFamilies>();
      auto *correct_branch =
          static_cast<AddConstructorState *>(correct_owner.get());
      correct_owner.release();
      Operator<Add> correct{std::unique_ptr<compat::PlanState>(correct_branch)};
      require(
          &correct.prepared_execution() == correct_branch,
          "validated state accessor changed the accepted base-subobject path");
    }
    std::array<float, 2> left{1, 3}, right{2, 4}, output{};
    auto tensor = [&](void *data) {
      return Tensor(data, {2}, DataType::kFloat32, cpu);
    };
    const auto a = tensor(left.data()), b = tensor(right.data());
    const auto out = tensor(output.data());
    std::array<unsigned char, 64> workspace{};
    int stream = 1;
    Handle handle;
    handle.set_stream(&stream);
    handle.set_workspace(workspace.data());
    handle.set_workspace_size_in_bytes(workspace.size());
    ProbeConfig pinned;
    pinned.set_implementation_index(0);
    require(Add::CanMake(pinned, a, b, 2.0, out) &&
                !Add::CanMake(pinned, a, b, 4.0, out),
            "constructor CanMake domain was broadened");

    {
      const auto prepared = PinnedAdd::counters.prepared;
      auto instance = Add::Make(pinned, a, b, 2.0, out);
      require(instance->workspace_size_in_bytes() == 32 &&
                  instance->capture_safe() &&
                  instance->prepared_execution().prepared_device() == cpu,
              "prepared workspace/capture properties were lost");
      PinnedAdd::counters.short_constructor_allowed = false;
      require(!Add::CanMake(pinned, a, b, out),
              "short constructor query fixture did not reject");
      const auto queries = PinnedAdd::counters.queries;
      (*instance)(handle, a, b, 2.0, out);
      require(output == std::array<float, 2>{5, 11}, "full Add output differs");
      const void *identity = PinnedAdd::counters.last_object;
      (*instance)(handle, a, b, 4.0, out);
      require(output == std::array<float, 2>{9, 19},
              "live alpha did not reach the selected native object");
      (*instance)(handle, a, b, out);
      require(output == std::array<float, 2>{3, 7},
              "Add short overload did not apply its formal default alpha=1");
      (*instance)(handle, a, b, 2.0, out);
      require(
          PinnedAdd::counters.prepared == prepared + 1 &&
              PinnedAdd::counters.last_object == identity &&
              PinnedAdd::counters.queries == queries,
          "legacy execution requeried construction or replaced native state");
      PinnedAdd::counters.short_constructor_allowed = true;

      const auto entries = PinnedAdd::counters.entered;
      ProbeHandle missing;
      invalid([&] { (*instance)(missing, a, b, out); }, "workspace");
      missing.set_workspace(workspace.data());
      missing.set_workspace_size_in_bytes(31);
      invalid([&] { (*instance)(missing, a, b, out); }, "workspace");
      const Device other_device(Device::Type::kCpu, 1);
      const Tensor other_a(left.data(), {2}, DataType::kFloat32, other_device);
      const Tensor other_b(right.data(), {2}, DataType::kFloat32, other_device);
      const Tensor other_out(output.data(), {2}, DataType::kFloat32,
                             other_device);
      invalid([&] { (*instance)(handle, other_a, other_b, other_out); },
              "dispatch tensor differs from context device");
      const Tensor malformed(left.data(), Tensor::Shape{2}, DataType::kFloat32,
                             cpu, Tensor::Strides{});
      invalid([&] { (*instance)(handle, malformed, b, out); }, "rank mismatch");
      require(PinnedAdd::counters.entered == entries &&
                  missing.allocations == 0,
              "binding boundary failure executed native or acquired workspace");

      output = {0, 0};
      invalid([&] { (*instance)(handle, a, b, 13.0, out); },
              "native rejected live alpha");
      require(output == std::array<float, 2>{0, 0},
              "native rejection unexpectedly wrote output");
      const auto other_prepared = OtherAdd::counters.prepared;
      const auto ordinary_prepared = OrdinaryAdd::counters.prepared;
      const auto before_failure = PinnedAdd::counters.entered;
      bool failed = false;
      try {
        (*instance)(handle, a, b, 99.0, out);
      } catch (const std::runtime_error &error) {
        failed = std::string(error.what()) == "native failed after write";
      }
      require(failed && output[0] == -99 &&
                  PinnedAdd::counters.entered == before_failure + 1 &&
                  PinnedAdd::counters.prepared == prepared + 1 &&
                  OtherAdd::counters.prepared == other_prepared &&
                  OrdinaryAdd::counters.prepared == ordinary_prepared,
              "execution failure was rewritten, retried, or changed provider");
      (*instance)(handle, a, b, out);
      require(output == std::array<float, 2>{3, 7} &&
                  PinnedAdd::counters.last_object == identity,
              "original instance was unusable after its native exception");
    }

    {
      auto short_instance = Add::Make(pinned, a, b, out);
      const auto prepared = PinnedAdd::counters.prepared;
      (*short_instance)(handle, a, b, 2.0, out);
      require(output == std::array<float, 2>{5, 11} &&
                  PinnedAdd::counters.prepared == prepared,
              "short preparation could not execute the full formal overload");
    }

    {
      const auto destroyed = PinnedAdd::counters.destroyed;
      std::weak_ptr<int> config_owner, handle_owner;
      auto instance = [&] {
        ProbeConfig local;
        local.set_implementation_index(0);
        config_owner = local.owner;
        const auto local_a = tensor(left.data()),
                   local_b = tensor(right.data());
        const auto local_out = tensor(output.data());
        auto value = Add::Make(local, local_a, local_b, 2.0, local_out);
        local.marker = -1;
        return value;
      }();
      require(!config_owner.expired(), "prepared Config snapshot was borrowed");
      {
        ProbeHandle local;
        handle_owner = local.owner;
        local.set_stream(&stream);
        local.set_workspace(workspace.data());
        local.set_workspace_size_in_bytes(workspace.size());
        (*instance)(local, a, b, out);
        local.set_workspace(nullptr);
      }
      require(!handle_owner.expired(),
              "public prepared wrapper lost Handle Clone");
      const Operator<Add> &constant = *instance;
      constant(a, b, 2.0, out);
      require(output == std::array<float, 2>{5, 11} &&
                  PinnedAdd::counters.last_stream == &stream &&
                  PinnedAdd::counters.last_workspace == workspace.data() &&
                  PinnedAdd::counters.last_workspace_bytes == workspace.size(),
              "const cross-overload execution lost retained context");
      int next_stream = 2;
      std::array<unsigned char, 96> next_workspace{};
      Handle next;
      next.set_stream(&next_stream);
      next.set_workspace(next_workspace.data());
      next.set_workspace_size_in_bytes(next_workspace.size());
      (*instance)(next, a, b, out);
      constant(a, b, 2.0, out);
      require(handle_owner.expired() &&
                  PinnedAdd::counters.last_stream == &next_stream &&
                  PinnedAdd::counters.last_workspace == next_workspace.data() &&
                  PinnedAdd::counters.last_workspace_bytes ==
                      next_workspace.size(),
              "context rebind retained an old Handle or execution field");
      instance.reset();
      require(config_owner.expired() &&
                  PinnedAdd::counters.destroyed == destroyed + 1,
              "prepared object did not release its single native/Config owner");
    }

    {
      // Two recordings on the same worker must bind their resources independently.
      std::array<float, 6> first_input{9, 9, 9, 9, 9, 9}, first_output{};
      const auto first_in = tensor(first_input.data());
      const auto first_out = tensor(first_output.data());
      std::array<float, 6> next_left{1, 2, 3, 4, 5, 6};
      std::array<float, 6> next_right{6, 5, 4, 3, 2, 1};
      std::array<float, 6> next_output{};
      const Tensor next_a(next_left.data(), {3, 2}, DataType::kFloat32, cpu);
      const Tensor next_b(next_right.data(), {3, 2}, DataType::kFloat32, cpu);
      const Tensor next_out(next_output.data(), {3, 2}, DataType::kFloat32, cpu);
      auto first = Add::Make(pinned, first_in, first_in, 2.0, first_out);
      std::weak_ptr<int> first_owner;
      {
        ResourceHandle first_handle;
        first_owner = first_handle.owner;
        first_handle.set_stream(&stream);
        first_handle.set_workspace(workspace.data());
        first_handle.set_workspace_size_in_bytes(workspace.size());
        (*first)(first_handle, first_in, first_in, 2.0, first_out);
      }
      require(!first_owner.expired(), "first recording borrowed its Handle");

      auto next = Add::Make(pinned, next_a, next_b, 2.0, next_out);
      int next_stream = 11;
      std::array<unsigned char, 96> next_workspace{};
      ResourceHandle next_handle;
      next_handle.set_stream(&next_stream);
      next_handle.set_workspace(next_workspace.data());
      next_handle.set_workspace_size_in_bytes(next_workspace.size());
      const std::array<float, 6> expected_next{13, 12, 11, 10, 9, 8};
      auto run_next = [&] {
        next_output.fill(-1);
        (*next)(next_handle, next_a, next_b, 2.0, next_out);
        require(next_output == expected_next &&
                    PinnedAdd::counters.last_handle_owner.lock() ==
                        next_handle.owner &&
                    PinnedAdd::counters.last_stream == &next_stream &&
                    PinnedAdd::counters.last_workspace == next_workspace.data() &&
                    PinnedAdd::counters.last_workspace_bytes ==
                        next_workspace.size(),
                "second recording used the first recording's state");
      };
      run_next();
      require(first_output == std::array<float, 6>{27, 27, 0, 0, 0, 0},
              "second recording wrote to the first output");

      const Operator<Add> &replay_first = *first;
      replay_first(first_in, first_in, 1.0, first_out);
      const std::array<float, 6> replayed_first{18, 18, 0, 0, 0, 0};
      require(first_output == replayed_first && next_output == expected_next &&
                  !first_owner.expired() &&
                  PinnedAdd::counters.last_handle_owner.lock() ==
                      first_owner.lock() &&
                  PinnedAdd::counters.last_stream == &stream &&
                  PinnedAdd::counters.last_workspace == workspace.data() &&
                  PinnedAdd::counters.last_workspace_bytes == workspace.size(),
              "first recording used the second recording's state");

      first.reset();
      require(first_owner.expired(), "second recording retained the first Handle");
      run_next();
      require(first_output == replayed_first,
              "second recording still writes to the released output view");
      next.reset();
    }

    {
      // The legacy object has two independent stores: manual execution fields
      // and an owning Clone used by native nested calls. Clone may
      // intentionally change fields, so copying execution fields back into it
      // is observable.
      int first_clone_stream = 3, second_clone_stream = 4, manual_stream = 5;
      std::array<unsigned char, 96> manual_workspace{};
      std::array<unsigned char, 128> clone_workspace{};
      auto instance = Add::Make(pinned, a, b, 2.0, out);
      instance->set_stream(&manual_stream);
      instance->set_workspace(manual_workspace.data());
      instance->set_workspace_size_in_bytes(manual_workspace.size());
      const Operator<Add> &constant = *instance;
      constant(a, b, out);
      require(!PinnedAdd::counters.last_handle_present &&
                  PinnedAdd::counters.last_stream == &manual_stream &&
                  PinnedAdd::counters.last_workspace == manual_workspace.data(),
              "manual no-Handle execution synthesized a native Handle or lost "
              "fields");
      std::weak_ptr<int> retained;
      std::shared_ptr<ResourceStats> stats;
      {
        ResourceHandle source;
        stats = source.stats;
        retained = source.owner;
        source.change_clone_stream = true;
        source.change_clone_workspace = true;
        source.clone_workspace = clone_workspace.data();
        source.clone_workspace_bytes = clone_workspace.size();
        source.clone_streams = {&stream, &first_clone_stream,
                                &second_clone_stream};
        source.set_stream(&stream);
        source.set_workspace(workspace.data());
        source.set_workspace_size_in_bytes(workspace.size());
        instance->set_handle(source);
        constant(a, b, out);
        require(
            stats->clones == 1 && stats->allocations == 0 &&
                PinnedAdd::counters.last_stream == &manual_stream &&
                PinnedAdd::counters.last_workspace == manual_workspace.data() &&
                PinnedAdd::counters.last_workspace_bytes ==
                    manual_workspace.size() &&
                PinnedAdd::counters.last_handle_marker == 1 &&
                PinnedAdd::counters.last_handle_stream == &first_clone_stream &&
                PinnedAdd::counters.last_handle_workspace ==
                    clone_workspace.data() &&
                PinnedAdd::counters.last_handle_workspace_bytes ==
                    clone_workspace.size(),
            "set_handle-only changed native execution fields or sliced its "
            "Clone");
        (*instance)(source, a, b, out);
        require(stats->clones == 2 && stats->destroyed_clones == 1 &&
                    PinnedAdd::counters.last_stream == &stream &&
                    PinnedAdd::counters.last_handle_stream ==
                        &first_clone_stream &&
                    PinnedAdd::counters.last_workspace == workspace.data() &&
                    PinnedAdd::counters.last_handle_workspace ==
                        clone_workspace.data() &&
                    PinnedAdd::counters.last_handle_marker == 1,
                "explicit invocation did not separate caller fields from its "
                "one Clone");
        const auto entries = PinnedAdd::counters.entered;
        stats->throw_clone = true;
        bool failed = false;
        try {
          (*instance)(source, a, b, out);
        } catch (const std::runtime_error &error) {
          failed = std::string(error.what()) == "source Handle Clone failed";
        }
        require(failed && PinnedAdd::counters.entered == entries &&
                    stats->clones == 3 && stats->destroyed_clones == 1,
                "Clone failure executed, retried, or released the prior native "
                "owner");
        stats->throw_clone = false;
      }
      require(!retained.expired() && retained.use_count() == 1,
              "native did not uniquely retain the dynamic Clone after caller "
              "death");
      instance->set_stream(&manual_stream);
      constant(a, b, 2.0, out);
      require(stats->clones == 3 &&
                  PinnedAdd::counters.last_stream == &manual_stream &&
                  PinnedAdd::counters.last_handle_stream == &first_clone_stream,
              "no-Handle execution recloned or overwrote saved Clone fields");
      std::weak_ptr<int> replacement_owner;
      std::shared_ptr<ResourceStats> replacement_stats;
      {
        ResourceHandle replacement;
        replacement_stats = replacement.stats;
        replacement_owner = replacement.owner;
        instance->set_handle(replacement);
        require(
            retained.expired() && stats->destroyed_clones == 2,
            "set_handle did not immediately release the previous native Clone");
      }
      require(!replacement_owner.expired() &&
                  replacement_owner.use_count() == 1,
              "unconsumed pending Clone was borrowed or lost");
      constant(a, b, out);
      constant(a, b, out);
      require(!replacement_owner.expired() &&
                  replacement_owner.use_count() == 1 &&
                  replacement_stats->clones == 1 &&
                  replacement_stats->destroyed_clones == 0 &&
                  PinnedAdd::counters.last_handle_marker == 1 &&
                  PinnedAdd::counters.last_stream == &manual_stream &&
                  PinnedAdd::counters.last_handle_stream == nullptr,
              "consumed pending state cleared the retained Clone on a later "
              "const call");
      instance.reset();
      require(replacement_owner.expired() &&
                  replacement_stats->destroyed_clones == 1,
              "native destruction leaked its sole saved Clone");

      ResourceHandle nullable;
      nullable.set_workspace(workspace.data());
      nullable.set_workspace_size_in_bytes(workspace.size());
      auto null_instance = Add::Make(pinned, a, b, out);
      (*null_instance)(nullable, a, b, out);
      nullable.stats->empty_clone = true;
      null_instance->set_handle(nullable);
      require(nullable.stats->destroyed_clones == 1,
              "set_handle with a null Clone delayed releasing the old native "
              "owner");
      const Operator<Add> &null_constant = *null_instance;
      null_constant(a, b, out);
      require(
          nullable.stats->clones == 2 &&
              nullable.stats->destroyed_clones == 1 &&
              !PinnedAdd::counters.last_handle_present,
          "an explicit null Clone was confused with no pending Handle update");
    }

    {
      Add::clear_cache();
      Config cached_config;
      cached_config.set_implementation_index(0);
      int clone_one_stream = 6, clone_two_stream = 7;
      std::array<unsigned char, 128> clone_workspace{};
      std::weak_ptr<int> retained;
      std::shared_ptr<ResourceStats> direct_stats;
      const auto prepared = PinnedAdd::counters.prepared;
      {
        ResourceHandle source;
        direct_stats = source.stats;
        retained = source.owner;
        source.change_clone_stream = true;
        source.clone_streams = {&stream, &clone_one_stream, &clone_two_stream};
        source.set_stream(&stream);
        source.set_workspace(workspace.data());
        source.set_workspace_size_in_bytes(workspace.size());
        Add::Call(source, cached_config, a, b, 2.0, out);
        Add::Call(source, cached_config, a, b, 2.0, out);
        require(direct_stats->clones == 2 && direct_stats->allocations == 0 &&
                    direct_stats->destroyed_clones == 1 &&
                    PinnedAdd::counters.prepared == prepared + 1 &&
                    PinnedAdd::counters.last_handle_marker == 1 &&
                    PinnedAdd::counters.last_stream == &stream &&
                    PinnedAdd::counters.last_handle_stream == &clone_one_stream,
                "cached Call did not retain one dynamic Clone per submission");
        const auto entries = PinnedAdd::counters.entered;
        direct_stats->throw_clone = true;
        bool failed = false;
        try {
          Add::Call(source, cached_config, a, b, 2.0, out);
        } catch (const std::runtime_error &error) {
          failed = std::string(error.what()) == "source Handle Clone failed";
        }
        require(failed && direct_stats->clones == 3 &&
                    direct_stats->destroyed_clones == 1 &&
                    PinnedAdd::counters.entered == entries &&
                    PinnedAdd::counters.prepared == prepared + 1,
                "cached Clone failure executed, retried, or discarded old "
                "native state");
        direct_stats->throw_clone = false;
      }
      require(!retained.expired() && retained.use_count() == 1,
              "cached Call borrowed or dropped the caller's dynamic state");
      Add::Call(handle, cached_config, a, b, 2.0, out);
      require(retained.expired() && direct_stats->destroyed_clones == 2,
              "next cached Call did not release the old Clone");

      ResourceHandle failing;
      failing.set_workspace(workspace.data());
      failing.set_workspace_size_in_bytes(workspace.size());
      const void *cached_identity = PinnedAdd::counters.last_object;
      const auto before_failure = PinnedAdd::counters.entered;
      PinnedAdd::counters.throw_after_write = true;
      bool failed = false;
      try {
        Add::Call(failing, cached_config, a, b, 2.0, out);
      } catch (const std::runtime_error &error) {
        failed = std::string(error.what()) == "native failed after write";
      }
      PinnedAdd::counters.throw_after_write = false;
      require(
          failed && output[0] == -99 && failing.stats->clones == 1 &&
              failing.stats->destroyed_clones == 0 &&
              PinnedAdd::counters.entered == before_failure + 1 &&
              PinnedAdd::counters.last_object == cached_identity,
          "native Call exception retried or released its saved dynamic Handle");
      Add::Call(handle, cached_config, a, b, 2.0, out);
      require(PinnedAdd::counters.last_object == cached_identity &&
                  PinnedAdd::counters.prepared == prepared + 1 &&
                  failing.stats->destroyed_clones == 1 &&
                  output == std::array<float, 2>{5, 11},
              "cached native exception changed provider/instance or broke "
              "replacement");

      ResourceHandle leased;
      leased.change_clone_stream = true;
      leased.change_clone_workspace = true;
      leased.clone_workspace = clone_workspace.data();
      leased.clone_workspace_bytes = clone_workspace.size();
      leased.clone_streams = {&stream, &clone_one_stream, &clone_two_stream};
      leased.set_stream(&stream);
      leased.stats->expect_live_lease = true;
      Add::Call(leased, cached_config, a, b, 2.0, out);
      require(leased.stats->allocations == 1 && leased.stats->clones == 2 &&
                  leased.stats->destroyed_clones == 1 &&
                  leased.stats->released_leases == 1 &&
                  leased.stats->last_lease.expired() &&
                  PinnedAdd::counters.last_stream == &clone_one_stream &&
                  PinnedAdd::counters.last_handle_stream == &clone_two_stream &&
                  PinnedAdd::counters.last_handle_marker == 2 &&
                  PinnedAdd::counters.last_workspace !=
                      clone_workspace.data() &&
                  PinnedAdd::counters.last_handle_workspace ==
                      clone_workspace.data() &&
                  PinnedAdd::counters.last_workspace_bytes == 64 &&
                  PinnedAdd::counters.last_handle_workspace_bytes ==
                      clone_workspace.size(),
              "leased Call lost its two-Clone protocol, source fields, or "
              "lease lifetime");
      leased.stats->expect_live_lease = false;
      Add::Call(handle, cached_config, a, b, 2.0, out);
      require(leased.stats->destroyed_clones == 2,
              "replacement Call retained the prior leased Clone");

      ResourceHandle short_lease;
      short_lease.stats->lease_bytes = 31;
      const auto entries = PinnedAdd::counters.entered;
      invalid([&] { Add::Call(short_lease, cached_config, a, b, 2.0, out); },
              "lease");
      require(short_lease.stats->allocations == 1 &&
                  short_lease.stats->clones == 0 &&
                  short_lease.stats->released_leases == 1 &&
                  PinnedAdd::counters.entered == entries,
              "undersized lease cloned, executed, retried, or leaked");
      for (int mode = 0; mode != 3; ++mode) {
        ResourceHandle explicit_invalid;
        explicit_invalid.set_workspace(mode == 1 ? nullptr : workspace.data());
        explicit_invalid.set_workspace_size_in_bytes(
            mode == 0 ? 0 : (mode == 1 ? 64 : 31));
        const auto checks = PinnedAdd::counters.workspace_checks;
        invalid(
            [&] { Add::Call(explicit_invalid, cached_config, a, b, 2.0, out); },
            "native workspace");
        require(explicit_invalid.stats->allocations == 0 &&
                    explicit_invalid.stats->clones == 1 &&
                    PinnedAdd::counters.workspace_checks == checks + 1,
                "explicit workspace did not take precedence over the "
                "allocator/native check");
      }
      ResourceHandle empty_lease;
      empty_lease.stats->empty_lease = true;
      const auto checks = PinnedAdd::counters.workspace_checks;
      invalid([&] { Add::Call(empty_lease, cached_config, a, b, 2.0, out); },
              "native workspace");
      require(empty_lease.stats->allocations == 1 &&
                  empty_lease.stats->clones == 1 &&
                  PinnedAdd::counters.workspace_checks == checks + 1,
              "empty lease did not reach the original native workspace policy");
      Add::clear_cache();
      Add::Call(handle, cached_config, a, b, 2.0, out);
    }

    {
      ProbeConfig ordinary;
      ordinary.set_implementation_index(1);
      auto instance = Add::Make(ordinary, a, b, 2.0, out);
      (*instance)(handle, a, b, 2.0, out);
      require(output == std::array<float, 2>{5, 11},
              "ordinary provider lost valid same-overload execution");
      const auto entries = OrdinaryAdd::counters.entered;
      const auto prepared = OrdinaryAdd::counters.prepared;
      invalid([&] { (*instance)(handle, a, b, 1.0, out); }, "metadata changed");
      invalid([&] { (*instance)(handle, a, b, out); }, "overload");
      require(OrdinaryAdd::counters.entered == entries &&
                  OrdinaryAdd::counters.prepared == prepared,
              "ordinary provider gained a weak binding or was reconstructed");
      OrdinaryAdd::counters.query_allowed = false;
      invalid([&] { (*instance)(handle, a, b, 2.0, out); },
              "provider rejected");
      require(OrdinaryAdd::counters.entered == entries,
              "ordinary provider lost runtime supports checking");
      OrdinaryAdd::counters.query_allowed = true;
      (*instance)(handle, a, b, 2.0, out);
      require(output == std::array<float, 2>{5, 11},
              "ordinary instance failed after a strict rejection");
    }

    {
      using Full = compat::AddOverload0;
      using Family = typename Full::ExecutionFamily;
      using Wrong = compat::RmsNormOverload1;
      using WrongFamily = typename Wrong::ExecutionFamily;
      Context context(cpu);
      context.stream = &stream;
      context.workspace = workspace.data();
      context.workspace_size_in_bytes = workspace.size();
      const double initial = 2, live = 4;
      const Full::Args initial_args{a, b, initial, out};
      const Full::Args live_args{a, b, live, out};
      std::weak_ptr<int> config_owner;
      auto direct = [&] {
        sdk::Registry local_registry;
        compat::Binding<Add>::add<PinnedAdd>(
            local_registry, "test.local.pinned", Device::Type::kCpu, 0,
            compat::legacy_interface_only);
        local_registry.freeze();
        ProbeConfig local;
        local.set_implementation_index(0);
        config_owner = local.owner;
        const Full::Attrs attrs(local);
        const Tensor local_a = tensor(left.data()),
                     local_b = tensor(right.data());
        const Tensor local_out = tensor(output.data());
        const Full::Args args{local_a, local_b, initial, local_out};
        const auto policy =
            compat::LegacyRegistry::policy<Full>(local_registry, context, args, attrs, 0);
        return local_registry.prepare<Full>(context, args, attrs, policy);
      }();
      require(
          !config_owner.expired() && direct.has_binding<Family>() &&
              !direct.has_binding<WrongFamily>(),
          "prepared facet lost ownership or exposed a different Key family");
      const auto entries = PinnedAdd::counters.entered;
      invalid([&] { direct.run(context, live_args); }, "metadata changed");
      PinnedAdd::counters.query_allowed = false;
      invalid([&] { direct.run(context, initial_args); }, "provider rejected");
      require(PinnedAdd::counters.entered == entries,
              "pinned facet weakened strict typed Plan::run");
      const auto queries = PinnedAdd::counters.queries;
      direct.run_binding<Family>(
          context,
          Family::Args{std::in_place_index<Full::overload_index>, live_args});
      require(
          output == std::array<float, 2>{9, 19} &&
              PinnedAdd::counters.queries == queries,
          "legacy binding treated constructor supports as execution policy");
      PinnedAdd::counters.query_allowed = true;
      const auto after_binding = PinnedAdd::counters.entered;
      const Device other_device(Device::Type::kCpu, 1);
      const Tensor other_a(left.data(), {2}, DataType::kFloat32, other_device);
      const Tensor other_b(right.data(), {2}, DataType::kFloat32, other_device);
      const Tensor other_out(output.data(), {2}, DataType::kFloat32,
                             other_device);
      const Full::Args other_args{other_a, other_b, initial, other_out};
      invalid(
          [&] {
            direct.run_binding<Family>(
                context, Family::Args{std::in_place_index<Full::overload_index>,
                                      other_args});
          },
          "dispatch tensor differs from context device");
      Context wrong_context(other_device);
      wrong_context.workspace = workspace.data();
      wrong_context.workspace_size_in_bytes = workspace.size();
      invalid(
          [&] {
            direct.run_binding<Family>(
                wrong_context,
                Family::Args{std::in_place_index<Full::overload_index>,
                             initial_args});
          },
          "execution binding differs from prepared device");
      const Wrong::Args wrong_args{a, b, out};
      invalid(
          [&] {
            direct.run_binding<WrongFamily>(
                context,
                WrongFamily::Args{std::in_place_index<Wrong::overload_index>,
                                  wrong_args});
          },
          "no qualified execution binding");
      require(
          PinnedAdd::counters.entered == after_binding,
          "wrong-family/device binding executed the selected native object");
      std::weak_ptr<int> rejected_owner;
      std::shared_ptr<ResourceStats> rejected_stats;
      std::unique_ptr<Handle> pending;
      bool pending_flag = true;
      {
        ResourceHandle source;
        rejected_owner = source.owner;
        rejected_stats = source.stats;
        pending = source.Clone();
        const Tensor malformed(left.data(), Tensor::Shape{2},
                               DataType::kFloat32, cpu, Tensor::Strides{});
        const Full::Args malformed_args{malformed, b, initial, out};
        const compat::InvocationState state{
            compat::InvocationState::Mode::LegacyObject, &pending,
            &pending_flag};
        invalid(
            [&] {
              direct.run_binding<Family>(
                  context,
                  Family::Args{std::in_place_index<Full::overload_index>,
                               malformed_args},
                  state);
            },
            "rank mismatch");
        require(!pending && !pending_flag &&
                    PinnedAdd::counters.entered == after_binding,
                "legacy structural rejection did not consume owning state "
                "before validation");
      }
      require(!rejected_owner.expired() && rejected_owner.use_count() == 1,
              "structural rejection discarded the newly saved native Clone");
      pending_flag = true;
      const compat::InvocationState clear_state{
          compat::InvocationState::Mode::LegacyObject, &pending, &pending_flag};
      direct.run_binding<Family>(
          context,
          Family::Args{std::in_place_index<Full::overload_index>, initial_args},
          clear_state);
      require(
          !pending_flag && rejected_owner.expired() &&
              rejected_stats->destroyed_clones == 1 &&
              !PinnedAdd::counters.last_handle_present,
          "explicit pending null Handle did not clear rejected native state");
      direct.run(context, initial_args);
      require(output == std::array<float, 2>{5, 11} &&
                  PinnedAdd::counters.last_handle_present &&
                  PinnedAdd::counters.last_handle_stream == context.stream &&
                  PinnedAdd::counters.last_handle_workspace ==
                      context.workspace,
              "typed Plan could not execute after its Registry/arguments died");
    }

    {
      std::array<float, 2> weights{1, 1};
      const Tensor input(left.data(), {1, 2}, DataType::kFloat32, cpu);
      const Tensor weight(weights.data(), {2}, DataType::kFloat32, cpu);
      const Tensor result(output.data(), {1, 2}, DataType::kFloat32, cpu);
      Config config;
      config.set_implementation_index(0);
      auto instance = RmsNorm::Make(config, input, weight, .25f, result);
      const auto prepared = RmsNative::counters.prepared;
      (*instance)(Handle{}, input, weight, .5f, result);
      require(std::abs(output[0] - 1.f / std::sqrt(5.5f)) < 1e-6f,
              "RmsNorm full execution did not use live epsilon");
      const void *identity = RmsNative::counters.last_object;
      (*instance)(Handle{}, input, weight, result);
      require(std::abs(output[0] - 1.f / std::sqrt(5.25f)) < 1e-6f &&
                  std::abs(output[1] - 3.f / std::sqrt(5.25f)) < 1e-6f &&
                  RmsNative::counters.prepared == prepared &&
                  RmsNative::counters.last_object == identity,
              "RmsNorm short execution lost the original constructor epsilon");
    }

    std::cout
        << "PASS legacy execution binding: live scalar, cross-overload, "
           "single native ownership, context/workspace/device boundaries, "
           "no retry and strict ordinary-provider fallback\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

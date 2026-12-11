// Private preparation/storage protocol. Mathematical data and oracle are the
// public RMS suite; the fixed original CPU implementation is an exact-path
// reference. This executable does not qualify NVIDIA or performance.
#include "native/cpu/ops/rms_norm/rms_norm.h"
#include <infini/ops.h>
#include <infini/ops/testing/rms_norm_suite.h>
#if INFINIOPS_TEST_RMS_BORROWED
#include "rms_norm/cpu_provider.h"
#endif

#include <array>
#include <iostream>
#include <memory>
#include <type_traits>

#if !defined(INFINIOPS_TEST_RMS_BORROWED) ||                                   \
    !defined(INFINIOPS_TEST_RMS_PREPARED) ||                                   \
    !defined(INFINIOPS_TEST_RMS_FUSED)
#error "Prepared RMS mechanism test requires explicit recipe switches"
#endif

namespace {
using namespace infini::ops;
using namespace infini::ops::testing;
using Full = compat::RmsNormOverload0;
using Short = compat::RmsNormOverload1;
using Family = Full::ExecutionFamily;
using Original = Operator<RmsNorm, Device::Type::kCpu>;
#if INFINIOPS_TEST_RMS_BORROWED
using Concrete = lm_rms::Cpu;
#else
using Concrete = Original;
#endif
static_assert(!INFINIOPS_TEST_RMS_PREPARED || INFINIOPS_TEST_RMS_BORROWED);
static_assert(std::is_base_of_v<OperatorBase, Concrete>);
static_assert(std::is_base_of_v<RmsNorm, Concrete> ==
              !INFINIOPS_TEST_RMS_PREPARED);

const sdk::Registry *active_registry = nullptr;
template <class F> void rejects(F function, const char *expected) {
  try {
    function();
  } catch (const std::exception &error) {
    rms_require(std::string(error.what()) == expected,
                std::string("wrong rejection: ") + error.what());
    return;
  }
  throw std::runtime_error("expected rejection");
}
template <class T> constexpr DataType dtype();
template <> constexpr DataType dtype<float>() { return DataType::kFloat32; }
template <> constexpr DataType dtype<double>() { return DataType::kFloat64; }
template <> constexpr DataType dtype<infini::rt::Float16>() {
  return DataType::kFloat16;
}
template <> constexpr DataType dtype<infini::rt::BFloat16>() {
  return DataType::kBFloat16;
}

template <class Native> struct RegistryScope {
  sdk::Registry registry;
  const sdk::Registry *previous;
  RegistryScope() : previous(active_registry) {
#if INFINIOPS_TEST_RMS_FUSED
    compat::Binding<RmsNorm>::add<Native>(registry, "test.prepared.rms.cpu",
                                          Device::Type::kCpu, 0,
                                          compat::legacy_fused_object);
#else
    compat::Binding<RmsNorm>::add<Native>(registry, "test.prepared.rms.cpu",
                                          Device::Type::kCpu, 0,
                                          compat::legacy_interface_only);
#endif
    registry.freeze();
    active_registry = &registry;
  }
  ~RegistryScope() { active_registry = previous; }
};

template <class T> struct CpuFixture {
  RmsNormFixture fixture;
  std::vector<T> input, weight, output;
  Tensor in, w, out;
  CpuFixture(const RmsNormFixture &f, int variant = 0)
      : fixture(f), input(rms_fixture_input<T>(f, variant)),
        weight(rms_fixture_weight<T>(f.input.shape.back())),
        output(f.alias ? input : rms_fixture_initial<T>(f)),
        in(input.data() + f.input.offset, f.input.shape, dtype<T>(),
           Device(Device::Type::kCpu), f.input.strides),
        w(weight.data(), {f.input.shape.back()}, dtype<T>(),
          Device(Device::Type::kCpu)),
        out((f.alias ? input.data() : output.data()) + f.output.offset,
            f.output.shape, dtype<T>(), Device(Device::Type::kCpu),
            f.output.strides) {}
  const std::vector<T> &result() const {
    return fixture.alias ? input : output;
  }
  void check(const CpuFixture<T> &original, const std::vector<T> &before,
             float eps) const {
    const auto expected =
        rms_reference(before, weight,
                      fixture.alias ? before : rms_fixture_initial<T>(fixture),
                      fixture.input, fixture.output, eps);
    rms_check_output(result(), expected, fixture.output,
                     "prepared RMS shared oracle");
    rms_exact(result(), original.result(),
              "prepared RMS original same-path bytes");
    if (!fixture.alias)
      rms_exact(input, before, "prepared RMS immutable input");
    rms_exact(weight, original.weight, "prepared RMS immutable weight");
  }
};

template <class T> void shared_matrix(int &cases) {
  RegistryScope<Concrete> scope;
  const auto fixtures = rms_public_fixtures();
  rms_require(fixtures.size() == 12, "shared RMS fixture count changed");
  for (const auto &fixture : fixtures)
    for (bool short_ctor : {false, true})
      for (bool short_call : {false, true}) {
        CpuFixture<T> actual(fixture), original(fixture);
        const auto before = actual.input;
        Config config;
        config.set_implementation_index(0);
        auto candidate =
            short_ctor ? RmsNorm::Make(config, actual.in, actual.w, actual.out)
                       : RmsNorm::Make(config, actual.in, actual.w, fixture.eps,
                                       actual.out);
        auto reference =
            short_ctor ? std::make_unique<Original>(original.in, original.w,
                                                    original.out)
                       : std::make_unique<Original>(original.in, original.w,
                                                    fixture.eps, original.out);
        const bool stored = short_ctor
                                ? dynamic_cast<compat::StoredPlan<Short> *>(
                                      &candidate->prepared_state()) != nullptr
                                : dynamic_cast<compat::StoredPlan<Full> *>(
                                      &candidate->prepared_state()) != nullptr;
        rms_require(stored == !INFINIOPS_TEST_RMS_FUSED,
                    "Fused recipe did not control actual storage path");
        const Operator<RmsNorm> &prepared = *candidate;
        const RmsNorm &old_formal = *reference;
        const float live_eps = fixture.eps + .375f;
        if (short_call) {
          prepared(actual.in, actual.w, actual.out);
          old_formal(original.in, original.w, original.out);
        } else {
          prepared(actual.in, actual.w, live_eps, actual.out);
          old_formal(original.in, original.w, live_eps, original.out);
        }
        actual.check(original, before,
                     short_call ? (short_ctor ? 1e-6f : fixture.eps)
                                : live_eps);
        rms_require(candidate->capture_safe() == reference->capture_safe(),
                    "CPU capture declaration changed");
        ++cases;
      }
}

struct Trace {
  int constructors = 0, clones = 0, native_ends = 0, config_ends = 0,
      executions = 0, handle_clones = 0;
  bool ctor_throw = false, clone_throw = false, clone_null = false;
  bool check_resources = false, saved = false;
  const void *native = nullptr;
  const Config *constructor_config = nullptr;
  void *stream = nullptr, *workspace = nullptr, *saved_stream = nullptr,
       *saved_workspace = nullptr;
  std::size_t workspace_size = 0, saved_size = 0, required = 0;
};
struct TracedConfig final : Config {
  Trace *trace;
  bool cloned = false;
  int marker = 17;
  explicit TracedConfig(Trace &value) : trace(&value) {
    set_implementation_index(Config::kAutomaticImplementation);
  }
  ~TracedConfig() override {
    if (cloned)
      ++trace->config_ends;
  }
  std::unique_ptr<Config> Clone() const override {
    ++trace->clones;
    if (trace->clone_throw)
      throw std::runtime_error("prepared Config Clone sentinel");
    if (trace->clone_null)
      return {};
    auto result = std::make_unique<TracedConfig>(*this);
    result->cloned = true;
    ++result->marker;
    return result;
  }
};
class Instrumented final : public Concrete {
  Trace *trace_ = nullptr;

public:
  using Concrete::Concrete;
  Instrumented(const Config &config, const Tensor &in, const Tensor &weight,
               float eps, const Tensor &out)
      : Concrete(in, weight, eps, out),
        trace_(dynamic_cast<const TracedConfig &>(config).trace) {
    ++trace_->constructors;
    trace_->native = this;
    trace_->constructor_config = &config;
    if (trace_->ctor_throw)
      throw std::runtime_error("prepared native constructor sentinel");
  }
  Instrumented(const Config &config, const Tensor &in, const Tensor &weight,
               const Tensor &out)
      : Instrumented(config, in, weight, 1e-6f, out) {}
  Instrumented(const Instrumented &) = delete;
  Instrumented(Instrumented &&) = delete;
  ~Instrumented() override {
    if (trace_)
      ++trace_->native_ends;
  }
  std::size_t workspace_size_in_bytes() const override {
    return trace_ ? trace_->required : 0;
  }
  void check() const {
    if (!trace_)
      return;
    rms_require(trace_->native == this, "prepared native moved");
    ++trace_->executions;
    const auto *cfg = dynamic_cast<const TracedConfig *>(config_ptr_.get());
    rms_require(cfg && cfg->cloned && cfg->marker == 18 &&
                    cfg->implementation_index() == 0,
                "unique dynamic Config snapshot or slot normalization lost");
    if (!trace_->check_resources)
      return;
    rms_require(stream_ == trace_->stream && workspace_ == trace_->workspace &&
                    workspace_size_in_bytes_ == trace_->workspace_size,
                "prepared live resource fields differ");
    rms_require(bool(handle_ptr_) == trace_->saved,
                "prepared saved Handle differs");
    if (handle_ptr_)
      rms_require(handle_ptr_->stream() == trace_->saved_stream &&
                      handle_ptr_->workspace() == trace_->saved_workspace &&
                      handle_ptr_->workspace_size_in_bytes() ==
                          trace_->saved_size,
                  "prepared Clone fields overwritten");
  }
  void operator()(Tensor in, Tensor weight, float eps,
                  Tensor out) const override {
    check();
    Concrete::operator()(in, weight, eps, out);
  }
  void operator()(Tensor in, Tensor weight, Tensor out) const override {
    // Test instrumentation invokes the exact full formal method with stored
    // eps. The shared matrix above exercises product short mapping itself.
    check();
    Concrete::operator()(in, weight, eps_, out);
  }
};
static_assert(!std::is_move_constructible_v<Instrumented>);

RmsNormFixture small_fixture() { return rms_public_fixtures().front(); }

void source_lifetime() {
  Trace trace;
  RegistryScope<Instrumented> scope;
  std::unique_ptr<Operator<RmsNorm>> plan;
  {
    auto values = std::make_unique<CpuFixture<float>>(small_fixture());
    TracedConfig config(trace);
    plan = RmsNorm::Make(config, values->in, values->w, .25f, values->out);
    rms_require(trace.constructor_config == &config && trace.clones == 1,
                "constructor did not observe original Config");
  }
  CpuFixture<float> rebound(small_fixture(), 3), original(small_fixture(), 3);
  const auto before = rebound.input;
  const auto &constant = *plan;
  constant(rebound.in, rebound.w, rebound.out);
  Original old(original.in, original.w, .25f, original.out);
  static_cast<const RmsNorm &>(old)(original.in, original.w, original.out);
  rebound.check(original, before, .25f);
  rms_require(trace.constructors == 1 && trace.clones == 1 &&
                  trace.executions == 1,
              "rebind reconstructed or recloned preparation");
  plan.reset();
  rms_require(trace.native_ends == 1 && trace.config_ends == 1,
              "source lifetime leaked owners");
}

class MetadataInspector final : public Concrete {
public:
  using Concrete::Concrete;
  void check(const Tensor::Shape &shape, const Tensor::Strides &strides,
             float eps) const {
    static_assert(std::is_same_v<decltype(input_shape_), Tensor::Shape>);
    static_assert(std::is_same_v<decltype(out_shape_), Tensor::Shape>);
    static_assert(std::is_same_v<decltype(input_strides_), Tensor::Strides>);
    static_assert(std::is_same_v<decltype(out_strides_), Tensor::Strides>);
    rms_require(input_shape_ == shape && out_shape_ == shape &&
                    input_strides_ == strides && out_strides_ == strides,
                "prepared metadata contains borrowed storage");
    rms_require(eps_ == eps && dim_ == shape.back() && ndim_ == shape.size() &&
                    batch_size_ == shape[shape.size() - 3] &&
                    nhead_ == shape[shape.size() - 2],
                "prepared scalar metadata initialization changed");
  }
};
void high_rank_metadata_only() {
  Tensor::Shape expected(10, 1);
  expected[7] = 3;
  expected[8] = 2;
  expected[9] = 5;
  const auto strides = rms_contiguous(expected);
  std::unique_ptr<MetadataInspector> full, short_form;
  {
    std::array<float, 30> input{}, weight{}, output{};
    Tensor in(input.data(), expected, DataType::kFloat32,
              Device(Device::Type::kCpu), strides);
    Tensor w(weight.data(), {5}, DataType::kFloat32,
             Device(Device::Type::kCpu));
    Tensor out(output.data(), expected, DataType::kFloat32,
               Device(Device::Type::kCpu), strides);
    full = std::make_unique<MetadataInspector>(in, w, .3125f, out);
    short_form = std::make_unique<MetadataInspector>(in, w, out);
  }
  full->check(expected, strides, .3125f);
  short_form->check(expected, strides, 1e-6f);
  // This never executes a rank-10 kernel or declares a rank-10 support domain.
}

void constructor_clone_order() {
  for (int mode = 0; mode < 3; ++mode) {
    Trace trace;
    RegistryScope<Instrumented> scope;
    CpuFixture<float> d(small_fixture());
    TracedConfig config(trace);
    trace.ctor_throw = mode == 0;
    trace.clone_throw = mode == 1;
    trace.clone_null = mode == 2;
    rejects([&] { RmsNorm::Make(config, d.in, d.w, .25f, d.out); },
            mode == 0   ? "prepared native constructor sentinel"
            : mode == 1 ? "prepared Config Clone sentinel"
                        : "Config::Clone returned null during preparation");
    rms_require(trace.constructors == 1 &&
                    trace.clones == (mode == 0 ? 0 : 1) &&
                    trace.native_ends == (mode == 0 ? 0 : 1),
                "constructor/Clone failure order or cleanup changed");
  }
}

template <class Contract> void strict_preparation() {
  RegistryScope<Concrete> scope;
  CpuFixture<float> d(small_fixture());
  Context context(Device(Device::Type::kCpu));
  Config config;
  compat::Configuration attrs(config);
  const auto args = [&]() -> typename Contract::Args {
    if constexpr (std::is_same_v<Contract, Full>)
      return {d.in, d.w, d.fixture.eps, d.out};
    else
      return {d.in, d.w, d.out};
  }();
  auto plan = scope.registry.prepare<Contract>(
      context, args, attrs,
      Policy{std::string("test.prepared.rms.cpu:") + Contract::hash});
  plan.run(context, args);
  const float eps = std::is_same_v<Contract, Full> ? d.fixture.eps : 1e-6f;
  rms_check_output(d.result(),
                   rms_reference(d.input, d.weight,
                                 rms_fixture_initial<float>(d.fixture),
                                 d.fixture.input, d.fixture.output, eps),
                   d.fixture.output, "strict prepared RMS");
  Tensor changed(d.input.data(), {1, 6}, DataType::kFloat32, context.device);
  const auto changed_args = [&]() -> typename Contract::Args {
    if constexpr (std::is_same_v<Contract, Full>)
      return {changed, d.w, d.fixture.eps, d.out};
    else
      return {changed, d.w, d.out};
  }();
  rejects([&] { plan.run(context, changed_args); },
          "prepared tensor metadata changed");
}

struct TracedHandle final : Handle {
  Trace *trace;
  std::weak_ptr<int> *observed;
  std::shared_ptr<int> token;
  bool fail = false, empty = false;
  TracedHandle(Trace &value, std::weak_ptr<int> &owner)
      : trace(&value), observed(&owner) {}
  std::unique_ptr<Handle> Clone() const override {
    ++trace->handle_clones;
    if (fail)
      throw std::runtime_error("prepared Handle Clone sentinel");
    if (empty)
      return {};
    auto result = std::make_unique<TracedHandle>(*this);
    result->token = std::make_shared<int>(1);
    *observed = result->token;
    result->set_stream(reinterpret_cast<void *>(31));
    result->set_workspace(reinterpret_cast<void *>(32));
    result->set_workspace_size_in_bytes(33);
    return result;
  }
};
void resources() {
  Trace trace;
  trace.required = 32;
  RegistryScope<Instrumented> scope;
  CpuFixture<float> d(small_fixture());
  TracedConfig config(trace);
  auto op = RmsNorm::Make(config, d.in, d.w, .25f, d.out);
  Context context(Device(Device::Type::kCpu));
  const float eps = .25f;
  Full::Args args{d.in, d.w, eps, d.out};
  Family::Args family(std::in_place_index<0>, args);
  rejects([&] { op->prepared_execution().run_binding(context, family, {}); },
          "missing or undersized plan workspace");
  std::array<char, 32> workspace{};
  context.workspace = workspace.data();
  context.workspace_size_in_bytes = 31;
  rejects([&] { op->prepared_execution().run_binding(context, family, {}); },
          "missing or undersized plan workspace");
  context.workspace_size_in_bytes = 32;
  op->prepared_execution().run_binding(context, family, {});
  std::weak_ptr<int> saved;
  TracedHandle handle(trace, saved);
  op->set_handle(handle);
  op->set_stream(reinterpret_cast<void *>(11));
  op->set_workspace(workspace.data());
  op->set_workspace_size_in_bytes(32);
  trace.check_resources = true;
  trace.saved = true;
  trace.stream = reinterpret_cast<void *>(11);
  trace.workspace = workspace.data();
  trace.workspace_size = 32;
  trace.saved_stream = reinterpret_cast<void *>(31);
  trace.saved_workspace = reinterpret_cast<void *>(32);
  trace.saved_size = 33;
  const auto &constant = *op;
  constant(d.in, d.w, d.out);
  rms_require(!saved.expired(), "prepared consumed Handle not retained");
  handle.fail = true;
  rejects([&] { op->set_handle(handle); }, "prepared Handle Clone sentinel");
  rms_require(!saved.expired(), "throwing Handle Clone cleared prior owner");
  constant(d.in, d.w, d.out);
  handle.fail = false;
  handle.empty = true;
  op->set_handle(handle);
  rms_require(saved.expired(), "null Handle Clone did not retire prior owner");
  trace.saved = false;
  constant(d.in, d.w, d.out);
  rms_require(trace.clones == 1 && trace.handle_clones == 3 &&
                  trace.executions == 4,
              "prepared resource invocation/Clone counts changed");
  rms_check_output(d.result(),
                   rms_reference(d.input, d.weight,
                                 rms_fixture_initial<float>(d.fixture),
                                 d.fixture.input, d.fixture.output, eps),
                   d.fixture.output, "prepared resource output");
}
} // namespace

namespace infini::ops::sdk {
const Registry &global_registry() {
  if (!active_registry)
    throw std::logic_error("prepared RMS test Registry not selected");
  return *active_registry;
}
} // namespace infini::ops::sdk
int main() {
  try {
    int cases = 0, mechanisms = 0;
    shared_matrix<float>(cases);
    shared_matrix<double>(cases);
    shared_matrix<infini::rt::Float16>(cases);
    shared_matrix<infini::rt::BFloat16>(cases);
    const auto run = [&](auto function) {
      function();
      ++mechanisms;
    };
    run(source_lifetime);
    run(high_rank_metadata_only);
    run(constructor_clone_order);
    run([] { strict_preparation<Full>(); });
    run([] { strict_preparation<Short>(); });
    run(resources);
    rms_require(cases == 192 && mechanisms == 6,
                "prepared RMS test case omitted");
    std::cout
        << "PASS prepared RMS CPU shared cases=192 mechanisms=6 borrowed="
        << INFINIOPS_TEST_RMS_BORROWED
        << " prepared=" << INFINIOPS_TEST_RMS_PREPARED
        << " fused=" << INFINIOPS_TEST_RMS_FUSED
        << "; rank10 metadata only; no NVIDIA/performance qualification\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL prepared RMS metadata: " << error.what() << '\n';
    return 1;
  }
}

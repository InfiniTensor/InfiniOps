// Canonical typed API. Uses the public legacy-calibrated data/oracle component,
// while testing strict preparation semantics independently of the old facade.
#include "rms_norm_matrix_runtime.h"
#include <infini/ops/functional.h>

#include <limits>
#include <memory>

namespace {
using namespace rms_norm_matrix;
using Contract = infini::ops::contracts::RmsNorm;
Context context(Environment &env) {
  Context result(env.device);
  result.stream = env.gpu ? env.stream : nullptr;
  return result;
}
template <class F> void rejected(F function, const std::string &reason) {
  bool failed = false;
  try {
    function();
  } catch (const std::invalid_argument &error) {
    failed = true;
    rms_require(std::string(error.what()).find(reason) != std::string::npos,
                "wrong rejection: " + std::string(error.what()));
  }
  rms_require(failed, "required rejection did not occur: " + reason);
}
template <class T, class W> void pair_cases(Environment &env, Suite &suite) {
  const auto ctx = context(env);
  const auto &registry = sdk::global_registry();
  const auto ids = registry.provider_ids<Contract>(env.device.type());
  rms_require(!ids.empty(),
              "no declared provider in the selected device domain");
  const std::string prefix =
      std::string(Type<T>::name) + "_weight_" + Type<W>::name;
  for (const auto &fixture : rms_public_fixtures()) {
    const auto name = prefix + "/" + fixture.name;
    suite.run(name, [&] {
      const auto input = rms_fixture_input<T>(fixture);
      const auto weight = rms_fixture_weight<W>(fixture.input.shape.back());
      const auto initial =
          fixture.alias ? input : rms_fixture_initial<T>(fixture);
      Buffer<T> x(env, input), output(env, initial);
      Buffer<W> w(env, weight);
      const auto in = x.view(fixture.input);
      const auto weights = w.weight(fixture.input.shape.back());
      const auto out =
          fixture.alias ? x.view(fixture.output) : output.view(fixture.output);
      const Contract::Args args{in, weights, out};
      auto reset = [&] {
        x.upload(input);
        w.upload(weight);
        output.upload(initial);
      };
      auto check = [&](float eps, const std::string &mode) {
        const auto actual = fixture.alias ? x.download() : output.download();
        rms_check_output(actual,
                         rms_reference(input, weight, initial, fixture.input,
                                       fixture.output, eps),
                         fixture.output, mode);
        if (!fixture.alias)
          rms_exact(x.download(), input, "canonical input");
        rms_exact(w.download(), weight, "canonical weight");
        suite.record(name + "/" + mode, actual);
      };
      rms_require(static_cast<bool>(
                      registry.can_prepare<Contract>(ctx, args, {fixture.eps})),
                  "canonical default cannot prepare a declared legal case");
      reset();
      functional::rms_norm(ctx, in, weights, out, {fixture.eps});
      check(fixture.eps, "functional_full");
      reset();
      functional::rms_norm(ctx, in, weights, out);
      check(1e-6f, "functional_default");
      reset();
      auto plan = functional::prepare_rms_norm(ctx, in, weights, out, {.5f});
      rms_require(plan.workspace_size_in_bytes() == 0,
                  "canonical native workspace changed");
      plan.run(ctx, args);
      check(.5f, "prepared_half_eps");
      // Pin an exact provider in this domain. No supports-based skipping:
      // this binary is the full native domain; restricted external packages
      // have their own explicit f32 suite, never get counted by this matrix.
      for (const auto &id : ids) {
        reset();
        const Policy policy{id};
        rms_require(static_cast<bool>(registry.can_prepare<Contract>(
                        ctx, args, {fixture.eps}, policy)),
                    "declared provider failed full matrix domain: " + id);
        auto explicit_plan =
            registry.prepare<Contract>(ctx, args, {fixture.eps}, policy);
        explicit_plan.call(ctx, args);
        const auto actual = fixture.alias ? x.download() : output.download();
        rms_check_output(actual,
                         rms_reference(input, weight, initial, fixture.input,
                                       fixture.output, fixture.eps),
                         fixture.output, id);
        if (!fixture.alias)
          rms_exact(x.download(), input, "explicit provider input");
        rms_exact(w.download(), weight, "explicit provider weight");
      }
    });
  }
  suite.run(prefix + "/destroy_prepare_views_and_address_rebind", [&] {
    const RmsNormFixture f{
        "rebind", {{2, 2, 5}, {19, 7, 1}, 2}, {{2, 2, 5}, {23, 9, 1}, 3}};
    const auto first = rms_fixture_input<T>(f),
               second = rms_fixture_input<T>(f, 5);
    const auto weight = rms_fixture_weight<W>(5),
               initial = rms_fixture_initial<T>(f);
    auto oldx = std::make_unique<Buffer<T>>(env, first);
    auto oldw = std::make_unique<Buffer<W>>(env, weight);
    auto oldout = std::make_unique<Buffer<T>>(env, initial);
    auto plan =
        functional::prepare_rms_norm(ctx, oldx->view(f.input), oldw->weight(5),
                                     oldout->view(f.output), {.5f});
    Buffer<T> x(env, second), out(env, initial);
    Buffer<W> w(env, weight);
    rms_require(x.data() != oldx->data() && out.data() != oldout->data() &&
                    w.data() != oldw->data(),
                "modern rebind must change actual addresses");
    oldx.reset();
    oldw.reset();
    oldout.reset();
    std::vector<Tensor::Shape> disturb(100, Tensor::Shape(20, 99));
    plan.run(ctx, {x.view(f.input), w.weight(5), out.view(f.output)});
    rms_check_output(
        out.download(),
        rms_reference(second, weight, initial, f.input, f.output, .5f),
        f.output, "owning plan metadata");
    rms_exact(x.download(), second, "rebound input");
    rms_exact(w.download(), weight, "rebound weight");
    suite.record(prefix + "/address_rebind", out.download());
  });
}
void metadata_cases(Environment &env, Suite &suite) {
  auto ctx = context(env);
  const auto &registry = sdk::global_registry();
  std::vector<float> x(128, 1.f), w(128, 1.f), y(128, -43.f);
  auto make = [&](void *p, Tensor::Shape shape, Tensor::Strides strides,
                  DataType dtype = DataType::kFloat32) {
    return Tensor(p, shape, dtype, env.device, strides);
  };
  const auto input = make(x.data(), {2, 3}, {3, 1});
  const auto weight = make(w.data(), {3}, {1});
  const auto output = make(y.data(), {2, 3}, {3, 1});
  auto no = [&](const std::string &name, Contract::Args args,
                Contract::Attrs attrs = {.25f}, std::string reason = "") {
    suite.run("metadata/" + name, [&] {
      const auto valid = Contract::validate(ctx, args, attrs, false);
      rms_require(!valid, "invalid metadata was accepted");
      rms_require(reason.empty() ||
                      valid.reason.find(reason) != std::string::npos,
                  "wrong metadata refusal: " + valid.reason);
      rms_require(!registry.can_prepare<Contract>(ctx, args, attrs),
                  "bad metadata was supported");
      rejected([&] { registry.prepare<Contract>(ctx, args, attrs); },
               valid.reason);
    });
  };
  no("rank1", {make(x.data(), {3}, {1}), weight, make(y.data(), {3}, {1})});
  no("rank4", {make(x.data(), {1, 1, 2, 3}, {6, 6, 3, 1}), weight,
               make(y.data(), {1, 1, 2, 3}, {6, 6, 3, 1})});
  no("out_shape", {input, weight, make(y.data(), {3, 2}, {2, 1})});
  no("weight_rank", {input, make(w.data(), {1, 3}, {3, 1}), output});
  no("weight_width", {input, make(w.data(), {2}, {1}), output});
  no("weight_stride", {input, make(w.data(), {3}, {2}), output});
  no("input_last_stride", {make(x.data(), {2, 3}, {6, 2}), weight, output});
  no("out_last_stride", {input, weight, make(y.data(), {2, 3}, {6, 2})});
  no("negative_stride", {make(x.data(), {2, 3}, {-3, 1}), weight, output});
  no("out_dtype",
     {input, weight, make(y.data(), {2, 3}, {3, 1}, DataType::kFloat16)});
  no("integer_dtype", {make(x.data(), {2, 3}, {3, 1}, DataType::kInt32), weight,
                       make(y.data(), {2, 3}, {3, 1}, DataType::kInt32)});
  no("zero_normalized_axis",
     {make(x.data(), {2, 0}, {1, 1}), make(w.data(), {0}, {1}),
      make(y.data(), {2, 0}, {1, 1})});
  no("partial_input_alias",
     {input, weight, make(x.data() + 1, {2, 3}, {3, 1})});
  no("input_alias_different_strides",
     {input, weight, make(x.data(), {2, 3}, {4, 1})});
  no("weight_alias", {input, make(y.data(), {3}, {1}), output});
  no("output_overlapping_rows",
     {input, weight, make(y.data(), {2, 3}, {2, 1})});
  no("misaligned_storage",
     {make(reinterpret_cast<char *>(x.data()) + 1, {2, 3}, {3, 1}), weight,
      output});
  no("negative_eps", {input, weight, output}, {-1.f}, "eps");
  no("nan_eps", {input, weight, output},
     {std::numeric_limits<float>::quiet_NaN()}, "eps");
  no("infinite_eps", {input, weight, output},
     {std::numeric_limits<float>::infinity()}, "eps");
  no("wrong_tensor_device",
     {Tensor(x.data(), {2, 3}, DataType::kFloat32,
             Device(env.device.type(), env.device.index() + 1)),
      weight, output});
  suite.run("metadata/null_storage_query_vs_execution", [&] {
    Contract::Args args{make(nullptr, {2, 3}, {3, 1}), make(nullptr, {3}, {1}),
                        make(nullptr, {2, 3}, {3, 1})};
    rms_require(static_cast<bool>(Contract::validate(ctx, args, {.25f}, false)),
                "pure query required storage");
    rms_require(
        static_cast<bool>(registry.can_prepare<Contract>(ctx, args, {.25f})),
        "null metadata query failed");
    auto plan = registry.prepare<Contract>(ctx, args, {.25f});
    rejected([&] { plan.run(ctx, args); }, "storage is null");
  });
  suite.run("metadata/provider_dtype_domain", [&] {
    const auto args =
        env.gpu
            ? Contract::Args{make(x.data(), {2, 3}, {3, 1}, DataType::kFloat64),
                             make(w.data(), {3}, {1}, DataType::kFloat64),
                             make(y.data(), {2, 3}, {3, 1}, DataType::kFloat64)}
            : Contract::Args{
                  input, make(w.data(), {3}, {1}, DataType::kFloat16), output};
    rms_require(static_cast<bool>(Contract::validate(ctx, args, {.25f}, false)),
                "provider domain accidentally baked into public schema");
    rms_require(!registry.can_prepare<Contract>(ctx, args, {.25f}),
                "native widened unsupported dtype domain");
    rejected([&] { registry.prepare<Contract>(ctx, args, {.25f}); },
             env.gpu ? "float64" : "equal input/weight");
  });
}
void strict_lifetime(Environment &env, Suite &suite) {
  suite.run("strict_attributes_metadata_and_recovery", [&] {
    auto ctx = context(env);
    const RmsNormFixture f{"strict", {{2, 3}, {3, 1}, 2}, {{2, 3}, {3, 1}, 2}};
    const auto input = rms_fixture_input<float>(f),
               weight = rms_fixture_weight<float>(3),
               initial = rms_fixture_initial<float>(f);
    Buffer<float> x(env, input), w(env, weight), out(env, initial);
    Contract::Args args{x.view(f.input), w.weight(3), out.view(f.output)};
    Contract::Attrs original_attrs{.25f};
    auto plan = functional::prepare_rms_norm(ctx, args.input, args.weight,
                                             args.out, original_attrs);
    original_attrs.eps = .5f;
    rejected([&] { plan.run(ctx, args, original_attrs); },
             "attributes changed");
    const RmsNormLayout changed{{3, 2}, {2, 1}, 2};
    rejected(
        [&] {
          plan.run(ctx, {x.view(changed), w.weight(2), out.view(changed)});
        },
        "metadata changed");
    rms_exact(out.download(), initial, "rejected plan must not write");
    int allocations = 0;
    ctx.acquire_workspace = [&](std::size_t) -> WorkspaceLease {
      ++allocations;
      throw std::runtime_error("unexpected RMS allocation");
    };
    ctx.stream = env.gpu ? env.other_stream : nullptr;
    plan.call(ctx, args);
    env.sync(ctx.stream);
    rms_require(allocations == 0, "zero workspace invoked allocator");
    rms_check_output(
        out.download(),
        rms_reference(input, weight, initial, f.input, f.output, .25f),
        f.output, "valid after failures");
  });
  suite.run("empty_head_null_execution", [&] {
    auto ctx = context(env);
    Buffer<float> w(env, {1.f, 1.f, 1.f});
    const auto weight = w.weight(3);
    const auto empty =
        Tensor(nullptr, {2, 0, 3}, DataType::kFloat32, env.device);
    auto plan = functional::prepare_rms_norm(ctx, empty, weight, empty, {.25f});
    plan.run(ctx, {empty, weight, empty});
    env.sync();
  });
  suite.run("strict_prepared_graph_or_cpu_replay", [&] {
    const auto ctx = context(env);
    const RmsNormFixture f{"capture", {{2, 3}, {3, 1}, 2}, {{2, 3}, {3, 1}, 2}};
    const auto first = rms_fixture_input<float>(f),
               second = rms_fixture_input<float>(f, 4),
               weight = rms_fixture_weight<float>(3),
               initial = rms_fixture_initial<float>(f);
    Buffer<float> x(env, first), w(env, weight), out(env, initial);
    Contract::Args args{x.view(f.input), w.weight(3), out.view(f.output)};
    auto plan = functional::prepare_rms_norm(ctx, args.input, args.weight,
                                             args.out, {.25f});
#ifdef INFINIOPS_TEST_CUDA
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    if (env.gpu) {
      rms_require(plan.capture_safe(),
                  "canonical lost native capture capability");
      checked(cudaStreamBeginCapture(static_cast<cudaStream_t>(env.stream),
                                     cudaStreamCaptureModeThreadLocal),
              "begin capture");
      plan.run(ctx, args);
      checked(
          cudaStreamEndCapture(static_cast<cudaStream_t>(env.stream), &graph),
          "end capture");
      std::size_t nodes = 0;
      checked(cudaGraphGetNodes(graph, nullptr, &nodes), "graph nodes");
      rms_require(nodes == 1,
                  "canonical RMS capture did not produce one kernel");
      checked(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
              "instantiate");
    }
#endif
    for (int i = 0; i < 2; ++i) {
      const auto &input = i ? second : first;
      x.upload(input);
      out.upload(initial);
#ifdef INFINIOPS_TEST_CUDA
      if (env.gpu)
        checked(
            cudaGraphLaunch(executable, static_cast<cudaStream_t>(env.stream)),
            "replay");
      else
#endif
        plan.run(ctx, args);
      rms_check_output(
          out.download(),
          rms_reference(input, weight, initial, f.input, f.output, .25f),
          f.output, "strict replay");
      suite.record(std::string(env.gpu ? "graph_replay_" : "cpu_replay_") +
                       std::to_string(i),
                   out.download());
    }
#ifdef INFINIOPS_TEST_CUDA
    if (env.gpu) {
      cudaGraphExecDestroy(executable);
      cudaGraphDestroy(graph);
    }
#endif
  });
}
} // namespace
int main(int argc, char **argv) {
  try {
    rms_require(
        argc >= 2 && argc <= 4 &&
            (std::string(argv[1]) == "cpu" || std::string(argv[1]) == "gpu"),
        "usage: modern-matrix cpu|gpu [logical_device=0] [existing_dump_dir]");
    const bool gpu = std::string(argv[1]) == "gpu";
    Environment env(gpu, argc > 2 ? std::stoi(argv[2]) : 0);
    Suite suite;
    if (argc > 3)
      suite.dump = argv[3];
    pair_cases<float, float>(env, suite);
    pair_cases<Half, Half>(env, suite);
    pair_cases<BFloat, BFloat>(env, suite);
    if (gpu) {
      pair_cases<float, Half>(env, suite);
      pair_cases<float, BFloat>(env, suite);
      pair_cases<Half, float>(env, suite);
      pair_cases<Half, BFloat>(env, suite);
      pair_cases<BFloat, float>(env, suite);
      pair_cases<BFloat, Half>(env, suite);
    } else
      pair_cases<double, double>(env, suite);
    metadata_cases(env, suite);
    strict_lifetime(env, suite);
    rms_require(suite.names.size() == (gpu ? 9 : 4) * 13 + 26,
                "strict matrix case count changed");
    rms_require(suite.observations.size() == (gpu ? 9 : 4) * 37 + 2,
                "strict matrix observation count changed");
    std::cout << "{\"status\":\"PASS\",\"device\":\"" << argv[1]
              << "\",\"cases\":" << suite.names.size()
              << ",\"observations\":" << suite.observations.size()
              << ",\"performance_qualified\":false}\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
  }
}

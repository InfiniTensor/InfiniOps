#pragma once
#include "cuda_window.h"
#include "../../tools/tuning/reuse.h"

#include <iostream>
#include <map>
#include <limits>

namespace sample {
using namespace offline;

// Local, process-scoped experiment. The profile and SDK identity are part
// of the scope. No artifacts are imported from a different worker.
template<class Fixture>
void experiment(Worker &worker, Fixture &data, Lifetime life, size_t calls,
                const std::string &deployment, bool audit, const Suggestions &seeds = {}) {
  using Op = typename Fixture::Op;
  const auto &ctx = worker.ctx;
  const auto target = worker.target();
  const auto &reg = sdk::global_registry();
  const bool graph = life == Lifetime::HotGraph;
  const MeasurementProfile profile{life, Objective::Throughput, calls, 1};
  const Scope scope = profile.scope(target, deployment,
      graph ? ExecutionMode::DeviceGraph : ExecutionMode::Eager, ctx.workspace_size_in_bytes);
  const auto args = data.args();
  const auto attrs = data.attrs();
  const auto base = reg.prepare_fixed<Op>(ctx, args, attrs).provider_id();
  bool baseline_ok = false;
  std::map<std::string, size_t> requirements;
  std::vector<std::string> candidates;
  std::cout << "profile " << Op::key << ' ' << data.label() << ' '
            << (graph ? "graph" : life == Lifetime::Retained ? "retained" : "per-call")
            << " calls=" << calls << " default=" << base << '\n';

  for (const auto &id : reg.provider_ids<Op>(ctx.device.type())) {
    if (!reg.can_prepare<Op>(ctx, args, attrs, Policy{id}))
      continue;
    auto plan = reg.prepare<Op>(ctx, args, attrs, Policy{id});
    if (plan.workspace_size_in_bytes() > scope.workspace_budget || (graph && !plan.capture_safe())) {
      std::cout << "excluded " << id << '\n';
      continue;
    }
    if (audit) {
      Graph replay;
      if (graph)
        replay.record(ctx, [&] { plan.call(ctx, args); });
      data.audit([&] {
        if (graph) replay.launch(ctx);
        else plan.call(ctx, args);
        check(cudaStreamSynchronize(stream(ctx)));
      });
      std::cout << "verified " << id << '\n';
    }
    if (!audit)
      std::cout << "eligible " << id << '\n';
    requirements.emplace(id, plan.workspace_size_in_bytes());
    if (id == base)
      baseline_ok = true;
    else
      candidates.push_back(id);
  }
  require(!requirements.empty(), "no supported provider");
  if (!baseline_ok) {
    bool rejected = false;
    try {
      SelectionSession(reg, scope, drain).prepare<Op>(ctx, args, attrs);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "product restrictions were bypassed");
    std::cout << "default rejected; no paired benchmark\n";
    return;
  }
  if (audit)
    return;
  auto snapshot = [&](const std::string &id) {
    SelectionSnapshot::Builder builder(reg, scope);
    if (id != base) {
      QualifiedImage image{id, ctx.device.type(), target.runtime, target.architecture,
                           {}, requirements.at(id), graph};
      auto status = builder.template add_for_target<Op>(
          reg, profile.deployment_id(deployment), target, ctx, args, attrs, {image});
      require(bool(status), status.reason);
    }
    return std::move(builder).finish();
  };

  auto timed = [&](const std::string &id, Phase phase, bool force_session = false) {
    SnapshotPublication publication(reg, scope);
    require(publication.publish(0, {1, snapshot(id)}), "publication failed");
    SelectionSession session(reg, scope, drain, &publication);
    const Policy explicit_id{id};
    const bool product = id == base && !force_session;
    auto prepare = [&] {
      if (product)
        return reg.prepare_fixed<Op>(ctx, args, attrs);
      if (phase == Phase::Search)
        return reg.prepare<Op>(ctx, args, attrs, explicit_id);
      return session.prepare<Op>(ctx, args, attrs);
    };
    auto plan = prepare();
    require(plan.provider_id() == id && plan.workspace_size_in_bytes() == requirements.at(id),
            "wrong plan");
    Graph replay;
    if (graph) {
      require(plan.capture_safe(), "not capturable");
      replay.record(ctx, [&] { plan.call(ctx, args); });
    }
    auto submit = [&] {
      if (graph) replay.launch(ctx);
      else if (life == Lifetime::Retained) plan.call(ctx, args);
      else prepare().call(ctx, args);
    };
    data.reset();
    for (unsigned i = 0; i < 32; ++i) submit();
    check(cudaStreamSynchronize(stream(ctx)));
    data.reset();
    check(cudaStreamSynchronize(stream(ctx)));
    using Clock = std::chrono::steady_clock;
    const auto t = Clock::now();
    for (size_t i = 0; i < calls; ++i) submit();
    check(cudaStreamSynchronize(stream(ctx)));
    const auto end = Clock::now();
    data.verify(calls);
    return std::chrono::duration<double>(end-t).count();
  };
  // A peer only narrows the offline search. All candidates were checked
  // locally in audit and the selected one must pass local confirmation.
  const auto group = suggestion_key(target, profile, deployment, worker.family(), scope.mode,
      scope.workspace_budget, workload_key(ctx.device, Op::metadata(args), attrs));
  if (apply_suggestion(seeds, group, candidates))
    std::cout << "recheck " << candidates.front() << '\n';
  auto result = search(base, candidates, candidates.size(), 5, Enumerate{}, timed,
      [](const auto &, const auto &blocks) {
        return std::all_of(blocks.begin(), blocks.end(),
                           [](const Block &b) { return b.ratio() < 0.97; });
      });
  auto report = [&](const std::string &tag, const Block &block) {
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10) << tag;
    for (double seconds : block.seconds)
      std::cout << ' ' << seconds * 1e6 / calls;
    std::cout << '\n';
  };
  for (const auto &trial : result.trials) report("search " + trial.id, trial.block);
  for (const auto &block : result.holdout) report("confirm", block);
  const auto selected = result.winner.value_or(base);
  // Isolate selection cost from a change of implementation. A is the
  // direct provider (product default on a miss), B the pinned session.
  for (int i = 0; i < 5; ++i) {
    Block same{{timed(selected, Phase::Search),
                timed(selected, Phase::Confirmation, true),
                timed(selected, Phase::Confirmation, true),
                timed(selected, Phase::Search)}};
    report("same", same);
  }
  if (life == Lifetime::Retained) {
    // Same decision, different lifetime. This diagnostic must not participate
    // in selection: it compares cost models, not interchangeable providers.
    SnapshotPublication table(reg, scope);
    require(table.publish(0, {1, snapshot(selected)}), "publication failed");
    SelectionSession session(reg, scope, drain, &table);
    auto site = session.bind<Op>(ctx, args, attrs);
    require(site.provider_id() == selected, "bound provider mismatch");
    auto window = [&](bool reuse) {
      auto submit = [&] {
        if (reuse) site.call(ctx, args);
        else session.prepare<Op>(ctx, args, attrs).call(ctx, args);
      };
      data.reset();
      for (int i = 0; i < 16; ++i) submit();
      check(cudaStreamSynchronize(stream(ctx)));
      data.reset();
      check(cudaStreamSynchronize(stream(ctx)));
      const auto start = std::chrono::steady_clock::now();
      for (size_t i = 0; i < calls; ++i) submit();
      check(cudaStreamSynchronize(stream(ctx)));
      const auto end = std::chrono::steady_clock::now();
      data.verify(calls);
      return std::chrono::duration<double>(end-start).count();
    };
    for (int i = 0; i < 5; ++i)
      report("reuse", Block{{window(false), window(true), window(true), window(false)}});
  }
  SnapshotPublication final(reg, scope);
  require(final.publish(0, {1, snapshot(selected)}), "cannot publish final decision");
  SelectionSession pinned(reg, scope, drain, &final);
  require(pinned.prepare<Op>(ctx, args, attrs, Policy{base}).provider_id() == base,
          "explicit policy overridden");
  auto plan = pinned.prepare<Op>(ctx, args, attrs);
  require(plan.provider_id() == selected, "unexpected final provider");
  data.reset();
  Graph replay;
  if (graph) {
    replay.record(ctx, [&] { plan.call(ctx, args); });
    replay.launch(ctx);
  } else {
    plan.call(ctx, args);
  }
  check(cudaStreamSynchronize(stream(ctx)));
  data.verify(1);
  if (result.winner)
    std::cout << "suggest " << group << ' ' << selected << '\n';
  std::cout << "selected " << plan.provider_id() << std::endl;
}
} // namespace sample

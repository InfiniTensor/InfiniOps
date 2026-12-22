// Installed-SDK consumer. The fixture knows the old signature, while policy
// and timing use the same mechanism for every legacy interface.
#include <infini/ops.h>
#include "fused_add_rms_norm_key.h"
#include "recurrent_gated_delta_rule_key.h"
#include "fused.h"
#include "state.h"

namespace sample {
template <class Legacy, class Fixture, class... Args>
void exercise(Worker &w, Fixture &fixture, bool explicit_slot, Args... args) {
  Handle handle;
  handle.set_stream(w.ctx.stream);
  auto policy = Legacy::DefaultConfig(w.ctx.device.type());
  if (explicit_slot) policy.set_implementation_index(policy.implementation_index());
  require(Legacy::CanMake(policy,args...), "legacy CanMake failed");
  auto instance = Legacy::Make(policy,args...);
  require(bool(instance), "legacy Make failed");
  auto sync = [&] { check(cudaStreamSynchronize(stream(w.ctx))); };
  auto object = [&] { (*instance)(handle,args...); };
  auto direct = [&] { Legacy::Call(handle,policy,args...); };
  fixture.audit([&] { direct(); sync(); });
  fixture.audit([&] { object(); sync(); });
  std::cout << "audited Call Make capture=" << instance->capture_safe() << '\n';
  if (instance->capture_safe()) {
    Graph graph;
    graph.record(w.ctx, object);
    fixture.audit([&] { graph.launch(w.ctx); sync(); });
    std::cout << "audited graph\n";
  }
  // Compare against a pinned slot with independent resets in the same process.
  if (explicit_slot) return;
  auto original = policy;
  original.set_implementation_index(original.implementation_index());
  auto baseline = Legacy::Make(original,args...);
  require(instance->capture_safe() == baseline->capture_safe(), "capture contract changed");
  Graph graphs[2];
  if (instance->capture_safe()) {
    for (bool choose : {false,true})
      graphs[choose].record(w.ctx, [&] { (*(choose ? instance : baseline))(handle,args...); });
  }
  for (int path=0; path<(instance->capture_safe() ? 3 : 2); ++path) {
    auto timed = [&](bool choose) {
      auto run = [&] {
        if (path==0) Legacy::Call(handle,choose ? policy : original,args...);
        else if (path==1) (*(choose ? instance : baseline))(handle,args...);
        else graphs[choose].launch(w.ctx);
      };
      fixture.reset();
      for (int i = 0; i < 8; ++i) run();
      sync();
      fixture.reset();
      sync();
      constexpr size_t calls = 128;
      const auto begin = std::chrono::steady_clock::now();
      for (size_t i=0; i<calls; ++i) run();
      sync();
      const auto end = std::chrono::steady_clock::now();
      fixture.verify(calls);
      return std::chrono::duration<double,std::micro>(end-begin).count()/calls;
    };
    for (int i = 0; i < 5; ++i) {
      std::cout << (path==0 ? "Call" : path==1 ? "Make" : "Graph");
      for (bool chosen : {false,true,true,false})
        std::cout << ' ' << timed(chosen);
      std::cout << '\n';
    }
  }
}
// Use the shared mathematical oracle, with the fixed interface's different
// invalid-slot policy. In separate mode each request owns one state row.
struct LegacyState : State {
  bool indexed;
  LegacyState(const Context &ctx, bool use_indices)
      : State(ctx,3,64), indexed(use_indices) {}

  template<class F> void audit(F run) {
    reset();
    computed = 0;
    expected_pool = pool.host;
    expected_out = out.host;
    for (int t=0; t<5; ++t) {
      std::iota(slots.host.begin(),slots.host.end(),0);
      if (indexed) {
        if (t==1) std::reverse(slots.host.begin(), slots.host.end());
        if (t==2) slots.host[0] = -1;
        if (t==3) slots.host[0] = int(batch+1);
        if (t==2 || t==3) std::fill_n(expected_out.begin(), 2*d, 0.f);
      }
      slots.upload();
      v.host[0] = t==4 ? .4f : .05f*t;
      v.upload();
      step();
      run();
      compare();
    }
  }
};
} // namespace sample

int main(int argc, char **argv) try {
  using namespace sample;
  Worker w;
  require(argc == 3,"expected fixture and selection intent");
  const bool pin = std::string(argv[2]) == "pin";
  require(pin || std::string(argv[2]) == "auto","unknown selection intent");
  if (std::string(argv[1]) == "fused") {
    Fused fixture(w.ctx,32,1024);
    auto a = fixture.args();
    exercise<FusedAddRmsNorm>(w, fixture, pin, a.input, a.residual, a.weight, fixture.attrs().epsilon);
  } else {
    const bool indexed = std::string(argv[1]) == "indexed";
    require(indexed || std::string(argv[1]) == "state","unknown fixture");
    LegacyState fixture(w.ctx,indexed);
    const auto data = fixture.args();
    const auto pool = fixture.pool.view({fixture.batch,2,fixture.d,fixture.d});
    const auto a = indexed ? data : State::Op::Args{
        data.q, data.k, data.v, data.g, data.beta, pool, std::nullopt, std::nullopt, data.out, pool};
    exercise<RecurrentGatedDeltaRule>(w, fixture, pin, a.q, a.k, a.v, a.g, a.beta,
        a.initial_state, a.initial_state_indices, a.final_state_indices, a.out, a.final_state,
        fixture.attrs().use_qk_l2norm);
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}

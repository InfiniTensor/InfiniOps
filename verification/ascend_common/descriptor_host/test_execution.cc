#include "pointwise/execution.h"
#include "softmax/submission.h"
#include "cat/execution.h"
#include "matmul/submission.h"
#include <algorithm>
#include <iostream>
using namespace infini::ops::ascend::aclnn;
void require(bool value, const std::string &message) { if (!value) throw std::runtime_error(message); }
int count(const std::string &name) { return (int)std::count(events.begin(),events.end(),name); }
void reset() { events.clear(); addresses.clear(); failure.clear(); alive=true; attribute=-1; }
template<class F> void throws(F f) { bool caught=false; try { f(); } catch(const std::exception &) { caught=true; } require(caught,"expected exception"); }
const Tensor a{(void*)1,1}, b{(void*)2,2}, y{(void*)3,7};
const Tensor a2{(void*)4,1}, b2{(void*)5,2}, y2{(void*)6,9};

template<bool Legacy, class Make, class Run> void exercise(const char *name, int arity, Make make, Run run) {
  reset();
  {
    auto plan=make();
    run(plan, (void*)10, false);
    require(count("query")==1 && count("execute")==1 && count("ensure")==1, std::string(name)+" first execution");
    require(count("get")==arity, std::string(name)+" descriptor get count");
    require(count("repeatable")== (Legacy ? 1 : 0), std::string(name)+" repeatable policy");
    require(addresses.front()==a.ptr && addresses.back()==y.ptr, std::string(name)+" real query addresses");
    addresses.clear();
    run(plan, (void*)11, true);
    require(count("query")== (Legacy ? 1 : 2), std::string(name)+" query count");
    require(count("nonempty_query_state")==0, std::string(name)+" fresh query state");
    require(addresses.front()==a2.ptr && addresses.back()==y2.ptr, std::string(name)+" changed addresses");
    if (Legacy) {
      require(count("input0")==1 && count("output0")==1 && count("input1")== (arity==3 ? 1 : 0), std::string(name)+" rebind indices");
      if (arity==3) require(addresses[1]==b2.ptr, "mul second input address");
    }
    if (std::string(name)=="cast") require(attribute==7,"cast output dtype frozen");
    if (std::string(name)=="softmax") require(attribute==3,"softmax axis frozen");
    if (std::string(name)=="matmul") {
      require(attribute == 1, "Matmul cube math type");
      require(count("frozen_cache") == 3 && count("frozen_pool") == 2, "Matmul frozen backend hooks");
    }
  }
  require(count("release")== (Legacy ? arity : 0),std::string(name)+" release policy");
}

template<class Make, class Run> void errors(Make make, Run run) {
  reset();
  {
    auto plan=make();
    run(plan,(void*)10,false);
    events.clear();
    failure="raw";
    throws([&]{run(plan,(void*)11,true);});
    require(count("raw")==1 && count("query")==0 && count("execute")==0, "typed failed raw rebind");
  }
  for (const char *kind : {"bind_checked","query","null","execute"}) {
    reset(); auto plan=make(); failure=kind;
    throws([&]{run(plan,(void*)10,false);});
    require(count("query") <= 1 && count("execute") == (std::string(kind)=="execute" ? 1 : 0), std::string(kind)+" checked failure");
  }
}
template<class Make, class Run> void legacy_errors(Make make, Run run, int arity) {
  for (std::string kind : {"bind_checked","query","null","repeatable","execute","raw","input0","input1","output0"}) {
    if (arity == 2 && kind == "input1") continue;
    const bool rebind = kind=="raw" || kind=="input0" || kind=="input1" || kind=="output0";
    reset(); {
      auto plan=make();
      if (rebind) run(plan,(void*)10,false);
      events.clear();
      failure=kind;
      throws([&]{run(plan,(void*)11,true);});
      require(count("execute") == (kind=="execute" ? 1 : 0),kind+" submission count");
      if (kind!="execute") require(!count("ensure"),kind+" used workspace");
      if (kind=="query" || kind=="null") require(!count("repeatable"),kind+" published executor");
      if (kind=="raw" || kind=="input0" || kind=="input1") require(!count("output0"),kind+" continued rebinding");
      const auto after = events;
      failure.clear();
      throws([&]{run(plan,(void*)11,true);});
      require(events==after,kind+" retried failed plan");
    }
    require(count("release")==(kind=="bind_checked" ? 0 : arity), "detach only after complete binding");
  }
  for (int i=2;i<=arity;++i) {
    reset();
    {
      auto plan=make();
      failure="bind"+std::to_string(i);
      throws([&]{run(plan,(void*)10,false);});
      require(!count("query") && !count("execute"),"partial bind continued");
    }
    require(!count("release") && count("destroy")==i-1,"partial descriptors must be destroyed");
  }
  reset(); { auto plan=make(); alive=false; }
  require(count("release")==0,"runtime down skips release");
}
void cat_protocol() {
  reset();
  {
    CatExecution<false, FrozenBackend> plan({a,b},-1,y);
    plan.run((void*)10,{a,b},y);
    require(count("query")==1 && count("repeatable")==1 && attribute==-1, "Cat first prepare and frozen axis");
    plan.run((void*)11,{a2,b2},y2);
    require(count("query")==1 && count("output0")==1 && count("execute")==2 && attribute==-1, "Cat rebind and changed stream");
    require(count("frozen_cache")==6 && count("frozen_pool")==2, "Cat uses frozen hooks");
  }
  require(count("release")==3 && count("destroy_list")==1, "Cat releases list-owned descriptors");
  reset();
  {
    CatExecution<true, FrozenBackend> plan({a,b},-1,y);
    failure="list";
    throws([&]{plan.run((void*)10,{a,b},y);});
    require(count("query")==0 && count("execute")==0, "Cat list failure stops execution");
  }
  reset();
  {
    CatExecution<true, FrozenBackend> plan({a,b},-1,y);
    failure="repeatable";
    throws([&]{plan.run((void*)10,{a,b},y);});
    failure.clear();
    throws([&]{plan.run((void*)10,{a,b},y);});
    require(count("query")==1 && count("execute")==0, "Cat failed prepare cannot retry implicitly");
  }
}
int main() { try {
  cat_protocol(); std::cout << "PASS cat_protocol\n";
  auto cast_run=[](auto &p, void *s, bool next){p.run(s,next?a2:a,next?y2:y);};
  auto mul_run=[](auto &p, void *s, bool next){p.run(s,next?a2:a,next?b2:b,next?y2:y);};
  auto soft_run=cast_run;
#define CHECK(SUB, ARITY, CTOR, RUN, NAME) \
  exercise<false>(NAME,ARITY,[]{return DescriptorExecution<SUB,false> CTOR;},RUN); \
  exercise<true>(NAME,ARITY,[]{return DescriptorExecution<SUB,true> CTOR;},RUN); \
  errors([]{return DescriptorExecution<SUB,false> CTOR;},RUN); \
  legacy_errors([]{return DescriptorExecution<SUB,true> CTOR;},RUN,ARITY); \
  std::cout << "PASS " NAME " typed/legacy and errors\n";
  CHECK(CastSubmission,2,(a,y),cast_run,"cast")
  CHECK(MulSubmission,3,(a,b,y),mul_run,"mul")
  CHECK(SoftmaxSubmission,2,(a,3,y),soft_run,"softmax")
  CHECK(MatmulSubmission<FrozenBackend>,3,(a,b,y),mul_run,"matmul")
  reset();
  {
    DescriptorExecution<MatmulSubmission<FrozenBackend>, false> plan(a, b, y);
    plan.run((void *)10, a, b, y);
    alive = false;
    plan.detach_descriptors();
  }
  require(count("release") == 3 && count("frozen_alive") == 0, "Matmul detaches when context is unavailable");
  reset();
  { DescriptorExecution<MulSubmissionFor<FrozenBackend>,true> frozen(a,b,y); frozen.run((void*)10,a,b,y); }
  require(count("frozen_cache")==3 && count("frozen_pool")==1 && count("frozen_alive")==1, "frozen Mul backend hooks");
  std::cout << "PASS frozen_mul_backend\n";
#undef CHECK
} catch(const std::exception &e) { std::cerr << e.what() << '\n'; return 1; } }




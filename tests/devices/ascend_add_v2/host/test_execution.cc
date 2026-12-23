#include "add_v2/execution.h"
#include <algorithm>
#include <iostream>
#include <type_traits>
using namespace infini::ops::ascend::aclnn;

void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}
int count(const char *name) { return (int)std::count(trace.begin(), trace.end(), name); }
void reset() {
  trace.clear(); queried.clear(); bound.clear(); fail.clear();
  current = owner; device = 0; alive = true;
}
const Tensor a{(void *)11}, b{(void *)12}, y{(void *)13};
const Tensor a2{(void *)21}, b2{(void *)22}, y2{(void *)23};
const Context context{{}, (void *)3};

template<class Function> void throws(Function fn, const char *message) {
  bool thrown = false;
  try { fn(); } catch (const std::exception &) { thrown = true; }
  require(thrown, message);
}
void legacy_binding() {
  reset();
  {
    AddExecution<false> x(a, b, y, 2);
    x.run((void *)3, a, b, y);
    require(queried == std::vector<void *>({a.p,b.p,y.p}), "legacy first query addresses");
    require(observed_alpha == 2 && count("bind_input") == 0, "legacy alpha and no first rebind");
    x.run((void *)4, a2, b2, y2);
    require(bound == std::vector<void *>({a2.p,b2.p,y2.p}), "legacy rebind addresses");
    require(count("query") == 1 && count("submit") == 2 && count("context") == 0, "legacy reuse and changed stream");
  }
  require(count("release_tensor") == 3 && count("destroy_executor") == 0 && count("destroy_scalar") == 1, "legacy cleanup");
}
void legacy_errors_and_shutdown() {
  reset();
  { AddExecution<false> x(a,b,y,2); fail="query"; x.run((void *)3,a,b,y);
    require(count("repeatable") == 1 && count("submit") == 1, "legacy ignores query error"); }
  reset();
  { AddExecution<false> x(a,b,y,2); alive=false; }
  require(count("release_tensor") == 0 && count("destroy_scalar") == 0 && count("release_scalar") == 1, "legacy shutdown avoids vendor cleanup");
}
void typed_binding_and_owner() {
  reset();
  {
    AddExecution<true> x(a,b,y,2,&context);
    require(trace.size() >= 3 && trace[0] == "context" && trace[1] == "device" && trace[2] == "alpha", "typed owner checked before alpha");
    x.run((void *)3,a,b,y);
    require(queried == std::vector<void *>({nullptr,nullptr,nullptr}) && observed_alpha == 2, "typed query addresses and alpha");
    require(bound == std::vector<void *>({a.p,b.p,y.p}), "typed first rebind addresses");
    x.run((void *)3,a2,b2,y2);
    require(count("query") == 1 && count("bind_input") == 2, "typed executor reuse");
    throws([&]{ x.run((void *)4,a,b,y); }, "typed rejects changed stream");
    require(count("submit") == 2, "changed stream must not submit");
    current = (void *)9;
  }
  require(count("destroy_executor") == 1 && count("destroy_tensor") == 3 && count("destroy_scalar") == 1 && current == (void *)9, "typed owner cleanup and caller restore");
}
void typed_cleanup() {
  reset();
  { AddExecution<true> x(a,b,y,2,&context); }
  require(count("destroy_executor") == 0 && count("destroy_tensor") == 3 && count("destroy_scalar") == 1, "cleanup without executor");
  reset();
  { AddExecution<true> x(a,b,y,2,&context); x.run((void *)3,a,b,y); fail="destroy_executor"; }
  require(count("release_tensor") == 3 && count("release_scalar") == 1 && count("destroy_tensor") == 0, "failed executor destroy releases ownership");
  reset();
  { AddExecution<true> x(a,b,y,2,&context); x.run((void *)3,a,b,y); current=(void *)9; fail="set_context"; }
  require(count("destroy_executor") == 0 && count("release_tensor") == 3 && count("release_scalar") == 1, "failed owner switch avoids vendor cleanup");
}
void typed_errors() {
  for (const char *failure : {"query", "repeatable", "bind_input", "bind_other", "bind_out", "submit"}) {
    reset();
    { AddExecution<true> x(a,b,y,2,&context); fail=failure;
      throws([&]{ x.run((void *)3,a,b,y); }, failure);
      require(count("query") == 1 && count("submit") == (std::string(failure)=="submit" ? 1 : 0), std::string(failure)+" must not retry or enqueue after error"); }
  }
  reset();
  {
    AddExecution<true> x(a,b,y,2,&context);
    fail = "null_executor";
    throws([&]{ x.run((void *)3,a,b,y); }, "reject successful query without executor");
    require(count("query") == 1 && count("repeatable") == 0 && count("submit") == 0,
            "null executor cannot proceed or retry automatically");
  }
  for (const char *failure : {"query", "repeatable", "bind_input", "bind_other", "bind_out"}) {
    reset();
    AddExecution<true> x(a,b,y,2,&context);
    fail = failure;
    throws([&]{ x.run((void *)3,a,b,y); }, failure);
    require(count("query") == 1 && count("submit") == 0,
            std::string(failure) + " cannot auto-retry or submit");
    fail.clear();
    x.run((void *)3,a2,b2,y2);
    const bool unpublished = std::string(failure) == "query" || std::string(failure) == "repeatable";
    require(count("query") == (unpublished ? 2 : 1) && count("submit") == 1,
            std::string(failure) + " explicit retry must respect executor publication");
    require(bound.size() >= 3 && std::vector<void *>(bound.end()-3,bound.end()) ==
                std::vector<void *>({a2.p,b2.p,y2.p}),
            std::string(failure) + " explicit retry must bind new addresses");
  }
  reset();
  {
    AddExecution<true> x(a,b,y,2,&context);
    x.run((void *)3,a,b,y);
    fail="get";
    throws([&]{ x.run((void *)3,a2,b2,y2); }, "reject null descriptor on rebind");
    require(count("query") == 1 && count("submit") == 1,
            "null rebind must not query or enqueue");
  }
  reset(); device=1;
  throws([&]{ AddExecution<true> x(a,b,y,2,&context); }, "reject wrong device");
  require(count("alpha") == 0, "wrong device precedes alpha");
  reset(); fail="alpha";
  throws([&]{ AddExecution<true> x(a,b,y,2,&context); }, "reject failed alpha");
  require(count("query") == 0, "alpha failure cannot query");
  reset();
  { AddExecution<true> x(a,b,y,2,&context); fail="get";
    throws([&]{ x.run((void *)3,a,b,y); }, "reject failed descriptor");
    require(count("query") == 0 && count("submit") == 0, "descriptor failure cannot query or submit"); }
  reset();
  { AddExecution<true> x(a,b,y,2,&context); current=(void *)9;
    throws([&]{ x.run((void *)3,a,b,y); }, "reject changed context");
    require(count("query") == 0 && count("submit") == 0, "changed context cannot query or submit"); }
}
void backend_selection() {
  static_assert(!std::is_move_constructible<AddExecution<false, NativeBackend>>::value,
                "prepared Add must not move its scalar storage");
  reset();
  { AddExecution<false, NativeBackend> x(a,b,y,2); x.run((void *)3,a,b,y); }
  require(count("native_pool") == 1 && count("native_alive") == 1 && count("frozen_pool") == 0,
          "native backend uses its own hooks");
  reset();
  { AddExecution<false, FrozenBackend> x(a,b,y,2); x.run((void *)3,a,b,y); }
  require(count("frozen_pool") == 1 && count("frozen_alive") == 1 && count("native_pool") == 0,
          "frozen backend uses its own hooks");
}
int main() {
  try {
    backend_selection(); std::cout << "PASS backend_selection\n";
    legacy_binding(); std::cout << "PASS legacy_binding\n";
    legacy_errors_and_shutdown(); std::cout << "PASS legacy_errors_and_shutdown\n";
    typed_binding_and_owner(); std::cout << "PASS typed_binding_and_owner\n";
    typed_cleanup(); std::cout << "PASS typed_cleanup\n";
    typed_errors(); std::cout << "PASS typed_errors (6 execution errors, null executor, 5 explicit retries)\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}





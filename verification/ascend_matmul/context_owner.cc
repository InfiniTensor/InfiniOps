#include <infini/ops/contracts/matmul.h>
#include <acl/acl.h>
#include "../ascend_common/device_fixture.h"

#include <iostream>
#include <optional>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;

void acl_check(aclError status, const char *message) {
  if (status != ACL_SUCCESS)
    throw std::runtime_error(std::string(message) + ": " + std::to_string(status));
}
aclrtContext current_context() {
  aclrtContext result = nullptr;
  acl_check(aclrtGetCurrentContext(&result), "get CANN context");
  require(result != nullptr, "missing current CANN context");
  return result;
}
class ForeignContext {
public:
  explicit ForeignContext(int device) : owner_(current_context()) {
    acl_check(aclrtCreateContext(&foreign_, device), "create foreign CANN context");
  }
  ~ForeignContext() {
    aclrtSetCurrentContext(owner_);
    if (foreign_) aclrtDestroyContext(foreign_);
    aclrtSetCurrentContext(owner_);
  }
  ForeignContext(const ForeignContext &) = delete;
  ForeignContext &operator=(const ForeignContext &) = delete;
  void enter() const { acl_check(aclrtSetCurrentContext(foreign_), "enter foreign context"); }
  void leave() const { acl_check(aclrtSetCurrentContext(owner_), "restore owner context"); }
  aclrtContext get() const { return foreign_; }
private:
  aclrtContext owner_, foreign_ = nullptr;
};

void verify(Device device, int physical) {
  Stream stream;
  Context context(device); context.stream = stream.value;
  Buffer<float> a(stream.value,{1,2,3,4,5,6}), b(stream.value,{1,2,3,4,5,6});
  Buffer<float> out(stream.value,{-9,-9,-9,-9}), guarded(stream.value,{-9,-9,-9,-9});
  auto x=a.view(device,{2,3},DataType::kFloat32);
  auto w=b.view(device,{3,2},DataType::kFloat32);
  auto y=out.view(device,{2,2},DataType::kFloat32);
  auto z=guarded.view(device,{2,2},DataType::kFloat32);
  const auto owner=current_context();
  ForeignContext foreign(physical);
  require(foreign.get()!=owner, "expected distinct CANN contexts");
  foreign.leave();
  std::optional plan{functional::prepare_matmul(context,x,w,y)};
  plan->run(context,{x,w,y});
  check(rt::StreamSynchronize(stream.value), "drain initial Matmul");
  out.compare({22,28,49,64});

  foreign.enter();
  bool rejected=false;
  try { plan->run(context,{x,w,z}); }
  catch (const std::invalid_argument &) { rejected=true; }
  require(rejected, "foreign CANN context accepted");
  require(current_context()==foreign.get(), "foreign context changed during rejection");
  foreign.leave();
  guarded.compare({-9,-9,-9,-9});
  std::cout << "PASS foreign context rejected before output write\n";

  foreign.enter();
  plan.reset();
  require(current_context()==foreign.get(), "destructor failed to restore foreign context");
  foreign.leave();
  std::cout << "PASS cross-context plan destruction restored caller\n";

  auto again=functional::prepare_matmul(context,x,w,z);
  again.run(context,{x,w,z});
  check(rt::StreamSynchronize(stream.value), "drain recovered Matmul");
  guarded.compare({22,28,49,64});
  std::cout << "PASS owner context can prepare and execute again\n";
}
}

int main(int argc, char **argv) {
  try {
    require(argc==2,"pass physical device ordinal");
    int physical=std::stoi(argv[1]);
    verify(select_device(physical),physical);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL Matmul context: " << error.what() << '\n';
    return 1;
  }
}

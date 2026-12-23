#include <infini/ops/contracts/add_v2.h>

#include <acl/acl.h>

#include "../ascend_common/device_fixture.h"

#include <iostream>
#include <optional>
#include <string_view>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;

void acl_check(aclError status, const char *message) {
  if (status != ACL_SUCCESS)
    throw std::runtime_error(std::string(message) + ": " + std::to_string(status));
}

aclrtContext current_context() {
  aclrtContext context = nullptr;
  acl_check(aclrtGetCurrentContext(&context), "read current native context");
  require(context != nullptr, "expected a current CANN context");
  return context;
}

class ForeignContext {
public:
  explicit ForeignContext(int device) : owner_(current_context()) {
    acl_check(aclrtCreateContext(&foreign_, device), "create foreign context");
  }
  ~ForeignContext() {
    aclrtSetCurrentContext(owner_);
    aclrtDestroyContext(foreign_);
  }
  ForeignContext(const ForeignContext &) = delete;
  ForeignContext &operator=(const ForeignContext &) = delete;

  void enter() const { acl_check(aclrtSetCurrentContext(foreign_), "enter foreign context"); }
  void leave() const { acl_check(aclrtSetCurrentContext(owner_), "restore owner context"); }
  aclrtContext get() const { return foreign_; }

private:
  aclrtContext owner_;
  aclrtContext foreign_ = nullptr;
};

void verify(Device device, int physical, bool observe) {
  Stream stream;
  Context context(device);
  context.stream = stream.value;
  Buffer<float> a(stream.value, {1, 2, 3, 4}), b(stream.value, {2, 4, 6, 8});
  Buffer<float> output(stream.value, {0, 0, 0, 0}), guarded(stream.value, {-9, -9, -9, -9});
  const auto lhs = a.view(device, {2, 2}, DataType::kFloat32);
  const auto rhs = b.view(device, {2, 2}, DataType::kFloat32);
  const auto out = output.view(device, {2, 2}, DataType::kFloat32);
  const auto sentinel = guarded.view(device, {2, 2}, DataType::kFloat32);
  const auto owner = current_context();
  ForeignContext foreign(physical);
  require(foreign.get() != owner, "expected two CANN contexts on the same device");
  foreign.leave();

  std::optional plan{functional::prepare_add_v2(context, lhs, rhs, out)};
  plan->run(context, {lhs, rhs, out});
  output.compare({3, 6, 9, 12});

  Stream other;
  Context changed(device);
  changed.stream = other.value;
  if (!observe) {
    plan->validate_execution(context, {lhs, rhs, sentinel});
    require(!plan->run_if_supported(changed, {lhs, rhs, sentinel}, {1.0}),
            "changed stream must be rejected during preflight");
  }
  foreign.enter();
  if (!observe)
    require(!plan->run_if_supported(context, {lhs, rhs, sentinel}, {1.0}),
            "foreign context must be rejected during preflight");
  bool rejected = false;
  try {
    plan->run(context, {lhs, rhs, sentinel});
    std::cout << "FOREIGN_CONTEXT_SUBMITTED\n" << std::flush;
  } catch (const std::invalid_argument &error) {
    rejected = std::string_view(error.what()).find("owning CANN context") != std::string_view::npos;
    std::cout << "FOREIGN_CONTEXT_INVALID_ARGUMENT " << error.what() << '\n';
  } catch (const std::exception &error) {
    std::cout << "FOREIGN_CONTEXT_VENDOR_ERROR " << error.what() << '\n' << std::flush;
    if (!observe)
      throw;
  }
  require(current_context() == foreign.get(), "submission changed the caller's native context");
  foreign.leave();
  const auto after = guarded.read();
  const bool untouched = after == std::vector<float>{-9, -9, -9, -9};
  std::cout << "FOREIGN_OUTPUT_UNTOUCHED " << untouched << '\n';
  if (observe)
    return;
  require(rejected && untouched, "foreign context must be rejected before writing the output");

  plan->run(context, {lhs, rhs, sentinel});
  guarded.compare({3, 6, 9, 12});
  foreign.enter();
  plan.reset();
  require(current_context() == foreign.get(), "plan cleanup failed to restore the caller context");
  foreign.leave();
  std::cout << "PASS owning context rejection, replay and cross-context destruction\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2 || (argc == 3 && std::string_view(argv[2]) == "observe"),
            "pass the physical device and optionally observe");
    const int index = std::stoi(argv[1]);
    verify(select_device(index), index, argc == 3);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

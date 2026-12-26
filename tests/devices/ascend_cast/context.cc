#include <infini/ops/contracts/cast.h>
#include <infini/rt/extensions.h>
#include <acl/acl.h>
#include "../ascend_common/device_fixture.h"

#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
const Policy rows{"ascend_vector.ascend.conversion.cast.rows"};

struct OtherContext {
  aclrtContext primary = nullptr, secondary = nullptr;
  aclrtStream stream = nullptr;

  explicit OtherContext(int device) {
    require(aclrtGetCurrentContext(&primary) == ACL_SUCCESS && primary, "primary context");
    require(aclrtCreateContext(&secondary, device) == ACL_SUCCESS && secondary != primary,
            "create distinct context");
  }
  OtherContext(const OtherContext &) = delete;
  OtherContext &operator=(const OtherContext &) = delete;
  ~OtherContext() {
    aclrtSetCurrentContext(secondary);
    if (stream) aclrtDestroyStream(stream);
    aclrtDestroyContext(secondary);
    aclrtSetCurrentContext(primary);
  }
};

// Each native context owns its allocations. A pooled buffer may retain the
// first context across this test's explicit context switches.
template<class T> struct LocalBuffer {
  void *data = nullptr;
  const size_t bytes;
  explicit LocalBuffer(const std::vector<T> &values) : bytes(values.size() * sizeof(T)) {
    require(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS, "allocate");
    require(aclrtMemcpy(data, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
            "upload");
  }
  LocalBuffer(const LocalBuffer &) = delete;
  LocalBuffer &operator=(const LocalBuffer &) = delete;
  ~LocalBuffer() { aclrtFree(data); }

  void compare(const std::vector<T> &expected) const {
    std::vector<T> actual(bytes / sizeof(T));
    require(aclrtMemcpy(actual.data(), bytes, data, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
            "download");
    require(actual == expected, "wrong context buffer contents");
  }
};

void verify(const Context &local, const Context &foreign) {
  LocalBuffer<uint16_t> x(std::vector<uint16_t>(128, 0x3f80));
  LocalBuffer<float> y(std::vector<float>(192, -7));
  contracts::Cast::Args args{Tensor(x.data, {8, 16}, DataType::kBFloat16, local.device),
                            Tensor(y.data, {8, 16}, DataType::kFloat32, local.device, {24, 1})};
  auto plan = functional::prepare_cast_args(local, args, {}, rows);
  uint32_t flag = 0;
  const auto valid = aclrtGetStreamOverflowSwitch(local.stream, &flag);
  const auto mismatch = aclrtGetStreamOverflowSwitch(foreign.stream, &flag);
  const auto rt_context = rt::CurrentGraphContext(static_cast<rt::Stream>(foreign.stream));
  const bool can_prepare = bool(functional::can_prepare_cast(foreign, args, {}, rows));
  bool rejected = false;
  try {
    plan.validate_execution(foreign, args);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  std::cout << "local=" << valid << " foreign=" << mismatch
            << " foreign_rt_valid=" << rt_context.valid()
            << " foreign_support=" << can_prepare << " rebound_rejected=" << rejected << std::endl;
  require(valid == ACL_SUCCESS && mismatch != ACL_SUCCESS, "stream check inconclusive");
  require(!can_prepare && rejected && !plan.run_if_supported(foreign, args, {}),
          "cross-context stream accepted");
  std::vector<float> expected(192, -7);
  y.compare(expected);
  plan.run(local, args);
  require(aclrtSynchronizeStream(local.stream) == ACL_SUCCESS, "finish local Cast");
  for (size_t i = 0; i < expected.size(); ++i)
    if (i % 24 < 16) expected[i] = 1;
  y.compare(expected);
  x.compare(std::vector<uint16_t>(128, 0x3f80));
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "usage: ascend_cast_context isolated-index");
  const int device = std::stoi(argv[1]);
  Context a(select_device(device)), b(a.device);
  Stream primary;
  a.stream = primary.value;
  OtherContext other(device);
  require(aclrtSetCurrentContext(other.secondary) == ACL_SUCCESS, "activate secondary");
  require(aclrtCreateStream(&other.stream) == ACL_SUCCESS, "secondary stream");
  b.stream = other.stream;
  verify(b, a);
  require(aclrtSetCurrentContext(other.primary) == ACL_SUCCESS, "activate primary");
  verify(a, b);
  std::cout << "PASS both context directions" << std::endl;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}

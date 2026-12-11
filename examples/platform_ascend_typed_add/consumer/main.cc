#include <infini/ops/contracts/add_v2.h>

#include <acl/acl.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_assembled_providers(Registry &);
}

namespace {
using namespace infini::ops;
using Add = contracts::AddV2;
constexpr std::size_t elements = 256 * 1024;
constexpr std::size_t guard = 16;
constexpr float sentinel = -897.0f;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void check(int status, const char *operation) {
  if (status)
    throw std::runtime_error(std::string(operation) + " failed (" +
                             std::to_string(status) + ")");
}

struct Runtime {
  int device;
  explicit Runtime(int index) : device(index) {
    check(aclInit(nullptr), "aclInit");
    try {
      check(aclrtSetDevice(device), "aclrtSetDevice");
    } catch (...) {
      aclFinalize();
      throw;
    }
  }
  ~Runtime() {
    aclrtResetDevice(device);
    aclFinalize();
  }
};

struct Stream {
  aclrtStream value = nullptr;
  Stream() { check(aclrtCreateStream(&value), "create stream"); }
  ~Stream() { aclrtDestroyStream(value); }
};

struct Event {
  aclrtEvent value = nullptr;
  Event() { check(aclrtCreateEvent(&value), "create event"); }
  ~Event() { aclrtDestroyEvent(value); }
  aclrtEventRecordedStatus recorded() const {
    aclrtEventRecordedStatus state{};
    check(aclrtQueryEventStatus(value, &state), "query event");
    return state;
  }
};

struct QueuedWork {
  aclrtStream stream;
  bool drained = false;
  ~QueuedWork() {
    if (!drained)
      aclrtSynchronizeStream(stream);
  }
  void drain() {
    check(aclrtSynchronizeStream(stream), "drain fixture stream");
    drained = true;
  }
};

struct Free {
  void operator()(void *value) const noexcept { aclrtFree(value); }
};
using Buffer = std::unique_ptr<void, Free>;

Buffer filled(std::size_t count, float value) {
  const std::vector<float> host(count, value);
  const auto bytes = host.size() * sizeof(float);
  void *data = nullptr;
  check(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate fixture buffer");
  Buffer buffer(data);
  check(aclrtMemcpy(buffer.get(), bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE),
        "upload fixture buffer");
  return buffer;
}

Tensor view(void *data, const Context &context) {
  return Tensor(data, {256, 1024}, DataType::kFloat32, context.device, {1024, 1});
}

struct Bank {
  Buffer a, b, out;
  float expected;
  Bank(float x, float y)
      : a(filled(elements, x)), b(filled(elements, y)),
        out(filled(elements + 2 * guard, sentinel)), expected(x + 0.5f * y) {}

  Add::Args args(const Context &context) const {
    return {view(a.get(), context), view(b.get(), context),
            view(static_cast<float *>(out.get()) + guard, context)};
  }

  void verify() const {
    std::vector<float> host(elements + 2 * guard);
    const auto bytes = host.size() * sizeof(float);
    check(aclrtMemcpy(host.data(), bytes, out.get(), bytes, ACL_MEMCPY_DEVICE_TO_HOST),
          "download fixture result");
    for (std::size_t i = 0; i < host.size(); ++i) {
      const bool outside = i < guard || i >= guard + elements;
      require(host[i] == (outside ? sentinel : expected), "Add result or guard differs");
    }
  }
};

void run(int device) {
  Runtime runtime(device);
  Stream stream;
  Stream different_stream;
  Event completion;
  Context context(Device(Device::Type::kAscend, device));
  context.stream = stream.value;
  context.acquire_workspace = [](std::size_t) -> WorkspaceLease {
    throw std::runtime_error("zero-workspace fixture requested a lease");
  };
  const Policy policy{"example.ascend.add_v2.cann82"};
  const Add::Attrs attrs{0.5};
  sdk::Registry registry;
  sdk::register_assembled_providers(registry);
  registry.freeze();
  Bank first(3.0f, 12.0f);
  Bank second(8.0f, -6.0f);
  const auto a = first.args(context);
  const auto b = second.args(context);
  const auto existing = sdk::global_registry().provider_ids<Add>(Device::Type::kAscend);
  require(std::find(existing.begin(), existing.end(), policy.provider_id) == existing.end(),
          "example unexpectedly registered into the installed SDK");
  require(registry.can_prepare<Add>(context, a, attrs).supported,
          "local registry did not infer the sole provider");
  require(!registry.can_prepare<Add>(context, a, {1.0}, policy),
          "unmeasured alpha was accepted");
  require(!registry.can_prepare<Add>(context, {a.input, a.other, a.input}, attrs, policy),
          "unmeasured alias was accepted");
  require(registry.can_prepare<Add>(context, a, attrs, policy).supported,
          "explicit provider unavailable");
  QueuedWork work{stream.value};
  {
    auto abandoned = registry.prepare<Add>(context, a, attrs, policy);
    require(abandoned.workspace_size_in_bytes() == 0, "abandoned plan has unexpected workspace");
  }
  {
    auto plan = registry.prepare<Add>(context, a, attrs, policy);
    require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
            "unexpected capture or workspace declaration");
    require(plan.provider_id() == policy.provider_id, "prepared the wrong provider");
    auto wrong = context;
    wrong.stream = different_stream.value;
    bool rejected = false;
    try {
      plan.call(wrong, a);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "prepared plan accepted another stream");
    for (int repeat = 0; repeat < 8; ++repeat) {
      plan.call(context, a);
      plan.call(context, b);
    }
    check(aclrtRecordEvent(completion.value, stream.value), "record completion");
    std::cout << "EVENT_BEFORE_PLAN_RELEASE " << int(completion.recorded()) << '\n';
  }
  std::cout << "EVENT_AFTER_PLAN_RELEASE " << int(completion.recorded()) << '\n';
  work.drain();
  first.verify();
  second.verify();
  std::cout << "PASSED ASCEND_TYPED_ADD 16 launches, two rebinding banks, output guards\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: ascend_typed_add device");
    run(std::stoi(argv[1]));
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

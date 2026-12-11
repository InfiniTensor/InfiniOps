// Standalone CANN probe. The provider package does not compile this file.
#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_add.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::size_t guard = 16;
constexpr float sentinel = -897.0f;
constexpr float alpha = 0.5f;
constexpr std::array<int64_t, 2> shape{256, 1024};
constexpr std::array<int64_t, 2> strides{shape[1], 1};
constexpr std::size_t elements = shape[0] * shape[1];

void check(int status, const char *operation) {
  if (status != 0)
    throw std::runtime_error(std::string(operation) + " status " +
                             std::to_string(status));
}

void mark(const char *phase) { std::cout << "PHASE " << phase << std::endl; }

struct Bank {
  void *a = nullptr;
  void *b = nullptr;
  void *output = nullptr;
  float a_value;
  float b_value;

  Bank(float a_value, float b_value) : a_value(a_value), b_value(b_value) {
    allocate(a, std::vector<float>(elements, a_value));
    allocate(b, std::vector<float>(elements, b_value));
    allocate(output, std::vector<float>(elements + 2 * guard, sentinel));
  }

  static void allocate(void *&data, const std::vector<float> &values) {
    const auto bytes = values.size() * sizeof(float);
    check(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
    check(aclrtMemcpy(data, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE),
          "upload probe data");
  }

  void *out_data() const { return static_cast<float *>(output) + guard; }

  void verify(bool executed) const {
    std::vector<float> values(elements + 2 * guard);
    const auto bytes = values.size() * sizeof(float);
    check(aclrtMemcpy(values.data(), bytes, output, bytes, ACL_MEMCPY_DEVICE_TO_HOST),
          "download probe result");
    for (std::size_t i = 0; i < values.size(); ++i) {
      const bool outside = i < guard || i >= guard + elements;
      const auto expected = executed && !outside ? a_value + alpha * b_value : sentinel;
      if (values[i] != expected)
        throw std::runtime_error("output or guard mismatch at element " + std::to_string(i));
    }
  }

  void release() {
    check(aclrtFree(output), "free probe output");
    check(aclrtFree(b), "free probe input B");
    check(aclrtFree(a), "free probe input A");
  }
};

aclTensor *tensor(void *address) {
  auto *result = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT,
                                 strides.data(), 0, ACL_FORMAT_ND,
                                 shape.data(), shape.size(), address);
  if (!result)
    throw std::runtime_error("aclCreateTensor returned null");
  return result;
}

struct AddState {
  // The scalar descriptor is valid through both phases of the operator.
  float scale = alpha;
  aclTensor *a;
  aclTensor *b;
  aclTensor *out;
  aclScalar *scalar;
  aclOpExecutor *executor = nullptr;
  uint64_t workspace_bytes = 0;
  void *workspace = nullptr;

  AddState(const Bank &initial, bool repeatable)
      : a(tensor(repeatable ? nullptr : initial.a)),
        b(tensor(repeatable ? nullptr : initial.b)),
        out(tensor(repeatable ? nullptr : initial.out_data())),
        scalar(aclCreateScalar(&scale, ACL_FLOAT)) {
    if (!scalar)
      throw std::runtime_error("aclCreateScalar returned null");
    check(aclnnAddGetWorkspaceSize(a, b, scalar, out, &workspace_bytes, &executor),
          "aclnnAddGetWorkspaceSize");
    if (!executor)
      throw std::runtime_error("aclnnAddGetWorkspaceSize returned no executor");
    if (repeatable)
      check(aclSetAclOpExecutorRepeatable(executor), "enable repeatable executor");
    if (workspace_bytes)
      check(aclrtMalloc(&workspace, workspace_bytes, ACL_MEM_MALLOC_NORMAL_ONLY),
            "allocate Add workspace");
    std::cout << "WORKSPACE_BYTES " << workspace_bytes << std::endl;
  }

  void bind(const Bank &live) {
    check(aclSetInputTensorAddr(executor, 0, a, live.a), "rebind A");
    check(aclSetInputTensorAddr(executor, 1, b, live.b), "rebind B");
    check(aclSetOutputTensorAddr(executor, 0, out, live.out_data()), "rebind output");
  }

  void submit(aclrtStream stream) {
    check(aclnnAdd(workspace, workspace_bytes, executor, stream), "aclnnAdd");
  }

  void destroy_executor() {
    mark("destroy-repeatable-executor");
    check(aclDestroyAclOpExecutor(executor), "destroy repeatable executor");
    mark("repeatable-executor-destroyed");
  }

  void destroy_descriptors() {
    mark("destroy-caller-descriptors");
    check(aclDestroyTensor(out), "destroy output descriptor");
    check(aclDestroyTensor(b), "destroy input B descriptor");
    check(aclDestroyTensor(a), "destroy input A descriptor");
    check(aclDestroyScalar(scalar), "destroy scalar descriptor");
    mark("caller-descriptors-destroyed");
  }
};

void run(int device, std::string_view mode) {
  const bool one_shot = mode == "one-shot";
  const bool abandoned = mode == "repeatable-abandoned";
  const bool drained = mode == "repeatable-drained";
  const bool queued = mode == "repeatable-queued";
  if (!one_shot && !abandoned && !drained && !queued)
    throw std::invalid_argument("unknown executor ownership case");

  check(aclInit(nullptr), "aclInit");
  check(aclrtSetDevice(device), "aclrtSetDevice");
  aclrtStream stream = nullptr;
  check(aclrtCreateStream(&stream), "create probe stream");
  Bank original(3.0f, 12.0f);
  Bank rebound(8.0f, -6.0f);
  mark("prepare");
  AddState state(original, !one_shot);
  aclrtEvent event = nullptr;

  if (one_shot) {
    state.submit(stream);
  } else if (!abandoned) {
    state.bind(original);
    state.submit(stream);
    if (drained)
      check(aclrtSynchronizeStream(stream), "drain before rebinding");
    state.bind(rebound);
    state.submit(stream);
  }

  if (queued) {
    check(aclrtCreateEvent(&event), "create completion event");
    check(aclrtRecordEvent(event, stream), "record completion event");
    aclrtEventRecordedStatus before{};
    check(aclrtQueryEventStatus(event, &before), "query completion before destroy");
    std::cout << "EVENT_RECORDED_BEFORE_DESTROY " << int(before) << std::endl;
    state.destroy_executor();
    state.destroy_descriptors();
    aclrtEventRecordedStatus after{};
    check(aclrtQueryEventStatus(event, &after), "query completion after destroy");
    std::cout << "EVENT_RECORDED_AFTER_DESTROY " << int(after) << std::endl;
  }

  mark("drain-and-verify");
  check(aclrtSynchronizeStream(stream), "drain probe stream");
  original.verify(!abandoned);
  rebound.verify(!abandoned && !one_shot);
  if (!queued) {
    if (!one_shot)
      state.destroy_executor();
    state.destroy_descriptors();
  }
  if (event)
    check(aclrtDestroyEvent(event), "destroy completion event");
  if (state.workspace)
    check(aclrtFree(state.workspace), "free Add workspace");
  rebound.release();
  original.release();
  check(aclrtDestroyStream(stream), "destroy probe stream");
  check(aclrtResetDevice(device), "aclrtResetDevice");
  check(aclFinalize(), "aclFinalize");
  std::cout << "PASSED " << mode << std::endl;
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 3)
      throw std::invalid_argument("usage: add-ownership physical-device case");
    run(std::stoi(argv[1]), argv[2]);
  } catch (const std::exception &error) {
    // The harness invokes each case in a separate process, preserving errors
    // and letting process teardown recover any unfinished diagnostic resources.
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

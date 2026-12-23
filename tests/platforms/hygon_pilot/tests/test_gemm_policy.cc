#include "../../../../providers/hygon/dtk/gemm/policy.h"

#include <exception>
#include <iostream>
#include <thread>

namespace {
using namespace infini::ops;
using Contract = contracts::Gemm;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

struct MockBackend {
  struct Handle {
    int device;
  };
  using BlasHandle = Handle *;
  inline static thread_local int current = 0;
  static constexpr int kSuccess = 0;
  inline static int creates = 0, destroys = 0;
  inline static bool fail_next_creation = false, wrong_cleanup = false;

  static int GetDevice(int *result) {
    *result = current;
    return 0;
  }
  static int SetDevice(int device) {
    current = device;
    return 0;
  }
  static int BlasCreate(BlasHandle *handle) {
    ++creates;
    *handle = new Handle{current};
    const bool fail = fail_next_creation;
    fail_next_creation = false;
    return fail ? 1 : 0;
  }
  static int BlasDestroy(BlasHandle handle) {
    ++destroys;
    wrong_cleanup = wrong_cleanup || handle->device != current;
    delete handle;
    return 0;
  }
};

void check_layout() {
  constexpr auto device = Device::Type::kHygon;
  const Context context(Device(device, 1));
  const auto meta = [&](const Tensor::Shape &shape, const Tensor::Strides &strides,
                        DataType dtype = DataType::kFloat32) {
    return Tensor(nullptr, shape, dtype, context.device, strides);
  };
  const auto a = meta({2, 2, 3}, {8, 4, 1});
  const auto b = meta({2, 3, 4}, {14, 1, 3});
  const auto y = meta({2, 2, 4}, {10, 5, 1});
  require(bool(hygon::qualify_gemm(context, {a, b, y}, 1)),
          "valid padded row/column batch layouts rejected");
  require(!hygon::qualify_gemm(context, {a, b, y}, 2),
          "foreign device accepted");
  const auto float64 = meta({2, 2, 4}, {10, 5, 1}, DataType::kFloat64);
  require(!hygon::qualify_gemm(context, {a, b, float64}, 1),
          "unsupported float64 storage accepted");
  const auto alias_batches = meta({2, 2, 3}, {3, 4, 1});
  require(!hygon::qualify_gemm(context, {alias_batches, b, y}, 1),
          "overlapping batch strides accepted");
  const auto broadcast = meta({1, 2, 3}, {0, 4, 1});
  require(!hygon::qualify_gemm(context, {broadcast, b, y}, 1),
          "unqualified zero-stride BLAS batching accepted");
  const auto nonunit = meta({2, 2, 3}, {30, 10, 2});
  require(!hygon::qualify_gemm(context, {nonunit, b, y}, 1),
          "stride unsupported by BLAS accepted");
}

void check_owner_pool() {
  std::exception_ptr failure;
  std::thread worker([&] {
    try {
      hygon::GemmHandlePool<MockBackend> handles;
      auto first = handles.get(0);
      require(first != nullptr && MockBackend::creates == 1, "first handle");
      try {
        handles.get(1);
        throw std::logic_error("wrong device did not reject");
      } catch (const std::invalid_argument &) {
      }
      require(MockBackend::creates == 1, "wrong device created a handle");
      MockBackend::SetDevice(1);
      MockBackend::fail_next_creation = true;
      try {
        handles.get(1);
        throw std::logic_error("creation failure did not propagate");
      } catch (const std::runtime_error &) {
      }
      require(MockBackend::destroys == 1, "partially created handle leaked");
      auto second = handles.get(1);
      require(second != first && second->device == 1 && MockBackend::creates == 3,
              "a different device reused the first handle");
      MockBackend::SetDevice(0);
      require(handles.get(0) == first && MockBackend::creates == 3,
              "return to an existing device created a second handle");
    } catch (...) {
      failure = std::current_exception();
    }
  });
  worker.join();
  if (failure)
    std::rethrow_exception(failure);
  require(MockBackend::creates == 3 && MockBackend::destroys == 3 &&
              !MockBackend::wrong_cleanup,
          "worker teardown did not release each handle on its owning device");
}
} // namespace

int main() {
  try {
    check_layout();
    check_owner_pool();
    std::cout << "HYGON_GEMM_LAYOUT_AND_HANDLE_OWNERSHIP_PASSED\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

#include "nvidia/cuda/copy/shared_metadata.h"
#include <array>
#include <cuda_runtime.h>
#include <infini/ops.h>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace infini::ops;
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
void check(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}
void driver(CUresult result) {
  if (result != CUDA_SUCCESS)
    throw std::runtime_error("CUDA context test failed");
}
struct CountedBackend {
  inline static int allocated = 0, freed = 0, uploads = 0;
  inline static bool fail_allocation = false, fail_upload = false;
  static constexpr auto kSuccess = cudaSuccess;
  static constexpr auto kMemcpyHostToDevice = cudaMemcpyHostToDevice;
  static auto GetDevice(int *device) { return cudaGetDevice(device); }
  static auto SetDevice(int device) { return cudaSetDevice(device); }
  static cudaError_t Malloc(void **out, std::size_t size) {
    if (fail_allocation)
      return cudaErrorMemoryAllocation;
    auto status = cudaMalloc(out, size);
    if (status == cudaSuccess)
      ++allocated;
    return status;
  }
  static auto Free(void *data) {
    ++freed;
    return cudaFree(data);
  }
  static cudaError_t Memcpy(void *out, const void *in, std::size_t size,
                            cudaMemcpyKind kind) {
    if (fail_upload)
      return cudaErrorInvalidValue;
    auto status = cudaMemcpy(out, in, size, kind);
    if (status == cudaSuccess)
      ++uploads;
    return status;
  }
};
struct ControlledEvents : infini::ops::nvidia::copy_metadata::EventApi {
  inline static int created = 0, destroyed = 0, queries = 0;
  inline static bool pending = false, fail_create = false, fail_record = false,
                     fail_query = false;
  static cudaError_t create(Event *event) {
    if (fail_create)
      return cudaErrorInvalidValue;
    const auto status = EventApi::create(event);
    if (status == cudaSuccess)
      ++created;
    return status;
  }
  static cudaError_t record(Event event) {
    return fail_record ? cudaErrorInvalidValue : EventApi::record(event);
  }
  static cudaError_t query(Event event) {
    ++queries;
    if (fail_query)
      return cudaErrorInvalidValue;
    return pending ? cudaErrorNotReady : EventApi::query(event);
  }
  static cudaError_t destroy(Event event) {
    ++destroyed;
    return EventApi::destroy(event);
  }
};
void publication_readiness() {
  using namespace infini::ops::nvidia::copy_metadata;
  std::vector<std::byte> bytes(64, std::byte{91});
  {
    ControlledEvents::pending = true;
    const auto before = CountedBackend::allocated;
    auto a = acquire<CountedBackend, ControlledEvents>(bytes);
    require(CountedBackend::allocated == before + 1,
            "creator allocated twice while its completion was pending");
    auto b = acquire<CountedBackend, ControlledEvents>(bytes);
    require(a != b && CountedBackend::allocated == before + 2,
            "pending DMA was reused by another creator");
    check(cudaStreamSynchronize(nullptr)); // Test setup, never SDK execution.
    ControlledEvents::pending = false;
    auto c = acquire<CountedBackend, ControlledEvents>(bytes);
    require(c == b && CountedBackend::allocated == before + 2,
            "completed DMA was not reused");
    const auto queries = ControlledEvents::queries;
    auto d = acquire<CountedBackend, ControlledEvents>(bytes);
    require(d == c && ControlledEvents::queries == queries,
            "known-complete resource still queried CUDA on every reuse");
  }
  for (int failure = 0; failure < 2; ++failure) {
    bytes.front() = std::byte(100 + failure);
    ControlledEvents::fail_create = failure == 0;
    ControlledEvents::fail_record = failure == 1;
    bool rejected = false;
    try {
      auto bad = acquire<CountedBackend, ControlledEvents>(bytes);
    } catch (const std::runtime_error &e) {
      const auto expected = failure == 0
                                ? "CudaCopy metadata event creation failed"
                                : "CudaCopy metadata event recording failed";
      require(std::string(e.what()) == expected,
              "wrong completion event failure");
      rejected = true;
    }
    ControlledEvents::fail_create = ControlledEvents::fail_record = false;
    require(rejected &&
                ControlledEvents::created == ControlledEvents::destroyed &&
                CountedBackend::allocated == CountedBackend::freed,
            "failed publication leaked a device buffer or event");
  }
  {
    bytes.front() = std::byte{111};
    auto a = acquire<CountedBackend, ControlledEvents>(bytes);
    check(cudaStreamSynchronize(nullptr));
    ControlledEvents::fail_query = true;
    const auto before = CountedBackend::allocated;
    bool rejected = false;
    try {
      auto invalid = acquire<CountedBackend, ControlledEvents>(bytes);
    } catch (const std::runtime_error &e) {
      require(std::string(e.what()) ==
                  "CudaCopy metadata readiness query failed",
              "wrong completion query failure");
      rejected = true;
    }
    ControlledEvents::fail_query = false;
    require(rejected && CountedBackend::allocated == before,
            "completion error caused a hidden retry");
    auto b = acquire<CountedBackend, ControlledEvents>(bytes);
    require(a == b, "completion error invalidated an owned resource");
  }
  require(ControlledEvents::created == ControlledEvents::destroyed &&
              CountedBackend::allocated == CountedBackend::freed,
          "completion publication resources leaked");
}
void descriptor_ownership() {
  using namespace infini::ops::nvidia::copy_metadata;
  CUcontext primary = nullptr;
  driver(cuCtxGetCurrent(&primary));
  require(primary != nullptr, "missing primary context");
  const std::vector<std::byte> bytes(64, std::byte{7});
  auto a = acquire<CountedBackend>(bytes);
  std::vector<std::byte> downloaded(bytes.size());
  check(cudaMemcpy(downloaded.data(), a->data(), bytes.size(),
                   cudaMemcpyDeviceToHost));
  require(downloaded == bytes, "descriptor upload was not exact");
  auto b = acquire<CountedBackend>(bytes);
  require(a == b && CountedBackend::allocated == 1 &&
              CountedBackend::uploads == 1,
          "live descriptors were not reused");
  auto changed = bytes;
  changed.back() = std::byte{8};
  auto other = acquire<CountedBackend>(changed);
  require(other != a, "descriptor equality ignored a byte");
  CUdevice device;
  driver(cuDeviceGet(&device, 0));
  CUcontext secondary = nullptr;
  driver(cuCtxCreate(&secondary, 0, device));
  auto separate = acquire<CountedBackend>(bytes);
  require(separate != a, "resources crossed CUDA contexts on the same device");
  driver(cuCtxSetCurrent(primary));
  separate.reset();
  CUcontext restored = nullptr;
  driver(cuCtxGetCurrent(&restored));
  require(restored == primary, "resource destruction changed caller context");
  driver(cuCtxDestroy(secondary));
  int devices = 0;
  check(cudaGetDeviceCount(&devices));
  if (devices > 1) {
    check(cudaSetDevice(1));
    auto another_device = acquire<CountedBackend>(bytes);
    require(another_device != a, "resources crossed devices");
    check(cudaSetDevice(0));
    another_device.reset();
    driver(cuCtxGetCurrent(&restored));
    require(restored == primary,
            "cross-device destruction changed caller context");
  }
  std::weak_ptr<Resource<CountedBackend>> weak = a;
  a.reset();
  require(!weak.expired(), "one operator retired another operator's resource");
  b.reset();
  require(weak.expired(), "resource index retained GPU allocation");
  other.reset();
  require(CountedBackend::allocated == CountedBackend::freed,
          "GPU metadata leaked");
  const auto fails = [&](bool allocation) {
    changed.front() = allocation ? std::byte{61} : std::byte{62};
    CountedBackend::fail_allocation = allocation;
    CountedBackend::fail_upload = !allocation;
    bool rejected = false;
    try {
      auto bad = acquire<CountedBackend>(changed);
    } catch (const std::bad_alloc &) {
      require(allocation, "wrong allocation error");
      rejected = true;
    } catch (const std::runtime_error &e) {
      require(!allocation &&
                  std::string(e.what()) == "CudaCopy metadata copy failed",
              "wrong upload error");
      rejected = true;
    }
    CountedBackend::fail_allocation = CountedBackend::fail_upload = false;
    require(rejected && CountedBackend::allocated == CountedBackend::freed,
            "failed resource was published or leaked");
    auto retry = acquire<CountedBackend>(changed);
    require(bool(retry), "failed resource poisoned retry");
  };
  fails(true);
  fails(false);
  require(CountedBackend::allocated == CountedBackend::freed,
          "retry resource leaked");
}

void public_graphs(bool transpose_output) {
  float *x[2], *y[2];
  for (int i = 0; i < 2; ++i) {
    check(cudaMalloc(reinterpret_cast<void **>(&x[i]), 6 * sizeof(float)));
    check(cudaMalloc(reinterpret_cast<void **>(&y[i]), 6 * sizeof(float)));
    check(cudaMemset(x[i], 0, 6 * sizeof(float)));
  }
  Device device(Device::Type::kNvidia, 0);
  Tensor::Strides in_strides =
      transpose_output ? Tensor::Strides{3, 1} : Tensor::Strides{1, 2};
  Tensor::Strides out_strides =
      transpose_output ? Tensor::Strides{1, 2} : Tensor::Strides{3, 1};
  Tensor in0(x[0], {2, 3}, DataType::kFloat32, device, in_strides);
  Tensor in1(x[1], {2, 3}, DataType::kFloat32, device, in_strides);
  Tensor out0(y[0], {2, 3}, DataType::kFloat32, device, out_strides);
  Tensor out1(y[1], {2, 3}, DataType::kFloat32, device, out_strides);
  auto config = Copy::DefaultConfig(Device::Type::kNvidia);
  std::unique_ptr<Operator<Copy>> operators[2];
  operators[0] = Copy::Make(config, in0, true, out0);
  check(
      cudaStreamSynchronize(nullptr)); // Make reuse eligibility deterministic.
  operators[1] = Copy::Make(config, in1, true, out1);
  require(operators[0]->capture_safe() && operators[1]->capture_safe(),
          "Copy capture capability changed");
  cudaStream_t streams[2];
  Handle handles[2];
  for (int i = 0; i < 2; ++i) {
    check(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
    handles[i].set_stream(streams[i]);
  }
  (*operators[0])(handles[0], in0, true, out0);
  (*operators[1])(handles[1], in1, true, out1);
  for (auto stream : streams)
    check(cudaStreamSynchronize(stream));
  cudaGraph_t graphs[2];
  cudaGraphExec_t instances[2];
  for (int i = 0; i < 2; ++i) {
    check(cudaStreamBeginCapture(streams[i], cudaStreamCaptureModeThreadLocal));
    if (i == 0)
      (*operators[i])(handles[i], in0, true, out0);
    else
      (*operators[i])(handles[i], in1, true, out1);
    check(cudaStreamEndCapture(streams[i], &graphs[i]));
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(graphs[i], nullptr, &nodes));
    require(nodes == 1,
            "metadata readiness added a node to captured execution");
    check(cudaGraphInstantiateWithFlags(&instances[i], graphs[i], 0));
  }
  std::array<std::array<float, 6>, 2> values{}, expected{};
  for (int i = 0; i < 2; ++i) {
    for (int element = 0; element < 6; ++element)
      values[i][element] = float(1 + i * 10 + element);
    for (int row = 0; row < 2; ++row)
      for (int column = 0; column < 3; ++column)
        expected[i][row * out_strides[0] + column * out_strides[1]] =
            values[i][row * in_strides[0] + column * in_strides[1]];
    check(cudaMemcpyAsync(x[i], values[i].data(), sizeof(values[i]),
                          cudaMemcpyHostToDevice, streams[i]));
    check(cudaGraphLaunch(instances[i], streams[i]));
  }
  for (int i = 0; i < 2; ++i) {
    check(cudaStreamSynchronize(streams[i]));
    std::array<float, 6> result{};
    check(cudaMemcpy(result.data(), y[i], sizeof(result),
                     cudaMemcpyDeviceToHost));
    require(result == expected[i], "concurrent Graph descriptor reuse failed");
  }
  check(cudaGraphExecDestroy(instances[0]));
  check(cudaGraphDestroy(graphs[0]));
  operators[0].reset();
  check(cudaFree(x[0]));
  check(cudaFree(y[0]));
  for (int replay = 0; replay < 10; ++replay) {
    std::array<float, 6> values{}, expected{}, result{};
    for (int i = 0; i < 6; ++i)
      values[i] = float(replay * 10 + i);
    for (int row = 0; row < 2; ++row)
      for (int column = 0; column < 3; ++column)
        expected[row * out_strides[0] + column * out_strides[1]] =
            values[row * in_strides[0] + column * in_strides[1]];
    check(cudaMemcpyAsync(x[1], values.data(), sizeof(values),
                          cudaMemcpyHostToDevice, streams[1]));
    check(cudaGraphLaunch(instances[1], streams[1]));
    check(cudaStreamSynchronize(streams[1]));
    check(cudaMemcpy(result.data(), y[1], sizeof(result),
                     cudaMemcpyDeviceToHost));
    require(result == expected,
            "remaining Graph used freed or incorrect metadata");
  }
  check(cudaGraphExecDestroy(instances[1]));
  check(cudaGraphDestroy(graphs[1]));
  operators[1].reset();
  for (auto stream : streams)
    check(cudaStreamDestroy(stream));
  check(cudaFree(x[1]));
  check(cudaFree(y[1]));
}
int main() {
  try {
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
    descriptor_ownership();
    publication_readiness();
    public_graphs(false);
    public_graphs(true);
    std::cout << "PASS Copy descriptor contexts/devices/ownership/failures and "
                 "nonblocking publication, concurrent Graphs and 20 "
                 "surviving-Graph replays\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL shared Copy metadata: " << e.what() << '\n';
    return 1;
  }
}

#include "native/cuda/hygon/ops/gemm/cublas.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
constexpr auto device_type = Device::Type::kHygon;
using Backend = Blas<device_type>;
using Types = BlasUtils<device_type>;

void check_cuda(cudaError_t status, const char *action) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}

void check_blas(cublasStatus_t status, const char *action) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(action) + ": status " +
                             std::to_string(static_cast<int>(status)));
}

void check_mapping() {
  if (Types::GetDataType(DataType::kFloat16) != CUDA_R_16F ||
      Types::GetDataType(DataType::kBFloat16) != CUDA_R_16BF ||
      Types::GetDataType(DataType::kFloat32) != CUDA_R_32F ||
      Types::GetDataType(DataType::kFloat64) != CUDA_R_32F)
    throw std::runtime_error("frozen Hygon BLAS storage mapping differs");
  for (const auto dtype : {DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32}) {
    if (Types::GetComputeType(dtype) != CUBLAS_COMPUTE_32F)
      throw std::runtime_error("frozen Hygon BLAS compute mapping differs");
  }
  std::cout << "MAPPING fp16=CUDA_R_16F bf16=CUDA_R_16BF fp32=CUDA_R_32F "
            << "fp64_aliases_fp32_storage=yes compute=CUBLAS_COMPUTE_32F\n";
}

class FrozenGemm : public Operator<Gemm, device_type> {
  using Native = Operator<Gemm, device_type>;

public:
  using Native::Native;
  Backend::BlasHandle observe() const { return this->GetHandle(); }
};

Backend::BlasHandle frozen_handle(int index) {
  check_cuda(Backend::SetDevice(index), "select device for frozen handle");
  const Tensor matrix(nullptr, {1, 1}, DataType::kFloat32, Device(device_type, index));
  return FrozenGemm(matrix, matrix, matrix).observe();
}

struct DeviceLane {
  explicit DeviceLane(int index) : index(index) {
    check_cuda(Backend::SetDevice(index), "select owner for resource creation");
    check_cuda(cudaStreamCreateWithFlags(&submit, cudaStreamNonBlocking), "create submit stream");
    check_cuda(cudaStreamCreateWithFlags(&readback, cudaStreamNonBlocking), "create readback stream");
    check_cuda(cudaEventCreateWithFlags(&produced, cudaEventDisableTiming), "create producer event");
    check_cuda(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming), "create completion event");
    check_blas(Backend::BlasCreate(&handle), "create BLAS handle on owning device");
  }

  void require_current() const {
    int current = -1;
    check_cuda(Backend::GetDevice(&current), "query current device");
    if (current != index)
      throw std::invalid_argument("BLAS handle device differs from current device");
  }

  void close() const {
    require_current();
    // Call after all completion events. The diagnostic uses no destructor for
    // the usable handle, since vendor destruction can have synchronization costs.
    check_blas(Backend::BlasDestroy(handle), "release BLAS handle on owning device");
    check_cuda(cudaEventDestroy(copied), "release completion event");
    check_cuda(cudaEventDestroy(produced), "release producer event");
    check_cuda(cudaStreamDestroy(readback), "release readback stream");
    check_cuda(cudaStreamDestroy(submit), "release submit stream");
  }

  int index;
  Backend::BlasHandle handle{};
  cudaStream_t submit{}, readback{};
  cudaEvent_t produced{}, copied{};
};

template <class Storage>
void check_gemm(const DeviceLane &lane, DataType dtype, const char *name,
                std::array<Storage, 2> left, Storage right,
                std::array<Storage, 2> expected) {
  lane.require_current();
  constexpr int width = 64, batches = 2;
  constexpr int matrix_size = width * width;
  constexpr std::size_t count = batches * matrix_size;
  constexpr std::size_t bytes = count * sizeof(Storage);
  std::array<void *, 3> host{}, device{};
  for (std::size_t i = 0; i < host.size(); ++i) {
    check_cuda(cudaMallocHost(&host[i], bytes), "allocate pinned fixture storage");
    check_cuda(Backend::Malloc(&device[i], bytes), "allocate fixture on owning device");
  }
  auto *a = static_cast<Storage *>(host[0]);
  auto *b = static_cast<Storage *>(host[1]);
  auto *y = static_cast<Storage *>(host[2]);
  for (int batch = 0; batch < batches; ++batch)
    std::fill_n(a + batch * matrix_size, matrix_size, left[batch]);
  std::fill_n(b, count, right);
  std::fill_n(y, count, Storage{0});
  for (std::size_t i = 0; i < host.size(); ++i)
    check_cuda(Backend::MemcpyAsync(device[i], host[i], bytes,
                                   Backend::kMemcpyHostToDevice, lane.submit),
               "queue initial data on the BLAS stream");

  check_blas(Backend::BlasSetStream(lane.handle, lane.submit), "bind explicit BLAS stream");
  cudaStream_t observed{};
  check_blas(cublasGetStream(lane.handle, &observed), "query BLAS stream");
  if (observed != lane.submit)
    throw std::runtime_error("BLAS handle did not retain the explicit stream");
  constexpr float alpha = 1.f, beta = 0.f;
  const auto storage = Types::GetDataType(dtype);
  check_blas(Backend::BlasGemmStridedBatchedEx(
                 lane.handle, Backend::BLAS_OP_N, Backend::BLAS_OP_N,
                 width, width, width, &alpha, device[0], storage, width, matrix_size,
                 device[1], storage, width, matrix_size, &beta, device[2],
                 storage, width, matrix_size, batches, Types::GetComputeType(dtype),
                 Backend::BLAS_GEMM_DEFAULT),
             "queue frozen Hygon GEMM recipe");
  check_cuda(cudaEventRecord(lane.produced, lane.submit), "record GEMM completion");
  check_cuda(cudaStreamWaitEvent(lane.readback, lane.produced, 0), "order readback after GEMM");
  check_cuda(Backend::MemcpyAsync(host[2], device[2], bytes,
                                 Backend::kMemcpyDeviceToHost, lane.readback),
             "queue readback on the second stream");
  check_cuda(cudaEventRecord(lane.copied, lane.readback), "record readback completion");
  check_cuda(cudaEventSynchronize(lane.copied), "wait for the two-stream result");

  bool matches = true;
  for (int batch = 0; batch < batches; ++batch) {
    const auto *start = y + batch * matrix_size;
    matches = matches && std::all_of(start, start + matrix_size, [&](Storage value) {
      return value == expected[batch];
    });
  }
  const auto first = y[0], second = y[matrix_size];
  for (std::size_t i = 0; i < host.size(); ++i) {
    check_cuda(Backend::Free(device[i]), "release device fixture");
    check_cuda(cudaFreeHost(host[i]), "release pinned fixture");
  }
  if (!matches) {
    std::cerr << "FAIL device=" << lane.index << " dtype=" << name
              << " first=" << first << " expected_first=" << expected[0]
              << " second=" << second << " expected_second=" << expected[1] << '\n';
    throw std::runtime_error(std::string(name) + " differs from exact expected results");
  }
  std::cout << "PASS device=" << lane.index << " dtype=" << name
            << " first=" << first << " second=" << second
            << " values=" << count << " two_nondefault_streams=yes\n";
}

void check_device(const DeviceLane &lane) {
  // 2^-12 is representable in FP32 but drops when 1 is rounded to TF32.
  check_gemm(lane, DataType::kFloat32, "fp32", std::array{1.f + 0x1p-12f, -2.f - 0x1p-11f},
             1.f, std::array{64.f + 0x1p-6f, -128.f - 0x1p-5f});
  check_gemm<std::uint16_t>(lane, DataType::kFloat16, "fp16_bits",
                           {0x3c00, 0xc000}, 0x3c00, {0x5400, 0xd800});
  check_gemm<std::uint16_t>(lane, DataType::kBFloat16, "bf16_bits",
                           {0x3f80, 0xc000}, 0x3f80, {0x4280, 0xc300});
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--mapping-only") {
      check_mapping();
      return 0;
    }
    if (argc != 3)
      throw std::invalid_argument("usage: hygon_gemm_dtk_probe FIRST_DEVICE SECOND_DEVICE | --mapping-only");
    const int first = std::stoi(argv[1]), second = std::stoi(argv[2]);
    if (first < 0 || second < 0 || first == second)
      throw std::invalid_argument("provide two distinct visible device indices");
    check_mapping();
    const auto old_first = frozen_handle(first);
    const auto old_second = frozen_handle(second);
    const auto old_returned = frozen_handle(first);
    if (old_first != old_second || old_first != old_returned)
      throw std::runtime_error("frozen thread-local handle behavior changed");
    std::cout << "FROZEN_HANDLE same_across_device_switch=yes foreign_execution=not_attempted\n";

    const DeviceLane a(first), b(second);
    if (a.handle == b.handle)
      throw std::runtime_error("live resource lanes did not get distinct handles");
    bool rejected = false;
    try {
      a.require_current();
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    if (!rejected)
      throw std::runtime_error("wrong current device was not rejected");
    check_device(b);
    check_cuda(Backend::SetDevice(first), "reselect the first handle owner");
    check_device(a);
    a.close();
    check_cuda(Backend::SetDevice(second), "reselect the second handle owner");
    check_device(b);
    b.close();
    std::cout << "PASS independent_handles=yes wrong_current_rejected_before_submit=yes\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

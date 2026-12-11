#pragma once
#include <infini/ops/testing/nvidia_unary_suite.h>
#include <infini/ops/testing/tensor_case_data.h>
#include <infini/ops/testing/tensor_case_values.h>

#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace infini::ops::testing {
// Test submissions are completed before this lease releases CUDA storage.
// Timed and graph-owned callers supply their own stream-ordered services.
inline void provide_nvidia_test_workspace(Context &context) {
  context.acquire_workspace = [](std::size_t bytes) {
    void *data = nullptr;
    nvidia_suite::check(cudaMalloc(&data, bytes));
    return WorkspaceLease{std::shared_ptr<void>(data, [](void *pointer) {
      if (cudaFree(pointer) != cudaSuccess)
        std::terminate();
    }), bytes};
  };
}
using TensorCaseStorage = BasicTensorCaseStorage<__half, __nv_bfloat16>;

inline TensorCaseStorage tensor_case_storage(const TensorCase &entry) {
  return make_tensor_case_storage(entry, [](float value) { return __half(value); },
                                  [](float value) { return __nv_bfloat16(value); });
}

// Each compatibility runtime compiles and links this runner against its own
// toolkit. The SDK device type is supplied by the consuming test.
template <class Invoke>
void run_cuda_style_tensor_cases(const TensorCases &cases, Device device,
                                 Invoke invoke) {
  nvidia_suite::check(cudaSetDevice(device.index()));
  using Allocation = decltype(nvidia_suite::buffer(std::vector<float>{}));
  std::vector<Allocation> allocations;
  std::vector<std::optional<Tensor>> tensors;
  std::vector<TensorCaseStorage> storage;
  allocations.reserve(cases.size());
  tensors.reserve(cases.size());
  storage.reserve(cases.size());
  for (const auto &entry : cases) {
    if (!entry.present) {
      allocations.emplace_back(nullptr, cudaFree);
      tensors.emplace_back(std::nullopt);
      continue;
    }
    storage.push_back(tensor_case_storage(entry));
    void *data = nullptr;
    if (entry.host) {
      allocations.emplace_back(nullptr, cudaFree);
      data = std::visit([](auto &values) -> void * { return values.data(); }, storage.back());
    } else {
      allocations.push_back(std::visit([](const auto &values) {
        return nvidia_suite::buffer(values);
      }, storage.back()));
      data = allocations.back().get();
    }
    tensors.emplace_back(std::in_place, data, entry.shape, entry.dtype,
                         entry.host ? Device(Device::Type::kCpu) : device,
                         suite_strides(entry.shape, entry.strides));
  }
  invoke(tensors);
  nvidia_suite::check(cudaStreamSynchronize(nullptr));
  for (std::size_t i = 0, j = 0; i < cases.size(); ++i) {
    if (!cases[i].present)
      continue;
    std::visit([&](auto &actual) {
      const auto &entry = cases[i];
      if (!entry.host)
        nvidia_suite::download(allocations[i].get(), actual);
      check_tensor_case(entry, actual, [](auto value) { return static_cast<float>(value); });
    }, storage[j++]);
  }
}

template <class Invoke>
void run_nvidia_tensor_cases(const TensorCases &cases, Invoke invoke) {
  run_cuda_style_tensor_cases(cases, Device(Device::Type::kNvidia, 0), invoke);
}

template <class Attribute, class Invoke>
void run_nvidia_tensor_cases(const TensorCases &cases, Attribute attr, Invoke invoke) {
  run_nvidia_tensor_cases(cases, [&](const auto &tensors) { invoke(tensors, attr); });
}
} // namespace infini::ops::testing

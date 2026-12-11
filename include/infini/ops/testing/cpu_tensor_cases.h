#pragma once

#include <infini/ops/testing/binary_suite.h>
#include <infini/ops/testing/tensor_case_data.h>
#include <infini/ops/testing/tensor_case_values.h>
#include <infini/rt/cpu/data_type_.h>

namespace infini::ops::testing {
template <class Invoke>
void run_cpu_tensor_cases(const TensorCases &cases, Invoke invoke) {
  using Half = infini::rt::Float16;
  using BFloat = infini::rt::BFloat16;
  const Device device(Device::Type::kCpu);
  std::vector<BasicTensorCaseStorage<Half, BFloat>> storage;
  std::vector<std::optional<Tensor>> tensors;
  storage.reserve(cases.size());
  tensors.reserve(cases.size());
  for (const auto &entry : cases) {
    if (!entry.present) {
      tensors.emplace_back(std::nullopt);
      continue;
    }
    storage.push_back(make_tensor_case_storage(entry, &Half::FromFloat, &BFloat::FromFloat));
    auto *data = std::visit([](auto &values) -> void * { return values.data(); }, storage.back());
    tensors.emplace_back(std::in_place, data, entry.shape, entry.dtype, device,
                         suite_strides(entry.shape, entry.strides));
  }
  invoke(tensors);
  for (std::size_t i = 0, j = 0; i < cases.size(); ++i) {
    if (!cases[i].present)
      continue;
    std::visit([&](const auto &actual) {
      check_tensor_case(cases[i], actual, [](auto value) -> float {
        using T = decltype(value);
        if constexpr (std::is_same_v<T, Half> || std::is_same_v<T, BFloat>)
          return value.ToFloat();
        else
          return static_cast<float>(value);
      });
    }, storage[j++]);
  }
}

template <class Attribute, class Invoke>
void run_cpu_tensor_cases(const TensorCases &cases, Attribute attr, Invoke invoke) {
  run_cpu_tensor_cases(cases, [&](const auto &tensors) { invoke(tensors, attr); });
}
} // namespace infini::ops::testing

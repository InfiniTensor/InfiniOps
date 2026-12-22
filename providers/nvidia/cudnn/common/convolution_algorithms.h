#pragma once

#include <cudnn.h>

#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <tuple>

namespace infini::ops::nvidia::cudnn {

// Descriptor-only heuristic results, owned by one retained primary context and
// worker. Never stores a stream, descriptor, binding, Plan, or device allocation.
struct ForwardAlgorithmKey {
  std::array<int, 4> input, weight, output;
  std::array<int, 2> padding, stride, dilation;
  std::array<cudnnDataType_t, 3> types;
  cudnnTensorFormat_t layout;
  cudnnConvolutionMode_t mode;
  cudnnMathType_t math;
  cudnnDeterminism_t determinism;
  int groups, device, policy;
  bool bias;
  std::size_t workspace_limit, cudnn_version;

 private:
  auto fields() const {
    return std::tie(input, weight, output, padding, stride, dilation, types,
                    layout, mode, math, determinism, groups, device, policy,
                    bias, workspace_limit, cudnn_version);
  }

 public:
  bool operator<(const ForwardAlgorithmKey &other) const {
    return fields() < other.fields();
  }
};

struct ForwardAlgorithm {
  cudnnConvolutionFwdAlgo_t algorithm;
  std::size_t workspace_bytes;
};

class ForwardAlgorithms {
 public:
  std::optional<ForwardAlgorithm> find(const ForwardAlgorithmKey &key) const {
    const auto found = entries_.find(key);
    if (found == entries_.end()) return std::nullopt;
    return found->second;
  }

  void insert(const ForwardAlgorithmKey &key, ForwardAlgorithm choice) {
    // Clearing at the bound keeps only host values and avoids an additional
    // eviction/lifetime protocol. A miss merely repeats the normal heuristic.
    if (entries_.size() >= capacity) entries_.clear();
    entries_.insert_or_assign(key, choice);
  }

  static constexpr std::size_t capacity = 128;

 private:
  std::map<ForwardAlgorithmKey, ForwardAlgorithm> entries_;
};
} // namespace infini::ops::nvidia::cudnn

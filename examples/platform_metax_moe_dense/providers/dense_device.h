#pragma once
#include <cstddef>
#include <cstdint>

namespace infini::ops::maca_moe {
struct Problem {
  int tokens, width, intermediate, experts, topk, pairs;
  int block, capacity, matrix_rows, batches, storage_rows;
};

struct Routes {
  const std::int32_t *sorted;
  const std::int32_t *expert_for_block;
  const std::int32_t *padded_total;
  std::int32_t *row_for_pair;
};

inline __device__ std::size_t index() {
  return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

inline __device__ std::size_t step() {
  return static_cast<std::size_t>(gridDim.x) * blockDim.x;
}

inline __device__ int expert_for_row(Problem problem, Routes routes, int sorted_row) {
  if (sorted_row < 0 || sorted_row >= problem.capacity || sorted_row >= *routes.padded_total)
    return -1;
  const auto expert = routes.expert_for_block[sorted_row / problem.block];
  return expert >= 0 && expert < problem.experts ? expert : -1;
}

inline __device__ int sorted_row(Problem problem, Routes routes, int row) {
  return problem.matrix_rows == 1 ? routes.row_for_pair[row] : row;
}

__global__ void invert_routes(Problem problem, Routes routes) {
  for (auto i = index(); i < static_cast<std::size_t>(problem.capacity); i += step()) {
    if (expert_for_row(problem, routes, static_cast<int>(i)) < 0)
      continue;
    const auto pair = routes.sorted[i];
    if (pair >= 0 && pair < problem.pairs)
      routes.row_for_pair[pair] = static_cast<std::int32_t>(i);
  }
}

template <class T>
__global__ void gather_input(Problem problem, Routes routes, const T *hidden, T *packed) {
  const auto count = static_cast<std::size_t>(problem.storage_rows) * problem.width;
  for (auto i = index(); i < count; i += step()) {
    const auto row = static_cast<int>(i / problem.width);
    const auto col = i % problem.width;
    const auto pair = expert_for_row(problem, routes, row) < 0 ? -1 : routes.sorted[row];
    packed[i] = pair >= 0 && pair < problem.pairs
        ? hidden[static_cast<std::size_t>(pair / problem.topk) * problem.width + col]
        : T(0.f);
  }
}

template <class T>
__global__ void make_tables(Problem problem, Routes routes, const T *input, const T *weights,
                            T *output, const void **a, const void **b, void **c,
                            int width_in, int width_out, bool use_token_input) {
  for (auto batch = index(); batch < static_cast<std::size_t>(problem.batches); batch += step()) {
    const auto row = batch * problem.matrix_rows;
    const int expert = expert_for_row(problem, routes, sorted_row(problem, routes, static_cast<int>(row)));
    const auto weight_index = static_cast<std::size_t>(expert < 0 ? 0 : expert);
    a[batch] = weights + weight_index * width_in * width_out;
    b[batch] = input + (use_token_input ? batch / problem.topk : row) * width_in;
    c[batch] = output + row * width_out;
  }
}

template <class T>
__global__ void seed_bias(Problem problem, Routes routes, const T *bias, T *output, int cols) {
  const auto count = static_cast<std::size_t>(problem.storage_rows) * cols;
  for (auto i = index(); i < count; i += step()) {
    const auto row = static_cast<int>(i / cols);
    const int expert = expert_for_row(problem, routes, sorted_row(problem, routes, row));
    output[i] = expert < 0 ? T(0.f) : bias[static_cast<std::size_t>(expert) * cols + i % cols];
  }
}

template <class T>
__global__ void swiglu(Problem problem, const T *gate_up, T *activation) {
  const auto count = static_cast<std::size_t>(problem.storage_rows) * problem.intermediate;
  for (auto i = index(); i < count; i += step()) {
    const auto gate_index = i + (i / problem.intermediate) * problem.intermediate;
    const float gate = float(gate_up[gate_index]);
    const float up = float(gate_up[gate_index + problem.intermediate]);
    activation[i] = T((gate / (1.f + expf(-gate))) * up);
  }
}

template <class T>
__global__ void reduce_routes(Problem problem, Routes routes, const T *projected,
                              const float *route_weight, T *out) {
  const auto count = static_cast<std::size_t>(problem.tokens) * problem.width;
  for (auto i = index(); i < count; i += step()) {
    const auto token = i / problem.width;
    const auto col = i % problem.width;
    float sum = 0.f;
    for (int k = 0; k < problem.topk; ++k) {
      const auto pair = token * problem.topk + k;
      const int mapped = routes.row_for_pair[pair];
      if (mapped >= 0) {
        const auto row = problem.matrix_rows == 1 ? pair : static_cast<std::size_t>(mapped);
        sum += float(projected[row * problem.width + col]) * route_weight[pair];
      }
    }
    out[i] = T(sum);
  }
}
} // namespace infini::ops::maca_moe

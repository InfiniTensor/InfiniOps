// Adapted from InfiniOps 4d32ac4, src/native/cuda/ops/ple_paged_depthwise_conv1d/kernel.cuh.
#pragma once

namespace infini::ops::nvidia::ple_paged_depthwise_conv1d {

// One thread owns a (request, channel) pair and walks the whole sequence.
// The new state is written after all outputs, reading only state entries
// above the one being written, so init == final (in place) is well defined.
template <typename T, typename Index, int kBlockSize>
__global__ void PlePagedDepthwiseConv1dKernel(
    T* __restrict__ out, const T* __restrict__ input,
    const T* __restrict__ weight, T* state,
    const Index* __restrict__ init_indices,
    const Index* __restrict__ final_indices, int64_t sequence, int64_t channels,
    int64_t kernel, int64_t dilation, int64_t pool) {
  const int64_t request = static_cast<int64_t>(blockIdx.x);
  const int64_t channel =
      static_cast<int64_t>(blockIdx.y) * kBlockSize + threadIdx.x;
  if (channel >= channels) return;
  const int64_t state_len = (kernel - 1) * dilation;
  const int64_t read = static_cast<int64_t>(init_indices[request]);
  const int64_t write = static_cast<int64_t>(final_indices[request]);
  if (read < 0 || read >= pool || write < 0 || write >= pool) return;
  const T* state_in = state + (read * channels + channel) * state_len;
  T* state_out = state + (write * channels + channel) * state_len;
  const T* x = input + request * sequence * channels + channel;
  const T* w = weight + channel * kernel;
  for (int64_t t = 0; t < sequence; ++t) {
    float acc = 0.0f;
    // Causal cross-correlation over the window [state ++ input]: tap j reads
    // window position t + j * dilation, i.e. x(t - (kernel - 1 - j) *
    // dilation).
    for (int64_t j = 0; j < kernel; ++j) {
      const int64_t q = t + j * dilation;
      const float value =
          q >= state_len ? static_cast<float>(x[(q - state_len) * channels])
                         : static_cast<float>(state_in[q]);
      acc = __fadd_rn(acc, __fmul_rn(static_cast<float>(w[j]), value));
    }
    out[(request * sequence + t) * channels + channel] = static_cast<T>(acc);
  }
  for (int64_t i = 0; i < state_len; ++i) {
    const int64_t p = sequence - state_len + i;
    state_out[i] = p >= 0 ? x[p * channels] : state_in[state_len + p];
  }
}

} // namespace infini::ops::nvidia::ple_paged_depthwise_conv1d

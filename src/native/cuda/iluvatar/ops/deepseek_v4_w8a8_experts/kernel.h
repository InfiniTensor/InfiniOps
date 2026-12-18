#include "native/cuda/iluvatar/v4_quant.cuh"
#ifndef INFINI_OPS_ILUVATAR_DEEPSEEK_V4_W8A8_EXPERTS_H_
#define INFINI_OPS_ILUVATAR_DEEPSEEK_V4_W8A8_EXPERTS_H_

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "base/deepseek_v4_w8a8_experts.h"
#include "native/cuda/iluvatar/v4_quant.cuh"
#ifdef ILUVATAR_DSV4_CUINFER
#include "group.cuh"
#include "native/cuda/iluvatar/v4_dense.cuh"
#include "native/cuda/iluvatar/v4_split_k.cuh"
#endif

namespace infini::ops {
namespace deepseek_v4_w8a8_detail {

using iluvatar_dynamic_int8::kThreads;
using iluvatar_dynamic_int8::Quantize;
static_assert(kThreads == 128);
static __device__ float ScaledDot(int dot, float x, float w, bool) {
  return float(dot) * (x * w);
}
// A 32-channel group interleaves two signed 16-channel planes.
static __device__ __forceinline__ int SignedPlane(uint32_t w) {
  const uint32_t x = w & 0x0f0f0f0fu;
  return static_cast<int>(x | ((x & 0x08080808u) * 30u));
}

template <int K>
static __device__ __forceinline__ int Dot(const int8_t* x, const int8_t* w,
                                          size_t row, bool packed) {
  const int lane = threadIdx.x & 31;
  const auto* input = reinterpret_cast<const int*>(x);
  int sum = 0;
  if (packed) {
    const auto* bytes = reinterpret_cast<const uint32_t*>(w + row * (K / 2));
#pragma unroll 4
    for (int i = lane; i < K / 8; i += 32) {
      const uint32_t word = bytes[i];
      const int j = (i / 4) * 8 + i % 4;
      sum = __dp4a(SignedPlane(word), input[j], sum);
      sum = __dp4a(SignedPlane(word >> 4), input[j + 4], sum);
    }
    sum *= 18;
  } else {
    const auto* words = reinterpret_cast<const int*>(w + row * K);
#pragma unroll 2
    for (int i = lane; i < K / 4; i += 32)
      sum = __dp4a(words[i], input[i], sum);
  }
#pragma unroll
  for (int width = 16; width; width >>= 1)
    sum += __shfl_down_sync(0xffffffffu, sum, width, 32);
  return sum;
}

template <typename T>
static __device__ __forceinline__ void activate(
    const float* input_scale, const float* scale, float* activated,
    size_t index, size_t route, size_t top_k, size_t gate, size_t up,
    float limit, bool routed, size_t routes, int g, int u) {
  using Convert = Caster<Device::Type::kIluvatar>;
  const float token_scale = input_scale[route / top_k];
  const auto cast_gate = Convert::template Cast<T>(
      ScaledDot(g, token_scale, scale[gate], routed || routes / top_k > 16));
  const auto cast_up = Convert::template Cast<T>(
      ScaledDot(u, token_scale, scale[up], routed || routes / top_k > 16));
  float clipped_gate = fminf(Convert::template Cast<float>(cast_gate), limit);
  if (routed) clipped_gate = fmaxf(clipped_gate, -limit);
  const float clipped_up =
      fminf(fmaxf(Convert::template Cast<float>(cast_up), -limit), limit);
  float gate_activation = clipped_gate / (1.0f + expf(-clipped_gate));
  if (routed)
    gate_activation = Convert::template Cast<float>(
        Convert::template Cast<T>(gate_activation));
  const float value = gate_activation * clipped_up;
  activated[index] =
      Convert::template Cast<float>(Convert::template Cast<T>(value));
}

// Build padded four-route groups entirely on device. The route number is
// also its output address, so the order of atomic reservations is immaterial.
static __global__ void GroupRoutes(const int64_t* ids, int routes,
                                   int* sorted) {
  __shared__ int cursor[257];
  const int t = threadIdx.x;
  cursor[t] = 0;
  if (!t) cursor[256] = 0;
  __syncthreads();
  for (int i = t; i < routes; i += 256) {
    const int e = uint64_t(ids[i]) < 256 ? int(ids[i]) : 256;
    atomicAdd(cursor + e, 1);
  }
  __syncthreads();
  if (!t) {
    int pos = 0;
    for (int e = 0; e <= 256; ++e) {
      const int count = cursor[e];
      cursor[e] = pos;
      pos += (count + 3) & ~3;
    }
    sorted[0] = pos / 4;
  }
  __syncthreads();
  for (int i = t; i < routes + 3 * 257; i += 256) sorted[1 + i] = -1;
  __syncthreads();
  for (int i = t; i < routes; i += 256) {
    const int e = uint64_t(ids[i]) < 256 ? int(ids[i]) : 256;
    sorted[1 + atomicAdd(cursor + e, 1)] = i;
  }
}

template <class T>
__global__ void GroupedGate(const int8_t* x, const float* input_scale,
                            const int64_t* ids, const int8_t* w,
                            const float* scale, float* activated, int routes,
                            int top_k, float limit, const int* sorted) {
  const int lane = threadIdx.x & 31;
  for (int i = blockIdx.x * 4 + threadIdx.x / 32; i < sorted[0] * 256;
       i += gridDim.x * 4) {
    const int* group = sorted + 1 + (i / 256) * 4;
    const int col = i % 256;
    const int64_t expert = ids[group[0]];
    if (uint64_t(expert) >= 256) {
      if (!lane)
        for (int r = 0; r < 4; ++r)
          if (group[r] >= 0) activated[group[r] * 256 + col] = 0;
      continue;
    }
    const int gate = int(expert) * 512 + col, up = gate + 256;
    const auto* packed = reinterpret_cast<const uint32_t*>(w);
    int g[4] = {}, u[4] = {}, row[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) row[r] = max(0, group[r]) / top_k;
    for (int k = lane; k < 512; k += 32) {
      const uint32_t wg = packed[gate * 512 + k], wu = packed[up * 512 + k];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int* in = reinterpret_cast<const int*>(x) + row[r] * 1024 +
                        (k / 4) * 8 + k % 4;
        g[r] = __dp4a(SignedPlane(wg), in[0], g[r]);
        g[r] = __dp4a(SignedPlane(wg >> 4), in[4], g[r]);
        u[r] = __dp4a(SignedPlane(wu), in[0], u[r]);
        u[r] = __dp4a(SignedPlane(wu >> 4), in[4], u[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      for (int step = 16; step; step >>= 1) {
        g[r] += __shfl_down_sync(0xffffffffu, g[r], step, 32);
        u[r] += __shfl_down_sync(0xffffffffu, u[r], step, 32);
      }
      if (!lane && group[r] >= 0)
        activate<T>(input_scale, scale, activated, group[r] * 256 + col,
                    group[r], top_k, gate, up, limit, true, routes, 18 * g[r],
                    18 * u[r]);
    }
  }
}

template <typename T>
__global__ void GateUp(const int8_t* x, const float* input_scale,
                       const int64_t* indices, const int8_t* w,
                       const float* scale, float* activated, size_t routes,
                       size_t top_k, size_t experts, size_t hidden,
                       size_t inner, float limit, bool routed) {
  const unsigned lane = threadIdx.x & 31;
  for (size_t index = blockIdx.x * 4 + threadIdx.x / 32; index < routes * inner;
       index += gridDim.x * 4) {
    const size_t route = index / inner;
    const auto expert = indices[route];
    if (expert < 0 || static_cast<size_t>(expert) >= experts) {
      if (lane == 0) activated[index] = 0.0f;
      continue;
    }
    const size_t gate =
        static_cast<size_t>(expert) * (2 * inner) + index % inner;
    const size_t up = gate + inner;
    const auto* row = x + (route / top_k) * hidden;
    const int g = Dot<4096>(row, w, gate, routed);
    const int u = Dot<4096>(row, w, up, routed);
    if (lane == 0) {
      activate<T>(input_scale, scale, activated, index, route, top_k, gate, up,
                  limit, routed, routes, g, u);
    }
  }
}

template <typename T>
__global__ void Down(const int8_t* activated, const float* activation_scale,
                     const int64_t* indices, const float* weights,
                     const int8_t* w, const float* scale, T* out, size_t tokens,
                     size_t top_k, size_t experts, size_t hidden, size_t inner,
                     bool routed, float routed_scale, bool accumulate) {
  const unsigned lane = threadIdx.x & 31;
  for (size_t index = blockIdx.x * 4 + threadIdx.x / 32;
       index < tokens * hidden; index += gridDim.x * 4) {
    const size_t token = index / hidden;
    const size_t channel = index % hidden;
    float output = 0.0f;
    for (size_t k = 0; k < top_k; ++k) {
      const size_t route = token * top_k + k;
      const auto expert = indices[route];
      if (expert < 0 || static_cast<size_t>(expert) >= experts) continue;
      const size_t channel_idx = static_cast<size_t>(expert) * hidden + channel;
      const int dot =
          Dot<256>(activated + route * inner, w, channel_idx, routed);
      if (lane == 0) {
        using Convert = Caster<Device::Type::kIluvatar>;
        const float token_scale = activation_scale[route],
                    weight_scale = scale[channel_idx];
        if (routed) {
          const float weighted =
              ScaledDot(dot, token_scale, weight_scale, true) * weights[route];
          output += Convert::template Cast<float>(
              Convert::template Cast<T>(weighted));
        } else {
          output += ScaledDot(dot, token_scale, weight_scale, tokens > 16) *
                    weights[route];
        }
      }
    }
    if (lane == 0) {
      using Convert = Caster<Device::Type::kIluvatar>;
      const T local = Convert::template Cast<T>(output * routed_scale);
      out[index] = accumulate ? Convert::template Cast<T>(
                                    Convert::template Cast<float>(local) +
                                    Convert::template Cast<float>(out[index]))
                              : local;
    }
  }
}

}  // namespace deepseek_v4_w8a8_detail

template <>
class Operator<DeepseekV4W8a8Experts, Device::Type::kIluvatar>
    : public DeepseekV4W8a8Experts {
 public:
  static bool supports(const Config& config, const Tensor x,
                       const Tensor weights, const Tensor indices,
                       const Tensor gate_up, const Tensor gate_up_scale,
                       const Tensor down, const Tensor down_scale, double limit,
                       std::optional<double> routed_scale, Tensor out) {
    using Ep = DeepseekV4ExpertEpilogue;
    if (!supports(x, weights, indices, gate_up, gate_up_scale, down, down_scale,
                  limit, routed_scale, out))
      return false;
    if (auto* ep = dynamic_cast<const Ep*>(&config)) {
      if (ep->mode == Ep::UnitShared)
        return !routed_scale && weights.size(1) == 1 && down.size(0) == 1;
      return ep->mode == Ep::AddRouted && routed_scale && down.size(0) == 256;
    }
    return !config.requires_config_aware_provider();
  }

  static bool supports(const Tensor x, const Tensor weights,
                       const Tensor indices, const Tensor gate_up,
                       const Tensor gate_up_scale, const Tensor down,
                       const Tensor down_scale, double limit,
                       const std::optional<double> routed_scale,
                       const Tensor out) {
    if (x.device().type() != Device::Type::kIluvatar || x.ndim() != 2 ||
        weights.ndim() != 2 || gate_up.ndim() != 3 || down.ndim() != 3 ||
        out.shape() != x.shape() || out.dtype() != x.dtype() ||
        (x.dtype() != DataType::kBFloat16 && x.dtype() != DataType::kFloat32) ||
        weights.dtype() != DataType::kFloat32 ||
        indices.dtype() != DataType::kInt64 ||
        weights.shape() != indices.shape() || weights.size(0) != x.size(0) ||
        gate_up.dtype() != DataType::kInt8 || down.dtype() != DataType::kInt8 ||
        gate_up_scale.dtype() != DataType::kFloat32 ||
        down_scale.dtype() != DataType::kFloat32 || !std::isfinite(limit) ||
        limit <= 0.0 || limit > std::numeric_limits<float>::max() ||
        (routed_scale &&
         (!std::isfinite(*routed_scale) || *routed_scale <= 0.0 ||
          *routed_scale > std::numeric_limits<float>::max())))
      return false;

    bool down_nn = false, shared_nn = false;
#ifdef ILUVATAR_DSV4_CUINFER
    down_nn = routed_scale && down.shape() == Tensor::Shape{256, 256, 2048} &&
              x.size(0) <= 4096;
    shared_nn = !routed_scale &&
                gate_up.shape() == Tensor::Shape{1, 4096, 512} &&
                weights.size(1) == 1;
#endif
    const size_t div = routed_scale ? 2 : 1;
    const auto experts = down.size(0), hidden = x.size(1),
               inner = down_nn ? down.size(1) : down.size(2) * div;
    if (hidden != 4096 || inner != 256 || weights.size(1) > 6 ||
        x.size(0) > 65536 || x.dtype() != DataType::kBFloat16)
      return false;
    const auto size_limit = std::numeric_limits<size_t>::max();
    if (!experts || !hidden || !inner || !x.size(0) || !weights.size(1) ||
        hidden > 65536 || inner > 65536 ||
        x.size(0) > size_limit / (hidden + sizeof(float)) / 2 ||
        x.size(0) > size_limit / weights.size(1) /
                        (inner * (sizeof(float) + 1) + sizeof(float)) / 2 ||
        (!shared_nn &&
         gate_up.shape() != Tensor::Shape{experts, 2 * inner, hidden / div}) ||
        (!down_nn &&
         down.shape() != Tensor::Shape{experts, hidden, inner / div}) ||
        gate_up_scale.shape() != Tensor::Shape{experts, 2 * inner, 1} ||
        down_scale.shape() != Tensor::Shape{experts, hidden, 1})
      return false;
    for (const auto* t : {&x, &weights, &indices, &gate_up, &gate_up_scale,
                          &down, &down_scale, &out}) {
      if (t->device() != x.device() || !t->IsContiguous()) return false;
    }
    return true;
  }

  Operator(const Tensor x, const Tensor weights, const Tensor indices,
           const Tensor gate_up, const Tensor gate_up_scale, const Tensor down,
           const Tensor down_scale, double limit,
           const std::optional<double> routed_scale, Tensor out)
      : DeepseekV4W8a8Experts(x, weights, indices, gate_up, gate_up_scale, down,
                              down_scale, limit, routed_scale, out) {
    if (!supports(x, weights, indices, gate_up, gate_up_scale, down, down_scale,
                  limit, routed_scale, out))
      throw std::invalid_argument("Invalid Iluvatar V4 experts");
#ifdef ILUVATAR_DSV4_CUINFER
    if (!routed_scale && down.size(0) == 1 && weights.size(1) == 1) {
      const size_t rows = x.size(0);
      meta_ = (rows * sizeof(float) + 255) / 256 * 256;
      const bool trans = gate_up.size(1) == 512;
      auto gate_bytes = split_.prepare(rows, 512, 4096, trans);
      if (!gate_bytes) gate_bytes = v4_dense::Bytes(rows, 512, 4096, trans);
      bytes_ = meta_ + rows * (4096 + 1024) +
               std::max(gate_bytes, v4_dense::Bytes(rows, 4096, 256));
      v4_dense::CheckStatus(cuinferCreate(&handle_));
      return;
    }
    if (routed_scale && down.size(0) == 256 && x.size(0) <= 4096) {
      down_.nn = down.size(1) == 256;
      const size_t routes = x.size(0) * weights.size(1);
      // Both projections share the int8 activation, scale and SDK scratch.
      meta_ = ((256 + 2 * routes) * sizeof(int) + 255) / 256 * 256;
      bytes_ = meta_ + routes * (4096 + 8192) +
               std::max(up_.bytes(routes), down_.bytes(routes));
      v4_grouped::Check(cuinferCreate(&handle_));
      return;
    }
#endif
    bytes_ = x.size(0) * (4096 + sizeof(float) +
                          weights.size(1) * (256 * 5 + sizeof(float)));
    if (routed_scale && down.size(0) == 256 && x.size(0) >= 256)
      bytes_ += sizeof(int) * (x.size(0) * weights.size(1) + 3 * 257 + 1);
  }
#ifdef ILUVATAR_DSV4_CUINFER
  ~Operator() override {
    if (handle_) cuinferDestroy(handle_);
  }
#endif
  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override { return bytes_; }
  void operator()(Tensor x, Tensor weights, Tensor indices, Tensor gate_up,
                  Tensor gate_up_scale, Tensor down, Tensor down_scale,
                  double limit, std::optional<double> routed_scale,
                  Tensor out) const override {
    using namespace deepseek_v4_w8a8_detail;
    if (!workspace_ || workspace_size_in_bytes_ < bytes_ ||
        !supports(x, weights, indices, gate_up, gate_up_scale, down, down_scale,
                  limit, routed_scale, out))
      throw std::invalid_argument("Invalid Iluvatar V4 execution");
    const auto* ep =
        dynamic_cast<const DeepseekV4ExpertEpilogue*>(config_ptr_.get());
    const bool accumulate =
        ep && ep->mode == DeepseekV4ExpertEpilogue::AddRouted;
    const auto rows = x.size(0), k = weights.size(1), routes = rows * k;
    const auto stream = static_cast<cudaStream_t>(stream_);
    auto* a = static_cast<int8_t*>(workspace_);
    auto* y = a + rows * 4096;
    auto* as = reinterpret_cast<float*>(y + routes * 256);
    auto* ys = as + rows;
    auto* tmp = ys + routes;
    using T = __nv_bfloat16;
    auto ids = static_cast<const int64_t*>(indices.data());
#ifdef ILUVATAR_DSV4_CUINFER
    if (handle_) {
      using namespace v4_grouped;
      if (!routed_scale) {
        auto* scales = static_cast<float*>(workspace_);
        auto* quant = static_cast<int8_t*>(workspace_) + meta_;
        auto* pair = reinterpret_cast<BF*>(quant + rows * 4096);
        auto* scratch = pair + rows * 512;
        if (!(reinterpret_cast<uintptr_t>(x.data()) % 16) &&
            !(reinterpret_cast<uintptr_t>(quant) % 8)) {
          iluvatar_dynamic_int8::QuantizeRow<4096, false>
              <<<rows, 512, 0, stream>>>(static_cast<const T*>(x.data()), quant,
                                         scales);
        } else {
          Quantize<T><<<rows, kThreads, 0, stream>>>(
              static_cast<const T*>(x.data()), quant, scales, rows, 4096);
        }
        if (split_)
          split_.run(stream, rows, 512, gate_up.data(), gate_up_scale.data(),
                     quant, scales, pair, scratch);
        else
          v4_dense::Run(handle_, stream, rows, 512, 4096, gate_up.data(),
                        gate_up_scale.data(), quant, scales, pair, scratch,
                        gate_up.size(1) == 512);
        Pack<false, true>
            <<<rows, 256, 0, stream>>>(pair, nullptr, 1, quant, scales, limit);
        v4_dense::Run(handle_, stream, rows, 4096, 256, down.data(),
                      down_scale.data(), quant, scales, out.data(), scratch);
        if (!ep)
          ApplyShared<<<rows * 16, 256, 0, stream>>>(
              static_cast<BF*>(out.data()), ids,
              static_cast<const float*>(weights.data()));
        if (cudaGetLastError() != cudaSuccess)
          throw std::runtime_error("CoreX shared expert launch failed");
        return;
      }
      auto* counts = static_cast<int*>(workspace_);
      auto* order = counts + 256;
      auto* scales = reinterpret_cast<float*>(order + routes);
      auto* packed = static_cast<int8_t*>(workspace_) + meta_;
      auto* matrix = reinterpret_cast<BF*>(packed + routes * 4096);
      auto* scratch = matrix + routes * 4096;
      Check(cuinferSetStream(handle_, stream));
      // Reuse the not-yet-written GEMM result as a temporary inverse
      // permutation. The stream consumes it before the gate projection.
      auto* inverse =
          k == 6 && rows >= 16 ? reinterpret_cast<int*>(matrix) : nullptr;
      v4_grouped::Sort<<<1, 256, 0, stream>>>(ids, counts, order, routes,
                                              inverse);
      // CoreX grouped tensor-core GEMM takes plain int8 activations
      // and host counts. Decode and captured graphs keep packed activation
      // layout and device counts; neither path synchronizes during capture.
      int histogram[256];
      const int* host_counts = nullptr;
      if (routes >= 4096) {
        cudaStreamCaptureStatus status{};
        if (cudaStreamIsCapturing(stream, &status) != cudaSuccess)
          throw std::runtime_error("Cannot query CoreX capture status");
        if (status == cudaStreamCaptureStatusNone) {
          if (cudaMemcpyAsync(histogram, counts, sizeof(histogram),
                              cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
              cudaStreamSynchronize(stream) != cudaSuccess)
            throw std::runtime_error("Cannot read CoreX expert counts");
          host_counts = histogram;
        }
      }
      const auto* input = static_cast<const BF*>(x.data());
      if (host_counts && inverse)
        ExpandGate<512>
            <<<rows, 512, 0, stream>>>(input, inverse, packed, scales);
      else if (host_counts)
        Pack<true, false, true><<<routes, 256, 0, stream>>>(
            input, order, k, packed, scales, limit);
      else if (inverse && rows >= 128)
        ExpandGate<256, false>
            <<<rows, 256, 0, stream>>>(input, inverse, packed, scales);
      else if (inverse)
        ExpandGate<512, false>
            <<<rows, 512, 0, stream>>>(input, inverse, packed, scales);
      else
        Pack<true><<<routes, 256, 0, stream>>>(input, order, k, packed, scales,
                                               limit);
      up_.run(handle_, stream, routes, gate_up.data(), gate_up_scale.data(),
              packed, scales, counts, nullptr, matrix, scratch, host_counts);
      if (host_counts)
        Pack<false, false, true><<<routes, 256, 0, stream>>>(
            matrix, order, k, packed, scales, limit);
      else
        Pack<false><<<routes, 256, 0, stream>>>(matrix, order, k, packed,
                                                scales, limit);
      down_.run(handle_, stream, routes, down.data(), down_scale.data(), packed,
                scales, counts, order, matrix, scratch, host_counts);
      if (k == 6 && rows >= 8 && !(reinterpret_cast<uintptr_t>(matrix) % 8) &&
          !(reinterpret_cast<uintptr_t>(out.data()) % 8)) {
        constexpr int threads = 256;
        const auto blocks = rows * (4096 / 4 / threads);
        const auto* coeff = static_cast<const float*>(weights.data());
        auto* dst = static_cast<BF*>(out.data());
        if (accumulate)
          SumVector<true, 4><<<blocks, threads, 0, stream>>>(
              matrix, ids, coeff, dst, *routed_scale);
        else
          SumVector<false, 4><<<blocks, threads, 0, stream>>>(
              matrix, ids, coeff, dst, *routed_scale);
      } else if (accumulate)
        v4_grouped::Sum<true><<<rows * 16, 256, 0, stream>>>(
            matrix, ids, static_cast<const float*>(weights.data()),
            static_cast<BF*>(out.data()), k, *routed_scale);
      else
        v4_grouped::Sum<false><<<rows * 16, 256, 0, stream>>>(
            matrix, ids, static_cast<const float*>(weights.data()),
            static_cast<BF*>(out.data()), k, *routed_scale);
      if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("CoreX W4A8 launch failed");
      return;
    }
#endif
    Quantize<T><<<rows, kThreads, 0, stream>>>(static_cast<const T*>(x.data()),
                                               a, as, rows, 4096);
    if (routed_scale && down.size(0) == 256 && rows >= 256) {
      auto* sorted = reinterpret_cast<int*>(tmp + routes * 256);
      GroupRoutes<<<1, 256, 0, stream>>>(ids, routes, sorted);
      GroupedGate<T>
          <<<std::min<size_t>(65535, (routes / 4 + 257) * 64), 128, 0,
             stream>>>(a, as, ids, static_cast<const int8_t*>(gate_up.data()),
                       static_cast<const float*>(gate_up_scale.data()), tmp,
                       routes, k, limit, sorted);
    } else
      GateUp<T><<<std::min<size_t>(65535, routes * 64), kThreads, 0, stream>>>(
          a, as, ids, static_cast<const int8_t*>(gate_up.data()),
          static_cast<const float*>(gate_up_scale.data()), tmp, routes, k,
          down.size(0), 4096, 256, limit, routed_scale.has_value());
    Quantize<float><<<routes, kThreads, 0, stream>>>(tmp, y, ys, routes, 256);
    Down<T><<<std::min<size_t>(65535, rows * 1024), kThreads, 0, stream>>>(
        y, ys, ids, static_cast<const float*>(weights.data()),
        static_cast<const int8_t*>(down.data()),
        static_cast<const float*>(down_scale.data()),
        static_cast<T*>(out.data()), rows, k, down.size(0), 4096, 256,
        routed_scale.has_value(), routed_scale.value_or(1.0), accumulate);
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("V4 experts launch failed");
  }

 private:
#ifdef ILUVATAR_DSV4_CUINFER
  v4_dense::SplitK split_;
  cuinferHandle_t handle_{};
  size_t meta_{};
  v4_grouped::Group up_{512, 4096}, down_{4096, 256};
#endif
  size_t bytes_;
};
}  // namespace infini::ops
#endif

#pragma once
#include "base/per_channel_quant_i8.h"
#include "native/cuda/hygon/dynamic_int8_quant.cuh"
#include "quant_half_inverse.cuh"
#include "quant_scale.cuh"
#include "quantize_fixed.cuh"

namespace infini::ops {

template <>
class Operator<PerChannelQuantI8, Device::Type::kHygon>
    : public PerChannelQuantI8 {
 public:
  using PerChannelQuantI8::PerChannelQuantI8;
  bool capture_safe() const override { return true; }
  static bool supports(Tensor x, Tensor packed, Tensor scale) {
    return x.device().type() == Device::Type::kHygon &&
           packed.device() == x.device() && scale.device() == x.device() &&
           x.ndim() == 2 && x.size(1) > 0 &&
           (x.dtype() == DataType::kBFloat16 ||
            x.dtype() == DataType::kFloat32 ||
            x.dtype() == DataType::kFloat16) &&
           packed.dtype() == DataType::kInt8 &&
           scale.dtype() == DataType::kFloat32 && packed.shape() == x.shape() &&
           scale.shape() == Tensor::Shape{x.size(0), 1} && x.IsContiguous() &&
           packed.IsContiguous() && scale.IsContiguous();
  }
  void operator()(Tensor x, Tensor packed, Tensor scale) const override {
    if (!supports(x, packed, scale))
      throw std::invalid_argument("Unsupported Hygon INT8 quantization");
    if (!x.size(0)) return;
    using namespace hygon_dynamic_int8;
    auto launch = [&](auto tag) {
      using T = decltype(tag);
      if constexpr (std::is_same_v<T, __half>) {
        if (x.size(0) <= 128 && (x.size(1) == 2048 || x.size(1) == 4096) &&
            (reinterpret_cast<uintptr_t>(x.data()) % 8) == 0 &&
            (reinterpret_cast<uintptr_t>(packed.data()) % 4) == 0) {
          const unsigned rows = static_cast<unsigned>(x.size(0));
          if (x.size(1) == 2048)
            QuantizeHalfRefine<T, 2048, 256>
                <<<rows, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
                    static_cast<const T*>(x.data()),
                    static_cast<int8_t*>(packed.data()),
                    static_cast<float*>(scale.data()), rows);
          else
            QuantizeHalfRefine<T, 4096, 256>
                <<<rows, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
                    static_cast<const T*>(x.data()),
                    static_cast<int8_t*>(packed.data()),
                    static_cast<float*>(scale.data()), rows);
          return;
        }
      }

      // A single wave owns an aligned small K512 row, avoiding inter-wave
      // shared-memory synchronization. Preserve generic alignment fallbacks.
      if constexpr (sizeof(T) == 2) {
        if (x.size(1) == 512 && x.size(0) <= 32 &&
            reinterpret_cast<uintptr_t>(x.data()) % (4 * sizeof(T)) == 0 &&
            reinterpret_cast<uintptr_t>(packed.data()) % 4 == 0) {
          QuantizePackedReplay<T, 512, 64>
              <<<static_cast<unsigned>(x.size(0)), 64, 0,
                 static_cast<cudaStream_t>(stream_)>>>(
                  static_cast<const T*>(x.data()),
                  static_cast<int8_t*>(packed.data()),
                  static_cast<float*>(scale.data()), x.size(0));
          return;
        }
      }
      // K512 single-token quantization retains four values per thread.
      // Two wave64 reductions replace the generic shared-memory tree.
      if ((x.size(0) == 1 ||
           (x.dtype() == DataType::kFloat16 && x.size(0) <= 32)) &&
          x.size(1) == 512) {
        QuantizeFixed<T, 512, 128><<<static_cast<unsigned>(x.size(0)), 128, 0,
                                     static_cast<cudaStream_t>(stream_)>>>(
            static_cast<const T*>(x.data()),
            static_cast<int8_t*>(packed.data()),
            static_cast<float*>(scale.data()), x.size(0));
        return;
      }
      if (x.size(0) <= 65535 && x.size(1) == 8192 &&
          (reinterpret_cast<uintptr_t>(x.data()) % (4 * sizeof(T))) == 0 &&
          (reinterpret_cast<uintptr_t>(packed.data()) % 4) == 0 &&
          x.dtype() == DataType::kBFloat16) {
        QuantizePackedReplay<T, 8192, 512>
            <<<unsigned(x.size(0)), 512, 0,
               static_cast<cudaStream_t>(stream_)>>>(
                static_cast<const T*>(x.data()),
                static_cast<int8_t*>(packed.data()),
                static_cast<float*>(scale.data()), x.size(0));
        return;
      }
      // Single-row blocks retain values and use packed output. Oversized grids
      // and unaligned views keep the generic/fixed-width contract below.
      if (x.size(0) <= 65535 &&
          (reinterpret_cast<uintptr_t>(x.data()) % (4 * sizeof(T))) == 0 &&
          (reinterpret_cast<uintptr_t>(packed.data()) % 4) == 0 &&
          (x.size(1) == 2048 || x.size(1) == 4096)) {
        const unsigned rows = static_cast<unsigned>(x.size(0));
        if (x.size(1) == 2048)
          QuantizePackedReplay<T, 2048, 256>
              <<<rows, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
                  static_cast<const T*>(x.data()),
                  static_cast<int8_t*>(packed.data()),
                  static_cast<float*>(scale.data()), x.size(0));
        else
          QuantizePackedReplay<T, 4096, 256>
              <<<rows, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
                  static_cast<const T*>(x.data()),
                  static_cast<int8_t*>(packed.data()),
                  static_cast<float*>(scale.data()), x.size(0));
        return;
      }
      // Retain the entire model-width row instead of reading it twice in the
      // generic runtime-width reduction. Reuse the existing rounding contract.
      if (x.size(1) == 2048) {
        QuantizeFixed<T, 2048>
            <<<static_cast<unsigned>(std::min<size_t>(x.size(0), 65535)), 256,
               0, static_cast<cudaStream_t>(stream_)>>>(
                static_cast<const T*>(x.data()),
                static_cast<int8_t*>(packed.data()),
                static_cast<float*>(scale.data()), x.size(0));
        return;
      }
      if (x.dtype() == DataType::kFloat32 && x.size(1) == 4096) {
        QuantizeFixed<T, 4096>
            <<<static_cast<unsigned>(std::min<size_t>(x.size(0), 65535)), 256,
               0, static_cast<cudaStream_t>(stream_)>>>(
                static_cast<const T*>(x.data()),
                static_cast<int8_t*>(packed.data()),
                static_cast<float*>(scale.data()), x.size(0));
        return;
      }
      if constexpr (sizeof(T) == 2) {
        const unsigned blocks =
            static_cast<unsigned>(std::min<size_t>(x.size(0), 65535));
        if (x.size(1) == 1024) {
          QuantizeFixed<T, 1024>
              <<<blocks, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
                  static_cast<const T*>(x.data()),
                  static_cast<int8_t*>(packed.data()),
                  static_cast<float*>(scale.data()), x.size(0));
          return;
        }
        if (x.size(1) == 4096) {
          QuantizeFixed<T, 4096>
              <<<blocks, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
                  static_cast<const T*>(x.data()),
                  static_cast<int8_t*>(packed.data()),
                  static_cast<float*>(scale.data()), x.size(0));
          return;
        }
      }
      Quantize<T, true>
          <<<static_cast<unsigned>(std::min<size_t>(x.size(0), 65535)),
             kThreads, 0, static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const T*>(x.data()),
              static_cast<int8_t*>(packed.data()),
              static_cast<float*>(scale.data()), x.size(0), x.size(1));
    };
    if (x.dtype() == DataType::kFloat32)
      launch(float{});
    else if (x.dtype() == DataType::kFloat16)
      launch(__half{});
    else
      launch(__nv_bfloat16{});
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Hygon INT8 quantization launch failed");
  }
};

}  // namespace infini::ops

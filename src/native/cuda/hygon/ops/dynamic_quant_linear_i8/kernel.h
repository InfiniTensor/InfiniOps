#pragma once
#include "base/dynamic_quant_linear_i8.h"
#include "fused_multirow.cuh"
#include "fused_single_row.cuh"

namespace infini::ops {
template <>
class Operator<DynamicQuantLinearI8, Device::Type::kHygon>
    : public DynamicQuantLinearI8 {
 public:
  using DynamicQuantLinearI8::DynamicQuantLinearI8;
  bool capture_safe() const override { return true; }
  static bool supports(Tensor x, Tensor w, Tensor ws, Tensor y) {
    if (x.device().type() != Device::Type::kHygon || w.device() != x.device() ||
        ws.device() != x.device() || y.device() != x.device() ||
        x.ndim() != 2 || w.ndim() != 2 ||
        !(x.size(0) == 1 || x.size(0) == 16) || x.size(1) != 512 ||
        w.size(1) != 512 || w.size(0) == 0 || w.size(0) > 512 ||
        y.shape() != Tensor::Shape{x.size(0), w.size(0)} ||
        ws.shape() != Tensor::Shape{w.size(0), 1} ||
        w.dtype() != DataType::kInt8 || ws.dtype() != DataType::kFloat32 ||
        y.dtype() != x.dtype() ||
        !(x.dtype() == DataType::kFloat16 ||
          x.dtype() == DataType::kBFloat16) ||
        !x.IsContiguous() || !w.IsContiguous() || !ws.IsContiguous() ||
        !y.IsContiguous())
      return false;
    if (reinterpret_cast<uintptr_t>(x.data()) % 8 ||
        reinterpret_cast<uintptr_t>(w.data()) % (x.size(0) == 16 ? 8 : 4) ||
        reinterpret_cast<uintptr_t>(ws.data()) % 4 ||
        reinterpret_cast<uintptr_t>(y.data()) % 2)
      return false;
    const auto dst = reinterpret_cast<uintptr_t>(y.data());
    const size_t bytes = x.size(0) * w.size(0) * 2;
    auto overlaps = [dst, bytes](Tensor t, size_t count) {
      const auto p = reinterpret_cast<uintptr_t>(t.data());
      return p <= dst ? dst - p < count : p - dst < bytes;
    };
    return !overlaps(x, x.size(0) * 1024) && !overlaps(w, w.size(0) * 512) &&
           !overlaps(ws, w.size(0) * 4);
  }
  void operator()(const Tensor x, const Tensor w, const Tensor ws,
                  Tensor y) const override {
    if (!supports(x, w, ws, y))
      throw std::invalid_argument(
          "Unsupported Hygon dynamic INT8 linear geometry or storage");
    const int n = static_cast<int>(w.size(0));
    auto launch = [&](auto tag) {
      using T = decltype(tag);
      if (x.size(0) == 16) {
        hygon_dynamic_multirow::CooperativeLinear<T>
            <<<(n + 15) / 16, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
                static_cast<const T*>(x.data()),
                static_cast<const int8_t*>(w.data()),
                static_cast<const float*>(ws.data()), static_cast<T*>(y.data()),
                n);
        return;
      }
      hygon_dynamic_linear::FusedSingleRow<T>
          <<<(n + 3) / 4, 256, 0, static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const T*>(x.data()),
              static_cast<const int8_t*>(w.data()),
              static_cast<const float*>(ws.data()), static_cast<T*>(y.data()),
              n);
    };
    if (x.dtype() == DataType::kFloat16)
      launch(__half{});
    else
      launch(__nv_bfloat16{});
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Hygon dynamic INT8 linear launch failed");
  }
};
}  // namespace infini::ops

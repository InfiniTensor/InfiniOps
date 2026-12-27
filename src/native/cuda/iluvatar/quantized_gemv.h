#pragma once

#include <climits>
#include <stdexcept>

#include "native/cuda/iluvatar/quantized_gemv.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/binary_view.h"

namespace infini::ops {

template <class Op, bool Packed>
class IluvatarGemv : public Op {
  static constexpr int kValuesPerByte = Packed ? 2 : 1;
  static constexpr int kMaxWeight = Packed ? 8 : 128;

 public:
  static bool supports(Tensor out, const Tensor x, const Tensor weight,
                       const Tensor scale) {
    if (out.device().type() != Device::Type::kIluvatar ||
        x.device() != out.device() || weight.device() != out.device() ||
        scale.device() != out.device() || out.dtype() != DataType::kBFloat16 ||
        x.dtype() != out.dtype() || weight.dtype() != DataType::kInt8 ||
        scale.dtype() != DataType::kFloat32 || out.ndim() != 2 || x.ndim() != 2)
      return false;
    const auto m = out.size(0), n = out.size(1), k = x.size(1);
    return n && n <= INT_MAX && m <= INT_MAX / n && k &&
           k % (Packed ? 32 : 4) == 0 && k <= INT_MAX / (127 * kMaxWeight) &&
           x.size(0) == m &&
           weight.shape() == Tensor::Shape{n, k / kValuesPerByte} &&
           scale.shape() == Tensor::Shape{1, n} && out.IsContiguous() &&
           x.IsContiguous() && weight.IsContiguous() && scale.IsContiguous();
  }

  IluvatarGemv(Tensor out, const Tensor x, const Tensor weight,
               const Tensor scale)
      : Op(out, x, weight, scale),
        m_(out.size(0)),
        n_(out.size(1)),
        k_(x.size(1)),
        device_(out.device()) {}

  size_t workspace_size_in_bytes() const override {
    return m_ * (k_ + sizeof(float));
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor out, const Tensor x, const Tensor weight,
                  const Tensor scale) const override {
    if (!supports(out, x, weight, scale) || out.size(0) != m_ ||
        out.size(1) != n_ || x.size(1) != k_ || out.device() != device_)
      throw std::invalid_argument("Invalid Iluvatar quantized GEMV operands.");
    if (!m_) return;

    const size_t bytes = workspace_size_in_bytes();
    const Tensor scratch(this->workspace_, {bytes}, DataType::kUInt8, device_);
    const auto valid = [&](const Tensor t, size_t alignment) {
      const size_t span = t.numel() * t.element_size();
      return t.data() &&
             reinterpret_cast<uintptr_t>(t.data()) % alignment == 0 &&
             !cuda_binary_view::Overlaps(scratch, bytes, t, span);
    };
    const auto input = [&](const Tensor t, size_t align) {
      return valid(t, align) &&
             !cuda_binary_view::Overlaps(out, out.numel() * out.element_size(),
                                         t, t.numel() * t.element_size());
    };
    int current = -1;
    if (!this->workspace_ || this->workspace_size_in_bytes_ < bytes ||
        reinterpret_cast<uintptr_t>(this->workspace_) % alignof(int2) ||
        !valid(out, 2) || !input(x, 2) || !input(weight, 4) ||
        !input(scale, 4) || cudaGetDevice(&current) != cudaSuccess ||
        current != device_.index())
      throw std::invalid_argument(
          "Invalid quantized GEMV device, views or workspace.");

    using T = TypeMapType<Device::Type::kIluvatar, DataType::kBFloat16>;
    constexpr int threads = iluvatar_gemv::kThreads;
    auto stream = static_cast<cudaStream_t>(this->stream_);
    auto q = static_cast<int*>(this->workspace_);
    auto sx = reinterpret_cast<float*>(q + m_ * (k_ / 4));
    iluvatar_gemv::Quantize<Packed><<<m_, threads, 0, stream>>>(
        static_cast<const T*>(x.data()), q, sx, k_);
    CheckLaunch();
    constexpr int warps = threads / 32;
    iluvatar_gemv::Project<Packed>
        <<<(m_ * n_ + warps - 1) / warps, threads, 0, stream>>>(
            static_cast<T*>(out.data()), q, sx,
            static_cast<const int*>(weight.data()),
            static_cast<const float*>(scale.data()), n_,
            k_ / (4 * kValuesPerByte), m_ * n_);
    CheckLaunch();
  }

 private:
  static void CheckLaunch() {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }

  const size_t m_, n_, k_;
  const Device device_;
};

}  // namespace infini::ops

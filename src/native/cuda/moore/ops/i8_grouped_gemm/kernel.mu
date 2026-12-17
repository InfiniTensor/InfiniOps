#include <algorithm>

#include "kernel.cuh"
#include "kernel.h"
#include "native/cuda/moore/ops/i8_gemm/kernel.h"

namespace infini::ops {

using Grouped = Operator<I8GroupedGemm, Device::Type::kMoore>;
namespace dnn = musa::dnn;
using moore_i8_gemm_detail::Check;

Grouped::Operator(const Tensor a, const Tensor b, const Tensor a_scale,
                  const Tensor b_scale, const std::vector<int64_t>& offsets,
                  Tensor out)
    : I8GroupedGemm(a, b, a_scale, b_scale, offsets, out),
      handle_(a.device().index()),
      bytes_(out.dtype() == DataType::kBFloat16
                 ? 0
                 : out.numel() * sizeof(int32_t)) {
  Check(gemm_.SetComputeMode(dnn::GroupedMatMul::ComputeMode::TENSOR));
  Check(gemm_.SetTranspose(false, true));
  Check(gemm_.SetAlpha(1));
  Check(gemm_.SetBeta(0));
}

void Grouped::operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                         const Tensor b_scale,
                         const std::vector<int64_t>& offsets,
                         Tensor out) const {
  using namespace moore_i8_grouped_detail;
  const int64_t k = a.size(1), n = b.size(1);
  if (offsets.size() != b.size(0) + 1 || offsets.front() != 0 ||
      offsets.back() != int64_t(a.size(0)) ||
      !std::is_sorted(offsets.begin(), offsets.end()))
    throw std::invalid_argument(
        "grouped INT8 row offsets must partition the input");
  if (!out.numel()) return;
  const bool use_run_lt = out.dtype() == DataType::kBFloat16;
  const size_t alignment = out.dtype() == DataType::kFloat32 ? 16 : 8;
  if ((bytes_ && (!workspace_ || workspace_size_in_bytes_ < bytes_ ||
                  reinterpret_cast<uintptr_t>(workspace_) % 16)) ||
      reinterpret_cast<uintptr_t>(b_scale.data()) % 16 ||
      reinterpret_cast<uintptr_t>(out.data()) % alignment)
    throw std::invalid_argument(
        "Moore grouped INT8 projection requires aligned scales, output and "
        "workspace");
  auto* acc = static_cast<int32_t*>(workspace_);
  size_t active = 0;
  for (size_t e = 0; e < b.size(0); ++e) active += offsets[e + 1] > offsets[e];
  std::vector<dnn::Tensor> x(active), w(active), y(active);
  const size_t scaled_groups = use_run_lt ? active : 0;
  std::vector<dnn::Tensor> x_scale(scaled_groups), w_scale(scaled_groups),
      empty(scaled_groups);
  std::vector<dnn::MatMulLtParam> params(scaled_groups);
  size_t group = 0;
  for (size_t e = 0; e < b.size(0); ++e) {
    const int64_t start = offsets[e], m = offsets[e + 1] - start;
    if (!m) continue;
    x[group].SetType(dnn::Tensor::Type::INT8);
    x[group].SetAddr(static_cast<const int8_t*>(a.data()) + start * k);
    Check(x[group].SetNdInfo({m, k}));
    w[group].SetType(dnn::Tensor::Type::INT8);
    w[group].SetAddr(static_cast<const int8_t*>(b.data()) + e * n * k);
    Check(w[group].SetNdInfo({n, k}));
    if (use_run_lt) {
      y[group].SetType(dnn::Tensor::Type::BFLOAT16);
      y[group].SetAddr(static_cast<char*>(out.data()) +
                       start * n * out.element_size());
      x_scale[group].SetType(dnn::Tensor::Type::FLOAT);
      x_scale[group].SetAddr(static_cast<const float*>(a_scale.data()) + start);
      Check(x_scale[group].SetNdInfo({m, 1}));
      w_scale[group].SetType(dnn::Tensor::Type::FLOAT);
      w_scale[group].SetAddr(static_cast<const float*>(b_scale.data()) + e * n);
      Check(w_scale[group].SetNdInfo({n, 1}));
      Check(params[group].SetScale(x_scale[group], w_scale[group], empty[group],
                                   empty[group]));
    } else {
      y[group].SetType(dnn::Tensor::Type::INT32);
      y[group].SetAddr(acc + start * n);
    }
    Check(y[group].SetNdInfo({m, n}));
    ++group;
  }
  auto stream = static_cast<musaStream_t>(stream_);
  Check(handle_.SetStream(stream));
  if (use_run_lt) {
    Check(gemm_.RunLt(handle_, y.data(), x.data(), w.data(), empty.data(),
                      empty.data(), params.data(), active));
    return;
  }
  Check(gemm_.Run(handle_, y.data(), x.data(), w.data(), active));
  GroupEnds ends{};
  for (size_t e = 0; e < b.size(0); e += std::size(ends.rows)) {
    const size_t groups = std::min(b.size(0) - e, std::size(ends.rows));
    const size_t rows = offsets[e + groups] - offsets[e];
    if (!rows) continue;
    std::copy_n(offsets.begin() + e + 1, groups, ends.rows);
    const dim3 grid(rows, std::min<int64_t>((n + 1023) / 1024, 65535));
    DispatchFunc<
        List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>>(
        out.dtype(),
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMoore, decltype(tag)::value>;
          Dequantize<<<grid, 256, 0, stream>>>(
              acc, static_cast<const float*>(a_scale.data()),
              static_cast<const float*>(b_scale.data()),
              static_cast<T*>(out.data()), n, offsets[e], e, groups, ends);
        },
        "Moore I8GroupedGemm");
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error(
          "Moore grouped INT8 dequantization launch failed");
  }
}

}  // namespace infini::ops

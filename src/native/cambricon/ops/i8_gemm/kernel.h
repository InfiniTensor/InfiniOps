#pragma once

#include <array>
#include <climits>
#include <stdexcept>
#include <string>

#include "base/i8_gemm.h"
#include "native/cambricon/cnnl_utils.h"
#include "native/cambricon/cnrt_utils.h"

namespace infini::ops {
namespace cambricon_i8_gemm {

inline void Check(cnnlStatus_t status) {
  if (status != CNNL_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("Cambricon I8Gemm: ") +
                             cnnlGetErrorString(status));
  }
}

template <typename T, cnnlStatus_t (*Destroy)(T)>
struct Deleter {
  void operator()(T value) const noexcept { (void)Destroy(value); }
};

template <typename T, cnnlStatus_t (*Destroy)(T)>
using Owner = std::unique_ptr<std::remove_pointer_t<T>, Deleter<T, Destroy>>;

template <typename T, cnnlStatus_t (*Create)(T*), cnnlStatus_t (*Destroy)(T)>
auto CreateResource() {
  T value{};
  cambricon_i8_gemm::Check(Create(&value));
  return Owner<T, Destroy>{value};
}

}  // namespace cambricon_i8_gemm

template <>
class Operator<I8Gemm, Device::Type::kCambricon> : public I8Gemm {
 public:
  static bool supports(Tensor c, const Tensor a, const Tensor a_scale,
                       const Tensor b, const Tensor b_scale,
                       const std::optional<Tensor> bias) {
    const auto device = c.device();
    if (bias || device.type() != Device::Type::kCambricon ||
        device.index() < 0 || a.ndim() != 2 || b.ndim() != 2 || c.ndim() != 2 ||
        a.dtype() != DataType::kInt8 || b.dtype() != DataType::kInt8 ||
        c.dtype() != DataType::kBFloat16 ||
        a_scale.dtype() != DataType::kFloat32 ||
        b_scale.dtype() != DataType::kFloat32) {
      return false;
    }
    for (const auto& tensor : {a, b, c, a_scale, b_scale}) {
      if (tensor.device() != device || !tensor.data() || !tensor.numel())
        return false;
    }
    const auto m = a.size(0), k = a.size(1), n = b.size(1);
    if (m > INT_MAX || n > INT_MAX ||
        k > static_cast<size_t>(INT_MAX / 16384) || k % 32 || n % 32 ||
        b.size(0) != k || !a.IsContiguous() || b.stride(0) != 1 ||
        b.stride(1) != static_cast<ptrdiff_t>(k) || !c.IsContiguous() ||
        c.shape() != Tensor::Shape{m, n} ||
        a_scale.shape() != Tensor::Shape{m, 1} ||
        b_scale.shape() != Tensor::Shape{n, 1} || !a_scale.IsContiguous() ||
        !b_scale.IsContiguous()) {
      return false;
    }
    const auto dst = reinterpret_cast<uintptr_t>(c.data());
    for (const auto& src : {a, b, a_scale, b_scale}) {
      const auto address = reinterpret_cast<uintptr_t>(src.data());
      const auto bytes = src.numel() * src.element_size();
      if (address <= dst ? dst - address < bytes
                         : address - dst < c.numel() * c.element_size()) {
        return false;
      }
    }
    return true;
  }

  Operator(Tensor c, const Tensor a, const Tensor a_scale, const Tensor b,
           const Tensor b_scale, const std::optional<Tensor> bias)
      : I8Gemm(c, a, a_scale, b, b_scale, bias) {
    if (!supports(c, a, a_scale, b, b_scale, bias))
      throw std::invalid_argument("Unsupported Cambricon I8Gemm operands");
    geometry_ = {a.size(0), b.size(1), a.size(1)};
    device_ = a.device();
    handle_ = cnnl_utils::CreateHandle();
    using cambricon_i8_gemm::CreateResource;
    desc_ =
        CreateResource<cnnlMatMulExDescriptor_t, cnnlCreateMatMulExDescriptor,
                       cnnlDestroyMatMulExDescriptor>();
    algo_ = CreateResource<cnnlMatMulExAlgo_t, cnnlCreateMatMulExAlgo,
                           cnnlDestroyMatMulExAlgo>();
    auto heuristic = CreateResource<cnnlMatMulExHeuristicResult_t,
                                    cnnlCreateMatMulExHeuristicResult,
                                    cnnlDestroyMatMulExHeuristicResult>();
    a_quant_ = CreateResource<cnnlQuantizeExDescriptor_t,
                              cnnlCreateQuantizeExDescriptor,
                              cnnlDestroyQuantizeExDescriptor>();
    b_quant_ = CreateResource<cnnlQuantizeExDescriptor_t,
                              cnnlCreateQuantizeExDescriptor,
                              cnnlDestroyQuantizeExDescriptor>();

    const auto [m, n, k] = geometry_;
    a_desc_ = cnnl_utils::MakeTensorDescriptor(a.dtype(), {m, k},
                                               {static_cast<ptrdiff_t>(k), 1});
    b_desc_ = cnnl_utils::MakeTensorDescriptor(b.dtype(), {n, k},
                                               {static_cast<ptrdiff_t>(k), 1});
    out_desc_ = cnnl_utils::MakeTensorDescriptor(
        c.dtype(), {m, n}, {static_cast<ptrdiff_t>(n), 1});
    a_scale_desc_ =
        cnnl_utils::MakeTensorDescriptor(a_scale.dtype(), {m, 1}, {1, 1});
    b_scale_desc_ =
        cnnl_utils::MakeTensorDescriptor(b_scale.dtype(), {n, 1}, {1, 1});

    cambricon_i8_gemm::Check(cnnlSetMatMulExDescAttrBase(
        desc_.get(), CNNL_MATMUL_OP_N, CNNL_MATMUL_OP_T, false,
        CNNL_MATMUL_EPI_NONE));
    auto computation_type = CNNL_DTYPE_FLOAT;
    cambricon_i8_gemm::Check(
        cnnlSetMatMulExDescAttr(desc_.get(), CNNL_MATMUL_EX_DESC_COMPUTE_TYPE,
                                &computation_type, sizeof(computation_type)));
    BindScales(a_scale, b_scale);
    int count = 0;
    auto raw_result = heuristic.get();
    cambricon_i8_gemm::Check(cnnlGetMatMulExAlgoHeuristic(
        handle_.get(), desc_.get(), a_desc_.get(), b_desc_.get(),
        out_desc_.get(), out_desc_.get(), nullptr, 1, &raw_result, &count));
    if (count != 1)
      throw std::runtime_error("CNNL could not select an I8Gemm algorithm");
    cambricon_i8_gemm::Check(
        cnnlGetMatMulExHeuristicResult(heuristic.get(), algo_.get(), &bytes_));
  }

  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override { return bytes_; }

  void operator()(Tensor c, const Tensor a, const Tensor a_scale,
                  const Tensor b, const Tensor b_scale,
                  const std::optional<Tensor> bias) const override {
    if (!supports(c, a, a_scale, b, b_scale, bias) || c.device() != device_ ||
        std::array<size_t, 3>{a.size(0), b.size(1), a.size(1)} != geometry_ ||
        (workspace_ && workspace_size_in_bytes_ < bytes_)) {
      throw std::invalid_argument("Cambricon I8Gemm prepared operands changed");
    }
    if (bytes_ && !workspace_ && !default_workspace_) {
      default_workspace_ = cnrt_utils::AllocateDeviceBuffer(bytes_);
    }
    BindScales(a_scale, b_scale);
    cambricon_i8_gemm::Check(
        cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(stream_)));
    cambricon_i8_gemm::Check(cnnlMatMulEx_v2(
        handle_.get(), desc_.get(), algo_.get(), &alpha_, a_desc_.get(),
        a.data(), b_desc_.get(), b.data(), &beta_, out_desc_.get(), c.data(),
        workspace_ ? workspace_ : default_workspace_.get(), bytes_,
        out_desc_.get(), c.data()));
  }

 private:
  void BindScales(const Tensor& a_scale, const Tensor& b_scale) const {
    const int64_t block[] = {1, static_cast<int64_t>(geometry_[2])};
    cambricon_i8_gemm::Check(cnnlSetQuantizeExDescriptor_v2(
        a_quant_.get(), CNNL_QUANTIZE_PER_TOKEN, block, 2, true,
        a_scale_desc_.get(), a_scale.data(), CNNL_POINTER_MODE_DEVICE,
        CNNL_DTYPE_INT8));
    cambricon_i8_gemm::Check(cnnlSetQuantizeExDescriptor_v2(
        b_quant_.get(), CNNL_QUANTIZE_PER_CHANNEL, block, 2, true,
        b_scale_desc_.get(), b_scale.data(), CNNL_POINTER_MODE_DEVICE,
        CNNL_DTYPE_INT8));
    auto a_quant = a_quant_.get();
    auto b_quant = b_quant_.get();
    cambricon_i8_gemm::Check(cnnlSetMatMulExDescAttr(
        desc_.get(), CNNL_MATMUL_EX_A_QUANT, &a_quant, sizeof(a_quant)));
    cambricon_i8_gemm::Check(cnnlSetMatMulExDescAttr(
        desc_.get(), CNNL_MATMUL_EX_B_QUANT, &b_quant, sizeof(b_quant)));
  }

  Device device_{Device::Type::kCambricon};
  std::array<size_t, 3> geometry_{};
  cnnl_utils::Handle handle_;
  cnnl_utils::TensorDescriptor a_desc_, b_desc_, out_desc_, a_scale_desc_,
      b_scale_desc_;
  cambricon_i8_gemm::Owner<cnnlMatMulExDescriptor_t,
                           cnnlDestroyMatMulExDescriptor>
      desc_;
  cambricon_i8_gemm::Owner<cnnlMatMulExAlgo_t, cnnlDestroyMatMulExAlgo> algo_;
  cambricon_i8_gemm::Owner<cnnlQuantizeExDescriptor_t,
                           cnnlDestroyQuantizeExDescriptor>
      a_quant_, b_quant_;
  mutable cnrt_utils::DeviceBuffer default_workspace_;
  size_t bytes_{};
  const float alpha_{1.0f}, beta_{0.0f};
};

}  // namespace infini::ops

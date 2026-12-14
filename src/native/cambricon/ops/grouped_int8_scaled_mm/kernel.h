#ifndef INFINI_OPS_CAMBRICON_GROUPED_INT8_SCALED_MM_KERNEL_H_
#define INFINI_OPS_CAMBRICON_GROUPED_INT8_SCALED_MM_KERNEL_H_

#include <cnnl_extra.h>

#include <array>
#include <climits>
#include <stdexcept>

#include "base/grouped_int8_scaled_mm.h"
#include "native/cambricon/cnnl_utils.h"
#include "native/cambricon/cnrt_utils.h"

namespace infini::ops {

void CambriconGroupedInt8ScaledMmMeta(cnrtQueue_t queue,
                                      const int32_t* expert_offsets, int32_t* m,
                                      int64_t* address, int groups,
                                      int max_rows, int max_m, int n, int k);

namespace cambricon {
struct GroupGemmTensorDeleter {
  void operator()(cnnlGroupGemmTensorDescriptor_t p) const noexcept {
    (void)cnnlDestroyGroupGemmTensorDescriptor(p);
  }
};
struct GroupGemmDescDeleter {
  void operator()(cnnlGroupGemmDescriptor_t p) const noexcept {
    (void)cnnlDestroyGroupGemmDescriptor(p);
  }
};
using GroupGemmTensor =
    std::unique_ptr<std::remove_pointer_t<cnnlGroupGemmTensorDescriptor_t>,
                    GroupGemmTensorDeleter>;
using GroupGemmDesc =
    std::unique_ptr<std::remove_pointer_t<cnnlGroupGemmDescriptor_t>,
                    GroupGemmDescDeleter>;

inline void CheckGroupGemm(cnnlStatus_t ret, const char* api) {
  if (ret != CNNL_STATUS_SUCCESS)
    throw std::runtime_error(std::string(api) + ": " + cnnlGetErrorString(ret));
}
}  // namespace cambricon

template <>
class Operator<GroupedInt8ScaledMm, Device::Type::kCambricon>
    : public GroupedInt8ScaledMm {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor a, const Tensor b, const Tensor a_scale,
                       const Tensor b_scale,
                       const std::optional<Tensor> expert_offsets,
                       const Tensor out) {
    return supports(a, b, a_scale, b_scale, expert_offsets, std::nullopt, out);
  }

  static bool supports(const Tensor a, const Tensor b, const Tensor a_scale,
                       const Tensor b_scale,
                       const std::optional<Tensor> expert_offsets,
                       const std::optional<int64_t> max_m, const Tensor out) {
    if (a.device().type() != Device::Type::kCambricon ||
        a.device().index() < 0 || a.ndim() != 2 || b.ndim() != 3 ||
        out.ndim() != 2 || a.numel() == 0 || b.numel() == 0 ||
        (max_m &&
         (*max_m <= 0 || static_cast<size_t>(*max_m) > a.size(0) ||
          (!expert_offsets && static_cast<size_t>(*max_m) != a.size(0)))) ||
        a.dtype() != DataType::kInt8 || b.dtype() != DataType::kInt8 ||
        out.dtype() != DataType::kBFloat16 ||
        a_scale.dtype() != DataType::kFloat32 ||
        b_scale.dtype() != DataType::kFloat32 ||
        (expert_offsets && (expert_offsets->dtype() != DataType::kInt32 ||
                            expert_offsets->ndim() != 1)))
      return false;
    for (const auto& tensor : {a, a_scale, b, b_scale, out})
      if (tensor.device() != a.device() || !tensor.IsContiguous()) return false;

    const auto groups = b.size(0), n = b.size(1), k = b.size(2);
    return groups <= 256 && n <= INT_MAX && k <= 65536 && n % 32 == 0 &&
           k % 32 == 0 && a.size(0) <= INT_MAX && a.size(1) == k &&
           a_scale.numel() == a.size(0) &&
           b_scale.shape() == Tensor::Shape{groups, n} &&
           (expert_offsets ? expert_offsets->size(0) == groups + 1 &&
                                 expert_offsets->device() == a.device() &&
                                 expert_offsets->IsContiguous()
                           : groups == 1) &&
           out.shape() == Tensor::Shape{a.size(0), n};
  }

  Operator(const Tensor a, const Tensor b, const Tensor a_scale,
           const Tensor b_scale, const std::optional<Tensor> expert_offsets,
           Tensor out)
      : Operator(a, b, a_scale, b_scale, expert_offsets, std::nullopt, out) {}

  Operator(const Tensor a, const Tensor b, const Tensor a_scale,
           const Tensor b_scale, const std::optional<Tensor> expert_offsets,
           const std::optional<int64_t> max_m, Tensor out)
      : GroupedInt8ScaledMm(a, b, a_scale, b_scale, expert_offsets, max_m, out),
        device_(a.device()),
        groups_(b.size(0)),
        max_rows_(a.size(0)),
        max_m_(max_m.value_or(a.size(0))),
        n_(b.size(1)),
        k_(b.size(2)),
        n_values_(groups_, n_),
        k_values_(groups_, k_),
        ones_(groups_, 1.0f),
        zeros_(groups_, 0.0f) {
    using cambricon::CheckGroupGemm;
    if (!supports(a, b, a_scale, b_scale, expert_offsets, max_m, out))
      throw std::invalid_argument(
          "Invalid Cambricon grouped INT8 scaled MM arguments");

    cnnlHandle_t handle = nullptr;
    CheckGroupGemm(cnnlCreate(&handle), "cnnlCreate");
    handle_.reset(handle);

    cnnlGroupGemmDescriptor_t desc = nullptr;
    CheckGroupGemm(cnnlCreateGroupGemmDescriptor(&desc),
                   "cnnlCreateGroupGemmDescriptor");
    desc_.reset(desc);
    auto compute = CNNL_DTYPE_FLOAT;
    const auto set = [&](cnnlMatMulDescAttribute_t attribute,
                         const auto& value) {
      CheckGroupGemm(
          cnnlSetGroupGemmDescAttr(desc, attribute, &value, sizeof(value)),
          "cnnlSetGroupGemmDescAttr");
    };
    set(CNNL_MATMUL_DESC_COMPUTE_TYPE, compute);
    set(CNNL_MATMUL_DESC_GROUP_M_MAX, max_m_);
    set(CNNL_MATMUL_DESC_GROUP_N_MAX, n_);
    set(CNNL_MATMUL_DESC_GROUP_K_MAX, k_);

    auto placeholder = cnrt_utils::AllocateDeviceBuffer(64);
    dev_m_ = MakeIndex(CNNL_DTYPE_INT32, CNNL_POINTER_MODE_DEVICE);
    host_i_ = MakeIndex(CNNL_DTYPE_INT32, CNNL_POINTER_MODE_HOST);
    host_f_ = MakeIndex(CNNL_DTYPE_FLOAT, CNNL_POINTER_MODE_HOST);
    const std::array<cnnlDataType_t, 6> dtypes{
        CNNL_DTYPE_INT8,     CNNL_DTYPE_INT8,  CNNL_DTYPE_BFLOAT16,
        CNNL_DTYPE_BFLOAT16, CNNL_DTYPE_FLOAT, CNNL_DTYPE_FLOAT};
    for (size_t i = 0; i < dtypes.size(); ++i) {
      cnnlGroupGemmTensorDescriptor_t tensor_desc = nullptr;
      CheckGroupGemm(cnnlCreateGroupGemmTensorDescriptor(
                         &tensor_desc, CNNL_GROUP_GEMM_ADDRESSING_OFFSETS),
                     "cnnlCreateGroupGemmTensorDescriptor");
      tensors_[i].reset(tensor_desc);
      Rebind(i, dtypes[i], placeholder.get(), nullptr);
    }
    CheckGroupGemm(
        cnnlSetGroupGemmPerRowColScaleBiasAct(
            desc, tensors_[4].get(), tensors_[5].get(), nullptr, nullptr),
        "cnnlSetGroupGemmPerRowColScaleBiasAct");
    CheckGroupGemm(
        cnnlGetGroupGemmWorkspaceSize(
            handle, desc, nullptr, groups_, 0, 1, dev_m_.get(), host_i_.get(),
            host_i_.get(), host_f_.get(), host_i_.get(), tensors_[0].get(),
            host_i_.get(), tensors_[1].get(), host_f_.get(), host_i_.get(),
            tensors_[2].get(), host_i_.get(), tensors_[3].get(),
            &cnnl_workspace_),
        "cnnlGetGroupGemmWorkspaceSize");
    default_workspace_ =
        cnrt_utils::AllocateDeviceBuffer(workspace_size_in_bytes());
  }

  std::size_t workspace_size_in_bytes() const override {
    return WorkspaceOffset() + cnnl_workspace_;
  }

  void operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                  const Tensor b_scale,
                  const std::optional<Tensor> expert_offsets,
                  Tensor out) const override {
    (*this)(a, b, a_scale, b_scale, expert_offsets, std::nullopt, out);
  }

  void operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                  const Tensor b_scale,
                  const std::optional<Tensor> expert_offsets,
                  const std::optional<int64_t> max_m,
                  Tensor out) const override {
    using cambricon::CheckGroupGemm;
    if (a.device() != device_ ||
        !supports(a, b, a_scale, b_scale, expert_offsets, max_m, out) ||
        max_m.value_or(a.size(0)) != max_m_ ||
        a.size(0) != static_cast<size_t>(max_rows_) ||
        b.shape() != Tensor::Shape{static_cast<size_t>(groups_),
                                   static_cast<size_t>(n_),
                                   static_cast<size_t>(k_)} ||
        (workspace_ && workspace_size_in_bytes_ < workspace_size_in_bytes()) ||
        !a.data() || !a_scale.data() || !b.data() || !b_scale.data() ||
        (expert_offsets && !expert_offsets->data()) || !out.data())
      throw std::invalid_argument(
          "Invalid Cambricon grouped INT8 scaled MM invocation");

    auto queue = static_cast<cnrtQueue_t>(stream_);
    auto* workspace = workspace_ ? workspace_ : default_workspace_.get();
    auto* address = static_cast<int64_t*>(workspace);
    auto* m = reinterpret_cast<int32_t*>(address + 5 * groups_);
    CambriconGroupedInt8ScaledMmMeta(
        queue,
        expert_offsets ? static_cast<const int32_t*>(expert_offsets->data())
                       : nullptr,
        m, address, groups_, max_rows_, max_m_, n_, k_);
    CNRT_CHECK(cnrtGetLastError());
    CheckGroupGemm(cnnlSetQueue(handle_.get(), queue), "cnnlSetQueue");
    Rebind(0, CNNL_DTYPE_INT8, a.data(), address + 0 * groups_);
    Rebind(1, CNNL_DTYPE_INT8, b.data(), address + 3 * groups_);
    Rebind(2, CNNL_DTYPE_BFLOAT16, out.data(), address + 1 * groups_);
    Rebind(3, CNNL_DTYPE_BFLOAT16, out.data(), address + 1 * groups_);
    Rebind(4, CNNL_DTYPE_FLOAT, a_scale.data(), address + 2 * groups_);
    Rebind(5, CNNL_DTYPE_FLOAT, b_scale.data(), address + 4 * groups_);
    CheckGroupGemm(
        cnnlGroupGemm(
            handle_.get(), desc_.get(), nullptr, groups_, 0, 1, dev_m_.get(), m,
            host_i_.get(), n_values_.data(), host_i_.get(), k_values_.data(),
            host_f_.get(), ones_.data(), host_i_.get(), k_values_.data(),
            tensors_[0].get(), host_i_.get(), k_values_.data(),
            tensors_[1].get(), host_f_.get(), zeros_.data(), host_i_.get(),
            n_values_.data(), tensors_[2].get(),
            static_cast<char*>(workspace) + WorkspaceOffset(), cnnl_workspace_,
            host_i_.get(), n_values_.data(), tensors_[3].get()),
        "cnnlGroupGemm");
  }

 private:
  std::size_t WorkspaceOffset() const {
    const auto metadata = groups_ * (5 * sizeof(int64_t) + sizeof(int32_t));
    return (metadata + 255) & ~std::size_t(255);
  }

  cnnl_utils::TensorDescriptor MakeIndex(cnnlDataType_t dtype,
                                         cnnlPointerMode_t mode) const {
    using cambricon::CheckGroupGemm;
    cnnlTensorDescriptor_t desc = nullptr;
    CheckGroupGemm(cnnlCreateTensorDescriptor(&desc),
                   "cnnlCreateTensorDescriptor");
    cnnl_utils::TensorDescriptor owner(desc);
    CheckGroupGemm(
        cnnlSetTensorDescriptor(desc, CNNL_LAYOUT_ARRAY, dtype, 1, &groups_),
        "cnnlSetTensorDescriptor");
    CheckGroupGemm(cnnlSetTensorDescriptorPointerMode(desc, mode),
                   "cnnlSetTensorDescriptorPointerMode");
    return owner;
  }

  void Rebind(size_t i, cnnlDataType_t dtype, const void* data,
              int64_t* expert_offsets) const {
    cambricon::CheckGroupGemm(
        cnnlSetGroupGemmTensorDescriptor(
            tensors_[i].get(), dtype, const_cast<void*>(data),
            CNNL_POINTER_MODE_DEVICE, expert_offsets),
        "cnnlSetGroupGemmTensorDescriptor");
  }

  Device device_;
  int groups_;
  int max_rows_;
  int max_m_;
  int n_;
  int k_;
  std::vector<int> n_values_, k_values_;
  std::vector<float> ones_, zeros_;
  cnnl_utils::Handle handle_;
  cnnl_utils::TensorDescriptor dev_m_, host_i_, host_f_;
  cambricon::GroupGemmDesc desc_;
  std::array<cambricon::GroupGemmTensor, 6> tensors_{};
  size_t cnnl_workspace_{};
  cnrt_utils::DeviceBuffer default_workspace_;
};

}  // namespace infini::ops
#endif

#pragma once

#include "../common/launch.h"
#include "rounded_residual.h"
#include "aclnn_inplace_add_rms_norm.h"

#include <cassert>
#include <optional>
#include <type_traits>
#include <vector>

namespace infini::ops::ascend::aclnn {

// The fixed FP32 slot retains its repeatable executor protocol. The modern Plan
// binds a fresh executor to both live in-place outputs on each submission.
template <bool Owned>
class FusedAddRmsNormSubmission {
public:
  FusedAddRmsNormSubmission(const Tensor &input, const Tensor &residual,
                           const std::optional<Tensor> &weight)
      : shape_(input.shape()), input_strides_(input.strides()),
        residual_strides_(residual.strides()), width_(input.size(-1)),
        rows_(width_ ? input.numel() / width_ : 0),
        element_bytes_(kDataTypeToSize.at(input.dtype())), row_bytes_(width_ * element_bytes_),
        staged_input_(!input.IsContiguous()), staged_residual_(!residual.IsContiguous()) {
    std::vector<int64_t> shape(input.shape().begin(), input.shape().end());
    const auto dtype = ToAclDtype(input.dtype());
    input_.cache = staged_input_ ? AclTensorCache(shape, dtype, nullptr) : AclTensorCache(input);
    residual_.cache = staged_residual_ ? AclTensorCache(shape, dtype, nullptr) : AclTensorCache(residual);
    rstd_shape_ = std::move(shape);
    rstd_shape_.back() = 1;
    if constexpr (Owned) {
      if (input.dtype() != DataType::kFloat32)
        rounded_.emplace(input);
    }
    if (weight) {
      weight_.cache = AclTensorCache(*weight);
    } else {
      weight_.cache = AclTensorCache({static_cast<int64_t>(width_)}, dtype, nullptr);
      unit_weight_ = allocate_weight(input.dtype());
    }
  }

  ~FusedAddRmsNormSubmission() {
    if constexpr (!Owned)
      release(IsAclRuntimeAlive());
  }

  void release(bool runtime_alive) {
    // Only a repeatable executor retains descriptors past the call. Both
    // the modern Plan and the legacy rounded path use one-shot executors.
    const bool destroy = runtime_alive && !executor_;
    if constexpr (Owned) {
      if (rounded_)
        rounded_->release(runtime_alive);
    }
    for (auto *operand : {&input_, &residual_, &weight_})
      operand->release(destroy);
    if (destroy && rstd_)
      aclDestroyTensor(rstd_);
    rstd_ = nullptr;
    if (runtime_alive && unit_weight_)
      aclrtFree(unit_weight_);
    unit_weight_ = nullptr;
  }

  void run(aclrtStream stream, const Tensor &input, const Tensor &residual,
           const std::optional<Tensor> &weight, float epsilon) const {
    auto *input_address = const_cast<void *>(input.data());
    auto *residual_address = const_cast<void *>(residual.data());
    auto *live_input = input_address;
    auto *live_residual = residual_address;
    if (staged_input_) {
      live_input = GetWorkspacePool().Ensure(stream, rows_ * row_bytes_,
                                             "fused_add_rms_norm_input").buf;
      copy_rows<true>(live_input, input_address, input_strides_, stream);
    }
    if (staged_residual_) {
      live_residual = GetWorkspacePool().Ensure(stream, rows_ * row_bytes_,
                                                "fused_add_rms_norm_residual").buf;
      copy_rows<true>(live_residual, residual_address, residual_strides_, stream);
    }
    auto *live_weight = weight ? const_cast<void *>(weight->data()) : unit_weight_;
    auto *input_desc = input_.get(live_input);
    auto *residual_desc = residual_.get(live_residual);
    auto *weight_desc = weight_.get(live_weight);
    if constexpr (Owned) {
      if (rounded_) {
        rounded_->run(stream, input_desc, residual_desc, weight_desc, epsilon);
      } else {
        auto *rstd_address = GetWorkspacePool().Ensure(stream, rows_ * sizeof(float),
                                                      "fused_add_rms_norm_rstd").buf;
        std::uint64_t bytes = 0;
        auto *executor = query(input_desc, residual_desc, weight_desc,
                               rstd_descriptor(rstd_address), epsilon, &bytes);
        launch(stream, executor, bytes);
      }
    } else if (input.dtype() == DataType::kBFloat16 || input.dtype() == DataType::kFloat16) {
      // The fused kernel can normalize an unrounded intermediate. Use the
      // stored residual as RMSNorm input for both low-precision formats.
      auto *rstd = GetWorkspacePool().Ensure(stream, rows_ * sizeof(float),
                                             "fused_add_rms_norm_rstd").buf;
      if (!rstd)
        throw std::runtime_error("Ascend rounded RMSNorm could not reserve rstd");
      RoundedResidualRms::run_native(stream, input_desc, residual_desc, weight_desc,
                                     rstd_descriptor(rstd), epsilon);
    } else {
      auto *rstd_address = GetWorkspacePool().Ensure(stream, rows_ * sizeof(float),
                                                    "fused_add_rms_norm_rstd").buf;
      auto *rstd_desc = rstd_descriptor(rstd_address);
      if (!executor_) {
        executor_ = query(input_desc, residual_desc, weight_desc, rstd_desc, epsilon,
                          &workspace_bytes_);
        aclSetAclOpExecutorRepeatable(executor_);
      } else {
        check(aclSetInputTensorAddr(executor_, 0, input_desc, live_input), "rebind input");
        check(aclSetInputTensorAddr(executor_, 1, residual_desc, live_residual), "rebind residual");
        check(aclSetInputTensorAddr(executor_, 2, weight_desc, live_weight), "rebind weight");
        // InplaceAddRmsNorm exposes both mutable inputs as outputs around rstd.
        check(aclSetOutputTensorAddr(executor_, 0, input_desc, live_input), "rebind input output");
        check(aclSetOutputTensorAddr(executor_, 1, rstd_desc, rstd_address), "rebind rstd output");
        check(aclSetOutputTensorAddr(executor_, 2, residual_desc, live_residual), "rebind residual output");
      }
      launch(stream, executor_, workspace_bytes_);
    }
    if (staged_input_)
      copy_rows<false>(live_input, input_address, input_strides_, stream);
    if (staged_residual_)
      copy_rows<false>(live_residual, residual_address, residual_strides_, stream);
  }

private:
  static void vendor_status([[maybe_unused]] int status, [[maybe_unused]] const char *op) {
    if constexpr (Owned)
      check(status, op);
  }

  static void copy_status([[maybe_unused]] int status, [[maybe_unused]] const char *op) {
    if constexpr (Owned)
      check(status, op);
    else
      assert(status == ACL_SUCCESS && op);
  }

  void *allocate_weight(DataType dtype) const {
    const auto upload = [this](const auto &values) {
      void *data = nullptr;
      const auto bytes = width_ * element_bytes_;
      copy_status(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_NORMAL_ONLY),
                  "allocate fused RMSNorm unit weight");
      const auto status = aclrtMemcpy(data, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
      if constexpr (Owned) {
        if (status != ACL_SUCCESS)
          aclrtFree(data);
      }
      copy_status(status, "upload fused RMSNorm unit weight");
      return data;
    };
    if (dtype == DataType::kFloat32)
      return upload(std::vector<float>(width_, 1.0f));
    assert(dtype == DataType::kFloat16 || dtype == DataType::kBFloat16);
    return upload(std::vector<std::uint16_t>(width_, dtype == DataType::kFloat16 ? 0x3c00 : 0x3f80));
  }

  aclTensor *rstd_descriptor(void *address) const {
    if (!rstd_) {
      const auto rank = static_cast<int64_t>(rstd_shape_.size());
      rstd_ = aclCreateTensor(rstd_shape_.data(), rank, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND,
                             rstd_shape_.data(), rank, address);
    } else {
      check(aclSetRawTensorAddr(rstd_, address), "rebind fused RMSNorm rstd descriptor");
    }
    if (!rstd_)
      throw std::runtime_error("Ascend fused RMSNorm could not create its rstd descriptor");
    return rstd_;
  }

  static aclOpExecutor *query(aclTensor *input, aclTensor *residual, aclTensor *weight,
                             aclTensor *rstd, float epsilon, std::uint64_t *bytes) {
    if constexpr (Owned) {
      if (!input || !residual || !weight || !rstd)
        throw std::runtime_error("Ascend fused RMSNorm could not create a descriptor");
    }
    aclOpExecutor *executor = nullptr;
    vendor_status(aclnnInplaceAddRmsNormGetWorkspaceSize(
                      input, residual, weight, static_cast<double>(epsilon), rstd,
                      bytes, &executor),
                  "aclnnInplaceAddRmsNormGetWorkspaceSize");
    if constexpr (Owned) {
      if (!executor)
        throw std::runtime_error("Ascend fused RMSNorm workspace query returned no executor");
    }
    return executor;
  }

  static void launch(aclrtStream stream, aclOpExecutor *executor, std::uint64_t bytes) {
    auto &arena = GetWorkspacePool().Ensure(stream, bytes);
    vendor_status(aclnnInplaceAddRmsNorm(arena.buf, bytes, executor, stream),
                  "aclnnInplaceAddRmsNorm");
  }

  std::int64_t row_offset(std::int64_t row, const Tensor::Strides &strides) const {
    std::int64_t offset = 0;
    for (auto axis = static_cast<std::int64_t>(shape_.size()) - 2; axis >= 0; --axis) {
      const auto extent = static_cast<std::int64_t>(shape_[axis]);
      offset += (row % extent) * static_cast<std::int64_t>(strides[axis]);
      row /= extent;
    }
    return offset;
  }

  template <bool Pack>
  void copy_rows(void *packed, void *original, const Tensor::Strides &strides,
                 aclrtStream stream) const {
    for (std::int64_t row = 0; row < static_cast<std::int64_t>(rows_); ++row) {
      auto *compact = static_cast<std::uint8_t *>(packed) + row * row_bytes_;
      auto *strided = static_cast<std::uint8_t *>(original) +
                      row_offset(row, strides) * element_bytes_;
      copy_status(aclrtMemcpyAsync(Pack ? compact : strided, row_bytes_,
                                 Pack ? strided : compact, row_bytes_,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, stream),
                  "copy fused RMSNorm row");
    }
  }

  Tensor::Shape shape_;
  Tensor::Strides input_strides_, residual_strides_;
  std::size_t width_, rows_, element_bytes_, row_bytes_;
  bool staged_input_, staged_residual_;
  void *unit_weight_ = nullptr;
  // AclTensorCache::get ignores the return code on rebinding. Keep the
  // borrowed pointer from the first bind and check every subsequent update
  // before passing the descriptor to CANN.
  struct Operand {
    AclTensorCache cache;
    aclTensor *bound = nullptr;

    aclTensor *get(void *address) {
      if (bound)
        check(aclSetRawTensorAddr(bound, address), "rebind fused RMSNorm operand");
      else
        bound = cache.get(address);
      if (!bound)
        throw std::runtime_error("Ascend fused RMSNorm could not bind an operand");
      return bound;
    }

    void release(bool destroy) {
      if (destroy)
        cache.destroy();
      else
        cache.release();
      bound = nullptr;
    }
  };
  mutable Operand input_, residual_, weight_;
  std::vector<int64_t> rstd_shape_;
  mutable aclTensor *rstd_ = nullptr;
  mutable aclOpExecutor *executor_ = nullptr;
  mutable std::uint64_t workspace_bytes_ = 0;
  std::conditional_t<Owned, std::optional<RoundedResidualRms>, std::nullptr_t> rounded_{};
};

} // namespace infini::ops::ascend::aclnn

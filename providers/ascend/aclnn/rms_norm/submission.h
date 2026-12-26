#pragma once

#include <infini/ops/runtime.h>
#include "../common/status.h"
#include "aclnn/aclnn_base.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_cast.h"
#include "aclnnop/aclnn_rms_norm.h"

#include <cassert>
#include <limits>
#include <utility>
#include <vector>

namespace infini::ops::ascend::aclnn {

struct RmsRows {
  Tensor::Shape shape;
  Tensor::Strides strides;
};

// Preserve the fixed ACLNN sequence: prepare using metadata, rebind data,
// optionally promote the weight, normalize, then unpack staged output.
struct NativeBackend;

// FrozenLifetime retains the Tensor recipe's allocation/release ordering and
// leaves dead-runtime caches to their guarded destructors.
template <bool Checked, bool CoalesceRows = false, class Backend = NativeBackend,
          bool FrozenLifetime = false>
class RmsNormSubmission {
  using TensorCache = typename Backend::TensorCache;
public:
  RmsNormSubmission(const Tensor &input, const Tensor &weight, const Tensor &out,
                    float eps, RmsRows input_rows, RmsRows output_rows)
      : input_rows_(std::move(input_rows)), output_rows_(std::move(output_rows)),
        width_(out.size(-1)), rows_(input.numel() / width_),
        element_bytes_(kDataTypeToSize.at(input.dtype())), row_bytes_(width_ * element_bytes_),
        tensor_bytes_(rows_ * row_bytes_), rstd_bytes_(rows_ * sizeof(float)),
        staged_input_(!input.IsContiguous()), staged_output_(!out.IsContiguous()),
        cast_weight_(input.dtype() != weight.dtype() && weight.dtype() != DataType::kFloat32),
        weight_(weight) {
    if constexpr (CoalesceRows) {
      coalesce_input_ = staged_input_ && packed_rows(input);
      // Checked plans can stage a dense output on a later exact-alias binding.
      coalesce_output_ = (Checked || staged_output_) && packed_rows(out);
    }
    const std::vector<int64_t> input_shape(input.shape().begin(), input.shape().end());
    const std::vector<int64_t> output_shape(out.shape().begin(), out.shape().end());
    input_ = staged_input_ ? TensorCache(input_shape, Backend::acl_dtype(input.dtype()), nullptr)
                           : TensorCache(input);
    output_ = staged_output_ ? TensorCache(output_shape, Backend::acl_dtype(out.dtype()), nullptr)
                             : TensorCache(out);
    if constexpr (FrozenLifetime)
      prepare_weight_storage();
    rstd_shape_.assign(input_shape.begin(), input_shape.end() - 1);
    rstd_strides_.resize(rstd_shape_.size());
    int64_t stride = 1;
    for (auto axis = rstd_shape_.size(); axis != 0; --axis) {
      rstd_strides_[axis - 1] = stride;
      stride *= rstd_shape_[axis - 1];
    }
    if constexpr (Checked) {
      try {
        prepare(eps);
      } catch (...) {
        release(true);
        throw;
      }
    } else {
      prepare(eps);
    }
  }

  ~RmsNormSubmission() {
    if constexpr (!Checked) {
      const bool alive = Backend::runtime_alive();
      if (alive || !FrozenLifetime)
        release(alive);
    }
  }

  void release(bool runtime_alive) {
    bool destroy = false;
    if constexpr (Checked) {
      const bool norm_released = runtime_alive &&
          (!executor_ || aclDestroyAclOpExecutor(executor_) == ACL_SUCCESS);
      const bool cast_released = runtime_alive &&
          (!cast_executor_ || aclDestroyAclOpExecutor(cast_executor_) == ACL_SUCCESS);
      destroy = norm_released && cast_released;
    }
    for (auto *descriptor : {&input_, FrozenLifetime ? &weight_ : &output_,
                             FrozenLifetime ? &output_ : &weight_, &promoted_weight_}) {
      if (destroy)
        descriptor->destroy();
      else
        descriptor->release();
    }
    if (destroy && rstd_)
      aclDestroyTensor(rstd_);
    if ((Checked ? destroy : runtime_alive) && promoted_weight_address_)
      aclrtFree(promoted_weight_address_);
  }

  void run(aclrtStream stream, const Tensor &input, const Tensor &weight,
           const Tensor &out) const {
    auto *input_address = const_cast<void *>(input.data());
    auto *output_address = const_cast<void *>(out.data());
    if (staged_input_) {
      auto *staging = Backend::workspace(stream, tensor_bytes_, "rms_norm_input").buf;
      copy_rows<true>(staging, input_address, input_rows_, stream, coalesce_input_);
      input_address = staging;
    }
    bool stage_output = staged_output_;
    if constexpr (Checked)
      stage_output = stage_output || input_address == output_address;
    if (stage_output)
      output_address = Backend::workspace(stream, tensor_bytes_, "rms_norm_output").buf;

    auto *input_desc = input_.get(input_address);
    auto *output_desc = output_.get(output_address);
    auto *weight_address = const_cast<void *>(weight.data());
    auto *weight_desc = weight_.get(weight_address);
    if (cast_weight_) {
      auto *promoted = promoted_weight_.get(promoted_weight_address_);
      vendor_status(AclSetTensorAddr(cast_executor_, 0, weight_desc, weight_address),
                    "bind RMSNorm weight conversion source");
      vendor_status(AclSetTensorAddr(cast_executor_, 1, promoted, promoted_weight_address_),
                    "bind RMSNorm weight conversion output");
      auto &arena = Backend::workspace(stream, cast_bytes_);
      vendor_status(aclnnCast(arena.buf, cast_bytes_, cast_executor_, stream),
                    "convert RMSNorm weight to FP32");
      weight_desc = promoted;
      weight_address = promoted_weight_address_;
    }

    auto &arena = Backend::workspace(stream, norm_bytes_ + rstd_bytes_, "rms_norm");
    if constexpr (Checked) {
      if (!arena.buf)
        throw std::runtime_error("Ascend RMSNorm could not allocate workspace");
    }
    auto *rstd_address = static_cast<std::uint8_t *>(arena.buf) + norm_bytes_;
    vendor_status(aclSetRawTensorAddr(rstd_, rstd_address), "bind RMSNorm rstd descriptor");
    vendor_status(AclSetTensorAddr(executor_, 0, input_desc, input_address), "bind RMSNorm input");
    vendor_status(AclSetTensorAddr(executor_, 1, weight_desc, weight_address), "bind RMSNorm weight");
    vendor_status(AclSetTensorAddr(executor_, 2, output_desc, output_address), "bind RMSNorm output");
    vendor_status(AclSetTensorAddr(executor_, 3, rstd_, rstd_address), "bind RMSNorm rstd");
    vendor_status(aclnnRmsNorm(arena.buf, norm_bytes_, executor_, stream), "aclnnRmsNorm");
    if (stage_output)
      copy_rows<false>(output_address, const_cast<void *>(out.data()), output_rows_,
                       stream, coalesce_output_);
  }

private:
  static void vendor_status([[maybe_unused]] int status, [[maybe_unused]] const char *operation) {
    if constexpr (Checked)
      check(status, operation);
  }

  static void copy_status([[maybe_unused]] int status, [[maybe_unused]] const char *operation) {
    if constexpr (Checked)
      check(status, operation);
    else
      assert(status == ACL_SUCCESS && operation);
  }

  static void mark_repeatable(aclOpExecutor *executor) {
    if constexpr (Checked) {
      if (!executor)
        throw std::runtime_error("Ascend RMSNorm workspace query returned no executor");
    }
    vendor_status(aclSetAclOpExecutorRepeatable(executor), "enable ACLNN RMSNorm executor reuse");
  }

  void prepare_weight_storage() {
    if (cast_weight_) {
      copy_status(aclrtMalloc(&promoted_weight_address_, width_ * sizeof(float),
                              ACL_MEM_MALLOC_NORMAL_ONLY),
                  "allocate RMSNorm promoted weight");
      promoted_weight_ = TensorCache({static_cast<int64_t>(width_)}, ACL_FLOAT,
                                        promoted_weight_address_);
    }
  }

  void prepare(float eps) {
    if constexpr (!FrozenLifetime)
      prepare_weight_storage();
    auto *input = input_.get(nullptr);
    auto *out = output_.get(nullptr);
    auto *weight = weight_.get(nullptr);
    if (cast_weight_) {
      auto *promoted = promoted_weight_.get(promoted_weight_address_);
      vendor_status(aclnnCastGetWorkspaceSize(weight, ACL_FLOAT, promoted, &cast_bytes_,
                                              &cast_executor_),
                    "query RMSNorm weight conversion workspace");
      mark_repeatable(cast_executor_);
      weight = promoted;
    }
    const auto rank = static_cast<int64_t>(rstd_shape_.size());
    rstd_ = aclCreateTensor(rstd_shape_.data(), rank, ACL_FLOAT, rstd_strides_.data(),
                           0, ACL_FORMAT_ND, rstd_shape_.data(), rank, nullptr);
    if constexpr (Checked) {
      if (!input || !out || !weight || !rstd_)
        throw std::runtime_error("Ascend RMSNorm could not create its descriptors");
    }
    vendor_status(aclnnRmsNormGetWorkspaceSize(input, weight, eps, out, rstd_,
                                               &norm_bytes_, &executor_),
                  "query ACLNN RMSNorm workspace");
    mark_repeatable(executor_);
  }

  static bool packed_rows(const Tensor &tensor) {
    const auto &shape = tensor.shape();
    const auto &strides = tensor.strides();
    if (shape.size() < 2 || shape.back() == 0 || strides.back() != 1)
      return false;
    std::uint64_t expected = shape.back();
    for (auto remaining = shape.size() - 1; remaining != 0; --remaining) {
      const auto axis = remaining - 1;
      const std::uint64_t extent = shape[axis];
      if (!extent)
        return false;
      if (extent == 1)
        continue;
      const auto stride = strides[axis];
      if (stride <= 0 || static_cast<std::uint64_t>(stride) != expected ||
          expected > std::numeric_limits<std::uint64_t>::max() / extent)
        return false;
      expected *= extent;
    }
    return true;
  }

  static std::int64_t row_offset(std::int64_t row, const RmsRows &layout) {
    std::int64_t offset = 0;
    for (auto axis = static_cast<std::int64_t>(layout.shape.size()) - 2; axis >= 0; --axis) {
      const auto extent = static_cast<std::int64_t>(layout.shape[axis]);
      offset += (row % extent) * static_cast<std::int64_t>(layout.strides[axis]);
      row /= extent;
    }
    return offset;
  }

  template <bool Pack>
  void copy_rows(void *packed, void *original, const RmsRows &layout, aclrtStream stream,
                 [[maybe_unused]] bool coalesce) const {
    if constexpr (CoalesceRows) {
      const auto a = reinterpret_cast<std::uintptr_t>(packed);
      const auto b = reinterpret_cast<std::uintptr_t>(original);
      if (coalesce && (a < b ? b - a : a - b) >= tensor_bytes_) {
        copy_status(aclrtMemcpyAsync(Pack ? packed : original, tensor_bytes_,
                                   Pack ? original : packed, tensor_bytes_,
                                   ACL_MEMCPY_DEVICE_TO_DEVICE, stream),
                    "copy contiguous RMSNorm rows");
        return;
      }
    }
    for (std::int64_t row = 0; row < static_cast<std::int64_t>(rows_); ++row) {
      auto *flat = static_cast<std::uint8_t *>(packed) + row * row_bytes_;
      auto *strided = static_cast<std::uint8_t *>(original) +
                      row_offset(row, layout) * element_bytes_;
      copy_status(aclrtMemcpyAsync(Pack ? flat : strided, row_bytes_,
                                 Pack ? strided : flat, row_bytes_,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, stream),
                  "copy RMSNorm row");
    }
  }

  RmsRows input_rows_, output_rows_;
  std::size_t width_, rows_, element_bytes_, row_bytes_, tensor_bytes_, rstd_bytes_;
  bool staged_input_, staged_output_, cast_weight_;
  bool coalesce_input_ = false, coalesce_output_ = false;
  mutable TensorCache input_, output_, weight_, promoted_weight_;
  void *promoted_weight_address_ = nullptr;
  std::vector<int64_t> rstd_shape_, rstd_strides_;
  aclTensor *rstd_ = nullptr;
  aclOpExecutor *cast_executor_ = nullptr, *executor_ = nullptr;
  std::uint64_t cast_bytes_ = 0, norm_bytes_ = 0;
};

} // namespace infini::ops::ascend::aclnn

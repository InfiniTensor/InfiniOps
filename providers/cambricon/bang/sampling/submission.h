// Ported from the Cambricon sampling route in InfiniOps 1ca4777 (MIT).
#pragma once

#include <infini/ops/runtime.h>

#include "launch.h"
#include "dispatcher.h"
#include "native/cambricon/common.h"
#include "native/cambricon/cnrt_utils.h"
#include "native/cambricon/data_type_.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace infini::ops::cambricon {

template <bool CheckedIndices> class SamplingSubmission {
public:
  SamplingSubmission(const Tensor &logits, const Tensor &out)
      : rows_(out.size(0)), vocab_(logits.size(1)), source_rows_(logits.size(0)),
        top_k_device_(cnrt_utils::AllocateDeviceBuffer(rows_ * sizeof(std::int32_t))),
        top_p_device_(cnrt_utils::AllocateDeviceBuffer(rows_ * sizeof(float))),
        indices_device_(cnrt_utils::AllocateDeviceBuffer(rows_ * sizeof(std::int32_t))) {
    cnrt_utils::GetLaunchConfig(logits.device(), &cores_, &clusters_);
  }

  void run(cnrtQueue_t queue, const Tensor &logits, const Tensor &top_k, const Tensor &top_p,
           const std::optional<Tensor> &indices, bool joint, std::optional<std::int64_t> seed,
           std::optional<std::int64_t> offset, const Tensor &out) const {
    if (rows_ == 0)
      return;
    prepare_controls(top_k, top_p, indices);

    const auto live_seed = static_cast<std::uint64_t>(
        seed.value_or(static_cast<std::int64_t>(std::random_device{}())));
    const auto live_offset = static_cast<std::uint64_t>(offset.value_or(0));
    const auto fold = [](std::uint64_t value) {
      return static_cast<std::uint32_t>(value) ^ static_cast<std::uint32_t>(value >> 32);
    };
    using Logits = List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>;
    using Indices = List<DataType::kInt32, DataType::kInt64>;
    DispatchFunc<Device::Type::kCambricon, Logits, Indices>(
        {logits.dtype(), out.dtype()},
        [&](auto logit_tag, auto index_tag) {
          using T = typename decltype(logit_tag)::type;
          using Index = typename decltype(index_tag)::type;
          TopKTopPSamplingFromLogitsUnion<T, Index>(
              queue, cores_, clusters_, static_cast<const T *>(logits.data()),
              static_cast<const std::int32_t *>(top_k_device_.get()),
              static_cast<const float *>(top_p_device_.get()),
              static_cast<const std::int32_t *>(indices_device_.get()), indices.has_value(),
              joint, static_cast<Index *>(const_cast<void *>(out.data())),
              static_cast<std::int32_t>(rows_), static_cast<std::int32_t>(vocab_),
              fold(live_seed), fold(live_offset));
        },
        "CambriconTopKTopPSamplingFromLogits::operator()");
  }

private:
  static std::int64_t read_integer(const Tensor &tensor, Tensor::Size row) {
    const auto offset = row * tensor.stride(0);
    return tensor.dtype() == DataType::kInt32
               ? static_cast<const std::int32_t *>(tensor.data())[offset]
               : static_cast<const std::int64_t *>(tensor.data())[offset];
  }

  static double read_float(const Tensor &tensor, Tensor::Size row) {
    const auto offset = row * tensor.stride(0);
    switch (tensor.dtype()) {
      case DataType::kFloat16:
        return static_cast<const Float16 *>(tensor.data())[offset].ToFloat();
      case DataType::kBFloat16:
        return static_cast<const BFloat16 *>(tensor.data())[offset].ToFloat();
      case DataType::kFloat32:
        return static_cast<const float *>(tensor.data())[offset];
      case DataType::kFloat64:
        return static_cast<const double *>(tensor.data())[offset];
      default:
        assert(false && "`TopKTopPSamplingFromLogits` received unsupported top_p dtype.");
        return 1.0;
    }
  }

  void prepare_controls(const Tensor &top_k, const Tensor &top_p,
                        const std::optional<Tensor> &indices) const {
    std::vector<std::int32_t> k_values(rows_);
    std::vector<float> p_values(rows_);
    for (Tensor::Size row = 0; row < rows_; ++row) {
      const auto k = read_integer(top_k, row);
      k_values[row] = k <= 0 || static_cast<Tensor::Size>(k) > vocab_
                          ? static_cast<std::int32_t>(vocab_) : static_cast<std::int32_t>(k);
      const auto p = read_float(top_p, row);
      p_values[row] = p <= 0.0 || p > 1.0
                          ? 1.0F
                          : static_cast<float>(std::max(p, double(std::numeric_limits<float>::min())));
    }
    CNRT_CHECK(cnrtMemcpy(top_k_device_.get(), k_values.data(),
                          k_values.size() * sizeof(std::int32_t), cnrtMemcpyHostToDev));
    CNRT_CHECK(cnrtMemcpy(top_p_device_.get(), p_values.data(),
                          p_values.size() * sizeof(float), cnrtMemcpyHostToDev));
    if (!indices)
      return;

    std::vector<std::int64_t> rows(rows_);
    if (indices->device().type() == Device::Type::kCpu) {
      for (Tensor::Size row = 0; row < rows_; ++row)
        rows[row] = read_integer(*indices, row);
    } else if (indices->dtype() == DataType::kInt32) {
      std::vector<std::int32_t> source(rows_);
      CNRT_CHECK(cnrtMemcpy(source.data(), const_cast<void *>(indices->data()),
                            source.size() * sizeof(std::int32_t), cnrtMemcpyDevToHost));
      std::copy(source.begin(), source.end(), rows.begin());
    } else {
      CNRT_CHECK(cnrtMemcpy(rows.data(), const_cast<void *>(indices->data()),
                            rows.size() * sizeof(std::int64_t), cnrtMemcpyDevToHost));
    }
    std::vector<std::int32_t> normalized(rows_);
    for (Tensor::Size row = 0; row < rows_; ++row) {
      [[maybe_unused]] const bool valid = rows[row] >= 0 &&
                                           static_cast<Tensor::Size>(rows[row]) < source_rows_;
      if constexpr (CheckedIndices) {
        if (!valid)
          throw std::invalid_argument("Cambricon sampling row index is out of range");
      } else {
        assert(valid && "The Cambricon `TopKTopPSamplingFromLogits` provider received an out-of-range index.");
      }
      normalized[row] = static_cast<std::int32_t>(rows[row]);
    }
    CNRT_CHECK(cnrtMemcpy(indices_device_.get(), normalized.data(),
                          normalized.size() * sizeof(std::int32_t), cnrtMemcpyHostToDev));
  }

  Tensor::Size rows_, vocab_, source_rows_;
  cnrt_utils::DeviceBuffer top_k_device_, top_p_device_, indices_device_;
  int cores_ = 0;
  int clusters_ = 0;
};

} // namespace infini::ops::cambricon

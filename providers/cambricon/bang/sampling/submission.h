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
  SamplingSubmission(const Tensor &logits, const Tensor &out, const Context *context = nullptr)
      : rows_(out.size(0)), vocab_(logits.size(1)), source_rows_(logits.size(0)) {
    if (rows_) (void)controls(context);
    cnrt_utils::GetLaunchConfig(logits.device(), &cores_, &clusters_);
  }

  void run(cnrtQueue_t queue, const Tensor &logits, const Tensor &top_k, const Tensor &top_p,
           const std::optional<Tensor> &indices, bool joint, std::optional<std::int64_t> seed,
           std::optional<std::int64_t> offset, const Tensor &out,
           const Context *context = nullptr) const {
    if (rows_ == 0)
      return;
    const auto buffers = controls(context);
    // Control conversion uses blocking host copies. Honor pending RT handoffs
    // and complete previous reads of the reused slot before overwriting it.
    if (buffers.managed) CNRT_CHECK(cnrtQueueSync(queue));
    prepare_controls(top_k, top_p, indices, buffers);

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
              static_cast<const std::int32_t *>(buffers.k),
              static_cast<const float *>(buffers.p),
              static_cast<const std::int32_t *>(buffers.indices), indices.has_value(),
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

  struct Controls {
    void *k, *p, *indices;
    bool managed;
  };
  struct NativeControls {
    explicit NativeControls(std::size_t rows)
        : k(cnrt_utils::AllocateDeviceBuffer(rows * sizeof(std::int32_t))),
          p(cnrt_utils::AllocateDeviceBuffer(rows * sizeof(float))),
          indices(cnrt_utils::AllocateDeviceBuffer(rows * sizeof(std::int32_t))) {}
    cnrt_utils::DeviceBuffer k, p, indices;
  };

  Controls controls(const Context *context) const {
    // The launch domain limits the row count to INT32_MAX.
    constexpr std::size_t alignment = 128;
    const auto pitch = (rows_ * sizeof(std::int32_t) + alignment - 1) & ~(alignment - 1);
    if (context && rows_ && scratch_.bind(*context, pitch * 3, alignment)) {
      auto *data = static_cast<std::byte *>(scratch_.data());
      return {data, data + pitch, data + 2 * pitch, true};
    }
    if (!native_) native_.emplace(rows_);
    return {native_->k.get(), native_->p.get(), native_->indices.get(), false};
  }

  void prepare_controls(const Tensor &top_k, const Tensor &top_p,
                        const std::optional<Tensor> &indices, const Controls &buffers) const {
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
    CNRT_CHECK(cnrtMemcpy(buffers.k, k_values.data(),
                          k_values.size() * sizeof(std::int32_t), cnrtMemcpyHostToDev));
    CNRT_CHECK(cnrtMemcpy(buffers.p, p_values.data(),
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
    CNRT_CHECK(cnrtMemcpy(buffers.indices, normalized.data(),
                          normalized.size() * sizeof(std::int32_t), cnrtMemcpyHostToDev));
  }

  Tensor::Size rows_, vocab_, source_rows_;
  mutable PlanScratch scratch_;
  mutable std::optional<NativeControls> native_;
  int cores_ = 0;
  int clusters_ = 0;
};

} // namespace infini::ops::cambricon

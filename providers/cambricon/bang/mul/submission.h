#pragma once

#include "launch.h"
#include "../common/rows.h"
#include <infini/ops/runtime.h>

#include "dispatcher.h"
#include "native/cambricon/data_type_.h"

namespace infini::ops::cambricon {

struct MulLayout {
  const Tensor::Shape &out_shape;
  const Tensor::Strides &out_strides, &input_strides, &other_strides;
  std::size_t elements;
  bool fast_path, out_contiguous;
};

void multiply_pitched(cnrtQueue_t queue, cnrtDim3_t grid, Rows rows, bool bf16,
                      const void *lhs, const void *rhs, void *out, bool scalar_rhs);

class MulSubmission {
public:
  explicit MulSubmission(Device device, bool checked = false) {
    const auto clusters = cnrtDeviceGetAttribute(&cluster_count_, cnrtAttrClusterCount, device.index());
    const auto cores = cnrtDeviceGetAttribute(&core_per_cluster_, cnrtAttrMcorePerCluster, device.index());
    if (checked && (clusters != cnrtSuccess || cores != cnrtSuccess ||
                    cluster_count_ <= 0 || core_per_cluster_ <= 0))
      throw std::runtime_error("invalid Mul launch geometry");
  }

  static bool is_row_layout(const MulLayout &layout) {
    return layout.out_shape.size() == 2 && layout.out_strides[1] == 1 &&
           layout.input_strides[1] == 1 && layout.other_strides[1] == 1;
  }

  // Broadcast strides are already normalized. Leading singleton axes
  // contribute no offset, so only the two trailing strides need staging.
  static bool can_multiply_pitched(const MulLayout &layout, DataType type) {
    if ((type != DataType::kFloat32 && type != DataType::kBFloat16) ||
        layout.fast_path || is_row_layout(layout) || layout.out_shape.size() < 2)
      return false;
    const auto row = layout.out_shape.size() - 2;
    for (std::size_t d = 0; d < row; ++d)
      if (layout.out_shape[d] != 1) return false;
    const auto x = layout.input_strides.back(), y = layout.other_strides.back();
    return layout.out_strides.back() == 1 && layout.out_strides[row] > 0 &&
           layout.input_strides[row] >= 0 && layout.other_strides[row] >= 0 &&
           ((x == 1 && (y == 0 || y == 1)) || (x == 0 && y == 1));
  }

  static std::size_t workspace_size_in_bytes(std::size_t rank) {
    return rank * (sizeof(std::size_t) + 3 * sizeof(std::ptrdiff_t));
  }

  template <bool Packed = false>
  void run(void *stream, void *workspace, const MulLayout &layout, DataType out_type,
           const void *input, const void *other, void *out) const {
    if (layout.elements == 0)
      return;
    if constexpr (Packed) {
      if (can_multiply_pitched(layout, out_type)) {
        const auto row = layout.out_shape.size() - 2;
        const bool swap = layout.input_strides.back() == 0;
        const auto &lhs = swap ? layout.other_strides : layout.input_strides;
        const auto &rhs = swap ? layout.input_strides : layout.other_strides;
        const cnrtDim3_t grid{static_cast<unsigned>(core_per_cluster_),
                              static_cast<unsigned>(cluster_count_), 1};
        return multiply_pitched(static_cast<cnrtQueue_t>(stream), grid,
            {layout.out_shape[row], layout.out_shape.back(), layout.out_strides[row],
             lhs[row], rhs[row]}, out_type == DataType::kBFloat16,
            swap ? other : input, swap ? input : other, out, rhs.back() == 0);
      }
    }
    using Types = List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32,
                       DataType::kInt16, DataType::kInt32, DataType::kInt64,
                       DataType::kUInt16, DataType::kUInt32, DataType::kUInt64>;
    DispatchFunc<Device::Type::kCambricon, Types>(
        out_type,
        [&](auto tag) {
          using T = typename decltype(tag)::type;
          if constexpr (Packed) {
            if (!layout.fast_path && is_row_layout(layout)) {
              const cnrtDim3_t grid{static_cast<unsigned>(core_per_cluster_),
                                    static_cast<unsigned>(cluster_count_), 1};
              return multiply_rows<T>(static_cast<cnrtQueue_t>(stream), grid,
                  {layout.out_shape[0], layout.out_shape[1], layout.out_strides[0],
                   layout.input_strides[0], layout.other_strides[0]}, input, other, out);
            }
          }
          MulUnion<T>(workspace, static_cast<cnrtQueue_t>(stream), core_per_cluster_,
                      cluster_count_, static_cast<const T *>(input), static_cast<const T *>(other),
                      static_cast<T *>(out), layout.out_shape.data(), layout.input_strides.data(),
                      layout.other_strides.data(), layout.out_strides.data(), layout.elements,
                      Packed && layout.fast_path ? 0 : static_cast<int>(layout.out_shape.size()), layout.fast_path,
                      layout.out_contiguous);
        },
        "CambriconMul::operator()");
  }

private:
  int core_per_cluster_ = 0;
  int cluster_count_ = 0;
};

} // namespace infini::ops::cambricon

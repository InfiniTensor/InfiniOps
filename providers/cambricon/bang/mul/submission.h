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

  static std::size_t workspace_size_in_bytes(std::size_t rank) {
    return rank * (sizeof(std::size_t) + 3 * sizeof(std::ptrdiff_t));
  }

  template <bool Packed = false>
  void run(void *stream, void *workspace, const MulLayout &layout, DataType out_type,
           const void *input, const void *other, void *out) const {
    if (layout.elements == 0)
      return;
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

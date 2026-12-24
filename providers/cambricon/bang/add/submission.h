#pragma once

#include "launch.h"
#include <infini/ops/runtime.h>
#include <stdexcept>

#include "dispatcher.h"
#include "native/cambricon/data_type_.h"

namespace infini::ops::cambricon {

struct AddLayout {
  const Tensor::Shape &out_shape, &input_shape, &other_shape;
  const Tensor::Strides &out_strides, &input_strides, &other_strides;
  std::size_t elements;
  bool fast_path, out_contiguous;
};

class AddSubmission {
public:
  explicit AddSubmission(Device device) {
    if (cnrtDeviceGetAttribute(&cluster_count_, cnrtAttrClusterCount, device.index()) != cnrtSuccess ||
        cnrtDeviceGetAttribute(&core_per_cluster_, cnrtAttrMcorePerCluster, device.index()) != cnrtSuccess ||
        cluster_count_ <= 0 || core_per_cluster_ <= 0)
      throw std::runtime_error("cannot query Cambricon Add launch geometry");
  }

  static std::size_t workspace_size_in_bytes(std::size_t rank) {
    return rank * (3 * sizeof(std::size_t) + 3 * sizeof(std::ptrdiff_t));
  }

  // Only Add normalizes both inputs to the output rank with broadcast
  // strides. The legacy entry below keeps its original workspace and layout.
  static bool can_pack(std::size_t rank, bool dense) {
    return dense || rank <= kAddPackedRank;
  }

  static AddMapping pack(const AddLayout &layout) {
    if (!can_pack(layout.out_shape.size(), layout.fast_path))
      throw std::invalid_argument("Cambricon Add layout exceeds packed rank");
    AddMapping mapping;
    if (!layout.fast_path) {
      mapping.rank = static_cast<int>(layout.out_shape.size());
      mapping.out_contiguous = layout.out_contiguous;
      for (int axis = 0; axis < mapping.rank; ++axis) {
        mapping.shape[axis] = layout.out_shape[axis];
        mapping.out[axis] = layout.out_strides[axis];
        mapping.input[axis] = layout.input_strides[axis];
        mapping.other[axis] = layout.other_strides[axis];
      }
    }
    return mapping;
  }

  void run_normalized(void *stream, void *workspace, const AddLayout &layout, DataType out_type,
                      const void *input, const void *other, void *out, double alpha) const {
    if (!layout.elements) return;
    if (!can_pack(layout.out_shape.size(), layout.fast_path)) {
      if (const auto prior = cnrtGetLastError(); prior != cnrtSuccess)
        throw std::runtime_error(cnrtGetErrorStr(prior));
      run(stream, workspace, layout, out_type, input, other, out, alpha);
      if (const auto status = cnrtGetLastError(); status != cnrtSuccess)
        throw std::runtime_error(cnrtGetErrorStr(status));
      return;
    }

    const auto mapping = pack(layout);
    DispatchFunc<Device::Type::kCambricon, Types>(
        {out_type},
        [&](auto tag) {
          using T = typename decltype(tag)::type;
          AddMappedUnion<T>(core_per_cluster_, cluster_count_, static_cast<cnrtQueue_t>(stream),
                            input, other, out, layout.elements, mapping, layout.fast_path, alpha);
        },
        "Cambricon normalized Add - output dispatch");
  }

  void run(void *stream, void *workspace, const AddLayout &layout, DataType out_type,
           const void *input, const void *other, void *out, double alpha) const {
    const auto queue = static_cast<cnrtQueue_t>(stream);
    DispatchFunc<Device::Type::kCambricon, Types>(
        {out_type},
        [&](auto tag) {
          using T = typename decltype(tag)::type;
          AddUnion<T>(workspace, core_per_cluster_, cluster_count_, queue, input,
                      other, out, layout.out_shape.data(), layout.out_strides.data(),
                      layout.input_shape.data(), layout.input_strides.data(),
                      layout.other_shape.data(), layout.other_strides.data(), layout.elements,
                      static_cast<int>(layout.out_shape.size()), layout.fast_path,
                      layout.out_contiguous, alpha);
        },
        "CambriconAdd::operator() - output dispatch");
  }

private:
  using Types = List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32,
                     DataType::kInt32, DataType::kInt64>;
  int core_per_cluster_ = 0;
  int cluster_count_ = 0;
};

} // namespace infini::ops::cambricon

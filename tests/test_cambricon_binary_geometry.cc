#include "cambricon/bang/common/binary_geometry.h"

#include <stdexcept>

using namespace infini::ops;
using cambricon::BinaryGeometry;

int main() {
  const Device device(Device::Type::kCpu);
  const Tensor dense(nullptr, {2, 3}, DataType::kFloat32, device, {3, 1});
  const Tensor pitched(nullptr, {2, 3}, DataType::kFloat32, device, {5, 1});
  const Tensor row(nullptr, {3}, DataType::kFloat32, device, {1});
  const Tensor column(nullptr, {2, 1}, DataType::kFloat32, device, {1, 1});
  const BinaryGeometry broadcast(row, column, dense);
  if (broadcast.fast_path || broadcast.input_strides != Tensor::Strides{0, 1} ||
      broadcast.other_strides != Tensor::Strides{1, 0})
    throw std::runtime_error("broadcast layout must retain its zero strides");
  if (!BinaryGeometry(dense, dense, dense).fast_path ||
      BinaryGeometry(pitched, dense, dense).fast_path ||
      BinaryGeometry(dense, pitched, dense).fast_path ||
      BinaryGeometry(dense, dense, pitched).fast_path)
    throw std::runtime_error("linear BANG indexing requires three contiguous arrays");

  // Legacy Add has output-sized stored shapes even for broadcast inputs.
  // Legacy Mul uses live shape views alongside its prepared flags.
  const Tensor::Shape shape(dense.shape());
  if (!BinaryGeometry::linear(shape, shape, shape, true, true, true) ||
      BinaryGeometry::linear(shape, shape, shape, false, true, true) ||
      BinaryGeometry::linear(dense.shape(), row.shape(), dense.shape(), true, true, true))
    throw std::runtime_error("legacy BANG broadcast must not use linear indexing");
}

#pragma once
#include "bridge.hpp"
#include "tensor.h"
namespace infini::ops::mars::dspark::bridge {
inline View pack(Tensor t) {
  if (t.device().type() != Device::Type::kMars || t.ndim() > 5 || !t.data())
    throw std::invalid_argument("invalid Mars tensor");
  View v{t.data(), t.device().index(), 0, int(t.ndim())};
  switch (t.dtype()) {
    case DataType::kFloat32:
      v.type = 0;
      break;
    case DataType::kBFloat16:
      v.type = 1;
      break;
    case DataType::kInt8:
      v.type = 2;
      break;
    case DataType::kInt32:
      v.type = 3;
      break;
    case DataType::kInt64:
      v.type = 4;
      break;
    case DataType::kFloat16:
      v.type = 5;
      break;
    default:
      throw std::invalid_argument("unsupported DSpark dtype");
  }
  for (int i = 0; i < v.ndim; i++) {
    v.shape[i] = t.size(i);
    v.stride[i] = t.stride(i);
  }
  return v;
}
inline List pack(const std::vector<Tensor>& ts) {
  List v;
  v.reserve(ts.size());
  for (auto t : ts) v.push_back(pack(t));
  return v;
}
}  // namespace infini::ops::mars::dspark::bridge

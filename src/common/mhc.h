#ifndef INFINI_OPS_COMMON_MHC_H_
#define INFINI_OPS_COMMON_MHC_H_

#include <cassert>
#include <initializer_list>

#include "data_type.h"
#include "device.h"
#include "tensor.h"

namespace infini::ops::mhc_detail {

inline void CheckTensor(const Tensor tensor, DataType dtype,
                        const Tensor::Shape& shape, Device device) {
  assert(tensor.dtype() == dtype && tensor.shape() == shape &&
         tensor.device() == device && tensor.IsContiguous() &&
         "mHC requires matching contiguous tensor metadata.");
}

// Outputs are caller-owned, disjoint from inputs and from each other.
inline void CheckDisjoint(const Tensor out,
                          std::initializer_list<Tensor> tensors) {
#ifndef NDEBUG
  const auto begin = reinterpret_cast<uintptr_t>(out.data());
  const auto end = begin + out.numel() * kDataTypeToSize.at(out.dtype());
  for (const auto tensor : tensors) {
    const auto other = reinterpret_cast<uintptr_t>(tensor.data());
    assert(
        !(out.numel() && tensor.numel() &&
          begin < other + tensor.numel() * kDataTypeToSize.at(tensor.dtype()) &&
          other < end) &&
        "mHC tensors must not alias outputs.");
  }
#endif
}

}  // namespace infini::ops::mhc_detail
#endif

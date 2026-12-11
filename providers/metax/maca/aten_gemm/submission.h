#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::metax {

struct AtenGemmView {
  const void *data;
  const Tensor::Shape &shape;
  const Tensor::Strides &strides;
  DataType dtype;
};

template <Device::Type DeviceType>
INFINIOPS_INTERNAL void submit_aten_gemm(int ordinal, AtenGemmView a, AtenGemmView b,
                                        AtenGemmView y, float alpha, float beta,
                                        bool trans_a, bool trans_b);

} // namespace infini::ops::metax

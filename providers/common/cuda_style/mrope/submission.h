// Ported from InfiniOps 1ca4777610d77e9063fffdb975ab35da8466104d, MIT.
#pragma once

#include <infini/ops/runtime.h>
#include "dispatcher.h"
#include "native/cuda/ops/mrope/kernel.cuh"

namespace infini::ops::cuda_style {

template <class Backend>
void launch_mrope(typename Backend::Stream stream, const Tensor &q, const Tensor &k,
                  const Tensor &cos, const Tensor &sin, const Tensor &p,
                  int head, int rot, int st, int sh, int sw, bool interleaved,
                  const Tensor &qo, const Tensor &ko) {
  if (q.size(0) == 0) return;
  DispatchFunc<ConcatType<List<DataType::kFloat32, DataType::kFloat64>,
                          ReducedFloatTypes>,
               List<DataType::kInt32, DataType::kInt64>>(
      {static_cast<int64_t>(q.dtype()), static_cast<int64_t>(p.dtype())},
      [&](auto tag) {
        using T = TypeMapType<Backend::kDeviceType, ListGet<0>(tag)>;
        using P = TypeMapType<Backend::kDeviceType, ListGet<1>(tag)>;
        MropeKernel<Backend::kDeviceType, T, P>
            <<<static_cast<unsigned>(q.size(0)), 256, 0, stream>>>(
                static_cast<T*>(const_cast<void *>(qo.data())),
                static_cast<T*>(const_cast<void *>(ko.data())),
                reinterpret_cast<const T*>(q.data()),
                reinterpret_cast<const T*>(k.data()),
                reinterpret_cast<const T*>(cos.data()),
                reinterpret_cast<const T*>(sin.data()),
                reinterpret_cast<const P*>(p.data()), q.size(1) / head,
                k.size(1) / head, head, rot, qo.stride(0), ko.stride(0),
                q.stride(0), k.stride(0), cos.stride(0), sin.stride(0),
                p.ndim() == 2 ? p.stride(0) : 0, p.stride(-1), cos.size(0),
                st, sh, sw, p.ndim() == 2, interleaved);
      },
      "CudaMrope::operator()");
}

} // namespace infini::ops::cuda_style

#pragma once

#include <infini/ops/runtime.h>
#include "native/cuda/device_buffer.h"
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace infini::ops::metax {
struct CopyGeometry {
  Tensor::Size elements, rank;
  DataType dtype;
  bool input_contiguous, out_contiguous;
  const Tensor::Size *input_shape=nullptr, *out_shape=nullptr;
  const Tensor::Stride *input_strides=nullptr, *out_strides=nullptr;
};

// The frozen ABI uploads two identical shape arrays; the typed ABI uploads one.
// Both policies keep their original allocation and transfer sizes.
template<class Backend, bool DuplicateShape> class CopyExecution {
public:
  CopyExecution(const Tensor &input, const Tensor &out, const char *error)
      : geometry_{out.numel(),out.ndim(),out.dtype(),
                  input.shape()==out.shape() && input.IsContiguous(),out.IsContiguous()} {
    if (!needs_metadata()) return;
    Tensor::Strides strides(out.ndim(),0);
    const auto padding=out.ndim()-input.ndim();
    for(Tensor::Size i=0;i<input.ndim();++i)
      if(input.size(i)!=1)strides[padding+i]=input.stride(i);
    upload(out,strides,error);
  }

  CopyExecution(const Tensor &out, const Tensor::Strides &input_strides,
                bool input_contiguous, const char *error)
      : geometry_{out.numel(),out.ndim(),out.dtype(),input_contiguous,out.IsContiguous()} {
    if(needs_metadata())upload(out,input_strides,error);
  }

  const CopyGeometry &geometry() const {return geometry_;}

private:
  bool needs_metadata() const {
    return geometry_.elements && !(geometry_.input_contiguous && geometry_.out_contiguous);
  }
  void upload(const Tensor &out,const Tensor::Strides &input_strides,const char *error) {
    const auto shape_bytes=geometry_.rank*sizeof(Tensor::Size);
    const auto stride_bytes=geometry_.rank*sizeof(Tensor::Stride);
    constexpr std::size_t copies=DuplicateShape?2:1;
    std::vector<std::byte> host(copies*shape_bytes+2*stride_bytes);
    std::memcpy(host.data(),out.shape().data(),shape_bytes);
    if constexpr(DuplicateShape)std::memcpy(host.data()+shape_bytes,out.shape().data(),shape_bytes);
    std::memcpy(host.data()+copies*shape_bytes,input_strides.data(),stride_bytes);
    std::memcpy(host.data()+copies*shape_bytes+stride_bytes,out.strides().data(),stride_bytes);
    auto *data=metadata_.Allocate(host.size());
    if(Backend::Memcpy(data,host.data(),host.size(),Backend::kMemcpyHostToDevice)!=Backend::kSuccess)
      throw std::runtime_error(error);
    geometry_.input_shape=reinterpret_cast<const Tensor::Size *>(data);
    geometry_.out_shape=reinterpret_cast<const Tensor::Size *>(data+(DuplicateShape?shape_bytes:0));
    geometry_.input_strides=reinterpret_cast<const Tensor::Stride *>(data+copies*shape_bytes);
    geometry_.out_strides=reinterpret_cast<const Tensor::Stride *>(data+copies*shape_bytes+stride_bytes);
  }
  CopyGeometry geometry_;
  CudaDeviceBuffer<Backend> metadata_;
};
} // namespace infini::ops::metax

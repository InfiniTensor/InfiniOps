#pragma once
#include <infini/ops/rules/reduction_axis_v1.h>
namespace infini::ops::rules {
template<unsigned Version,class Args,class Attrs>
Support max_dim(const Context &,const Args &a,const Attrs &attrs,bool require_storage,bool){
 static_assert(Version==1);
 if(a.input.dtype()!=DataType::kFloat32 || a.values.dtype()!=a.input.dtype() || a.indices.dtype()!=DataType::kInt64)
  return Support::No("MaxDim requires FP32 input/values and INT64 indices");
 std::size_t axis=0,elements=0;
 if(!reduction_detail::axis_index(a.input,attrs.dim,axis) || !a.input.size(axis) || !unary_detail::element_count(a.input,elements))
  return Support::No("MaxDim requires a valid nonempty reduction dimension");
 Tensor::Shape shape;
 for(std::size_t i=0;i<a.input.ndim();++i){if(i!=axis)shape.push_back(a.input.size(i));else if(attrs.keepdim)shape.push_back(1);}
 if(a.values.shape()!=shape || a.indices.shape()!=shape)return Support::No("MaxDim output shapes do not match the reduction");
 auto valid=unary_detail::validate_storage(a.input,a.values,require_storage,unary_detail::Aliasing::Disjoint);if(!valid)return valid;
 valid=unary_detail::validate_storage(a.input,a.indices,require_storage,unary_detail::Aliasing::Disjoint);if(!valid)return valid;
 return unary_detail::validate_storage(a.values,a.indices,require_storage,unary_detail::Aliasing::Disjoint);
}
}

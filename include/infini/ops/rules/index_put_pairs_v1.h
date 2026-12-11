#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
namespace infini::ops::rules {
template<unsigned Version,class Args,class Attrs>
Support index_put_pairs(const Context &,const Args &a,const Attrs &,bool require_storage,bool){
 static_assert(Version==1);
 if(a.out.dtype()!=DataType::kFloat32 || a.values.dtype()!=DataType::kFloat32 || a.rows.dtype()!=DataType::kInt64 || a.columns.dtype()!=DataType::kInt64 || a.out.ndim()!=2 || a.rows.ndim()!=1 || a.columns.ndim()!=1 || a.values.ndim()!=1 || a.rows.shape()!=a.columns.shape() || a.rows.shape()!=a.values.shape())
  return Support::No("IndexPutPairs requires an FP32 matrix and equal 1-D INT64 index and FP32 value vectors");
 if(a.rows.numel() && (!a.out.size(0) || !a.out.size(1)))return Support::No("IndexPutPairs requires a nonempty target for nonempty indices");
 if(!a.rows.numel())return unary_detail::validate_storage(a.out,a.out,require_storage,unary_detail::Aliasing::ExactInput);
 auto valid=unary_detail::validate_storage(a.rows,a.out,require_storage,unary_detail::Aliasing::Disjoint);if(!valid)return valid;
 valid=unary_detail::validate_storage(a.columns,a.out,require_storage,unary_detail::Aliasing::Disjoint);if(!valid)return valid;
 return unary_detail::validate_storage(a.values,a.out,require_storage,unary_detail::Aliasing::Disjoint);
}
}

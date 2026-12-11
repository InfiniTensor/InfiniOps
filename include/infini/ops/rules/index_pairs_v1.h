#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
namespace infini::ops::rules {
template<unsigned Version,class Args,class Attrs>
Support index_pairs(const Context &,const Args &a,const Attrs &,bool require_storage,bool){
 static_assert(Version==1);
 if(a.input.dtype()!=DataType::kFloat32 || a.out.dtype()!=DataType::kFloat32 || a.rows.dtype()!=DataType::kInt64 || a.columns.dtype()!=DataType::kInt64 || a.input.ndim()!=2 || a.rows.ndim()!=1 || a.columns.ndim()!=1 || a.out.ndim()!=1 || a.rows.shape()!=a.columns.shape() || a.rows.shape()!=a.out.shape())
  return Support::No("IndexPairs requires an FP32 matrix and equally shaped INT64 row/column vectors and FP32 output");
 if(a.out.numel() && (!a.input.size(0) || !a.input.size(1)))return Support::No("IndexPairs requires a nonempty matrix for nonempty indices");
 auto valid=unary_detail::validate_storage(a.input,a.out,require_storage,unary_detail::Aliasing::Disjoint);if(!valid)return valid;
 valid=unary_detail::validate_storage(a.rows,a.out,require_storage,unary_detail::Aliasing::Disjoint);if(!valid)return valid;
 return unary_detail::validate_storage(a.columns,a.out,require_storage,unary_detail::Aliasing::Disjoint);
}
}

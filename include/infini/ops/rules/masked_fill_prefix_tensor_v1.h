#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
namespace infini::ops::rules {
template <unsigned Version,class Args,class Attrs>
Support masked_fill_prefix_tensor(const Context &,const Args &a,const Attrs &,bool require_storage,bool permits_exact_input_alias){
 static_assert(Version==1);
 if((a.input.dtype()!=DataType::kInt64 && a.input.dtype()!=DataType::kFloat32 && a.input.dtype()!=DataType::kFloat16 && a.input.dtype()!=DataType::kBFloat16) || a.out.dtype()!=a.input.dtype() || a.mask.dtype()!=DataType::kBool ||
    a.value.dtype()!=a.input.dtype() || a.value.ndim()!=0 || a.input.shape()!=a.out.shape() || !a.mask.ndim() || a.mask.ndim()>a.input.ndim())
  return Support::No("MaskedFillPrefixTensor requires matching-dtype input/output and scalar and Bool prefix mask");
 for(std::size_t i=0;i<a.mask.ndim();++i)if(a.mask.size(i)!=a.input.size(i))return Support::No("MaskedFillPrefixTensor mask must match the input prefix");
 auto valid=unary_detail::validate_storage(a.input,a.out,require_storage,permits_exact_input_alias?unary_detail::Aliasing::ExactInput:unary_detail::Aliasing::Disjoint);
 if(!valid)return valid;
 valid=unary_detail::validate_storage(a.mask,a.out,require_storage,unary_detail::Aliasing::Disjoint);
 if(!valid)return valid;
 return unary_detail::validate_storage(a.value,a.out,require_storage,unary_detail::Aliasing::Disjoint);
}
}



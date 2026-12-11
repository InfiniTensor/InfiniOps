#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
#include <cstdint>
#include <limits>
namespace infini::ops::rules {
template<unsigned Version,class Args,class Attrs>
Support arange(const Context &,const Args &a,const Attrs &v,bool require_storage,bool){
 static_assert(Version==1);
 const auto &o=a.out;
 if((o.dtype()!=DataType::kInt32 && o.dtype()!=DataType::kInt64) || o.ndim()!=1 || !o.IsContiguous())
  return Support::No("Arange requires a contiguous INT32 or INT64 vector");
 const __int128 span=__int128(v.end)-__int128(v.start),step=__int128(v.step);
 if(!step || (span && ((span>0)!=(step>0))))return Support::No("Arange step disagrees with range direction");
 const __int128 distance=span<0?-span:span,inc=step<0?-step:step;
 const __int128 n=distance?(distance+inc-1)/inc:0;
 if(n>std::numeric_limits<std::ptrdiff_t>::max()/o.element_size() || n!=__int128(o.numel()))
  return Support::No("Arange output length or byte span is invalid");
 if(n && o.dtype()==DataType::kInt32){const __int128 final=__int128(v.start)+(n-1)*step;
  if(v.start<std::numeric_limits<std::int32_t>::min() || v.start>std::numeric_limits<std::int32_t>::max() ||
     final<std::numeric_limits<std::int32_t>::min() || final>std::numeric_limits<std::int32_t>::max())
   return Support::No("Arange generated values exceed INT32");}
 return unary_detail::validate_storage(o,o,require_storage,unary_detail::Aliasing::ExactInput);
}
}

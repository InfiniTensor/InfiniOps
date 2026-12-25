#include <infini/ops/contracts/div_scalar.h>
#include <infini/ops/contracts/lerp_scalar.h>
#include <cnrt.h>
#include <climits>
#include <cmath>
#include <type_traits>
#include "launch.h"
namespace {
using namespace infini::ops;constexpr auto device=Device::Type::kCambricon;
template<class C>class Plan final:public sdk::Implementation<C>{void execute(const Context&c,const typename C::Args&a,const typename C::Attrs&v)override{
 if constexpr(std::is_same_v<C,contracts::DivScalar>)launch_optimizer_scalar(a.input.data(),nullptr,const_cast<void*>(a.out.data()),a.out.numel(),float(v.divisor),0,static_cast<cnrtQueue_t>(c.stream));
 else launch_optimizer_scalar(a.input.data(),a.end.data(),const_cast<void*>(a.out.data()),a.out.numel(),float(v.weight),1,static_cast<cnrtQueue_t>(c.stream));
}};
template<class C>void add(sdk::Registry&r,const char*name){const auto id=std::string(name)+C::hash;
 r.add<C>({id,C::hash,[](const Context&c,const typename C::Args&a,const typename C::Attrs&v){
  if(a.input.dtype()!=DataType::kFloat32||!a.input.IsContiguous()||!a.out.IsContiguous()||!a.input.numel()||a.input.numel()>INT_MAX-16384)return Support::No("Cambricon scalar op requires nonempty contiguous FP32");
  if constexpr(std::is_same_v<C,contracts::LerpScalar>){if(!a.end.IsContiguous()||!std::isfinite(v.weight)||!std::isfinite(float(v.weight)))return Support::No("Cambricon lerp requires contiguous end and finite weight");}
  else if(!std::isfinite(v.divisor)||!std::isfinite(float(v.divisor))||float(v.divisor)==0)return Support::No("Cambricon division requires finite nonzero divisor");
  int dev=-1;if(cnrtGetDevice(&dev)!=cnrtSuccess||dev!=c.device.index())return Support::No("Cambricon scalar op requires current device");return Support::Yes();},[](const Context&,const typename C::Args&,const typename C::Attrs&){return std::make_unique<Plan<C>>();},device});r.set_default<C>(device,id);}
struct cambricon_bang_optimizer_scalar final {
  static void publish(sdk::Registry&r);
};

void cambricon_bang_optimizer_scalar::publish(sdk::Registry&r) {add<contracts::DivScalar>(r,"cambricon.bang.div_scalar:");add<contracts::LerpScalar>(r,"cambricon.bang.lerp_scalar:");}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_optimizer_scalar)

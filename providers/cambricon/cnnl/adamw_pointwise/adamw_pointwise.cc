#include <infini/ops/contracts/sqrt.h>
#include <infini/ops/contracts/addcmul_scalar.h>
#include <infini/ops/contracts/addcdiv_scalar.h>
#include "../common/runtime.h"
#include <climits>
#include <cmath>
#include <type_traits>
namespace {
using namespace infini::ops;using namespace cambricon;
constexpr auto device=Device::Type::kCambricon;
template<class C> class Plan final:public sdk::Implementation<C>{
 using Args=typename C::Args;using Attrs=typename C::Attrs;
 cnnl::Handle h_;cnnl::Descriptor d_;std::size_t scratch_{},temporary_{};
public:
 explicit Plan(const Args &a){const std::int64_t n=a.input.numel(),one=1;h_=cnnl::create_handle<true>();d_=cnnl::create_descriptor<true>(DataType::kFloat32,1,&n,&one);
  if constexpr(!std::is_same_v<C,contracts::Sqrt>){
   auto status=std::is_same_v<C,contracts::AddcmulScalar>?cnnlGetAddcmulWorkspaceSize_v2(h_.get(),d_.get(),d_.get(),d_.get(),d_.get(),&scratch_):cnnlGetAddcdivWorkspaceSize_v2(h_.get(),d_.get(),d_.get(),d_.get(),d_.get(),&scratch_);
   cnnl::check<true>(status==CNNL_STATUS_SUCCESS,"CNNL ternary workspace");
   temporary_=((scratch_+255)/256+1)*256;
  }
 }
 std::size_t workspace_size_in_bytes()const override {if constexpr(std::is_same_v<C,contracts::Sqrt>)return 0;else return temporary_?temporary_+static_cast<std::size_t>(dsize_):scratch_;}
 bool capture_safe()const override{return false;}
 void set_size(std::size_t n){dsize_=n*sizeof(float);}
 void execute(const Context &c,const Args &a,const Attrs &v)override{
  cnnl::check<true>(cnnlSetQueue(h_.get(),static_cast<cnrtQueue_t>(c.stream))==CNNL_STATUS_SUCCESS,"cnnlSetQueue");
  void* out=const_cast<void*>(a.out.data());
  if constexpr(std::is_same_v<C,contracts::Sqrt>){cnnl::check<true>(cnnlSqrt(h_.get(),d_.get(),a.input.data(),d_.get(),out)==CNNL_STATUS_SUCCESS,"cnnlSqrt");}
  else{float alpha=static_cast<float>(v.value);void* result_buffer=temporary_?static_cast<char*>(c.workspace)+temporary_:out;
   auto rc=std::is_same_v<C,contracts::AddcmulScalar>?cnnlAddcmul(h_.get(),d_.get(),a.input.data(),&alpha,d_.get(),a.left.data(),d_.get(),a.right.data(),c.workspace,scratch_,d_.get(),result_buffer):cnnlAddcdiv(h_.get(),d_.get(),a.input.data(),&alpha,d_.get(),a.left.data(),d_.get(),a.right.data(),c.workspace,scratch_,d_.get(),result_buffer);
   cnnl::check<true>(rc==CNNL_STATUS_SUCCESS,"CNNL scaled ternary");
   if(temporary_)cnnl::check<true>(cnrtMemcpyAsync(out,result_buffer,dsize_,static_cast<cnrtQueue_t>(c.stream),cnrtMemcpyDevToDev)==cnrtSuccess,"cnrtMemcpyAsync");
  }
 }
private:std::size_t dsize_{};
};
template<class C> void reg(sdk::Registry&r,const char*name){const auto id=std::string(name)+C::hash;
 r.add<C>({id,C::hash,[](const Context &c,const typename C::Args &a,const typename C::Attrs &v){
  if(a.input.dtype()!=DataType::kFloat32 || !a.input.IsContiguous() || !a.out.IsContiguous() || !a.input.numel() || a.input.numel()>INT_MAX) return Support::No("CNNL AdamW pointwise requires nonempty contiguous FP32");
  if constexpr(!std::is_same_v<C,contracts::Sqrt>) if(!a.left.IsContiguous() || !a.right.IsContiguous() || !std::isfinite(v.value) || !std::isfinite(static_cast<float>(v.value)))return Support::No("CNNL scaled ternary requires contiguous inputs and finite FP32 scalar");
  int dev=-1;if(cnrtGetDevice(&dev)!=cnrtSuccess||dev!=c.device.index())return Support::No("CNNL AdamW pointwise requires current device");return Support::Yes();},
  [](const Context &,const typename C::Args&a,const typename C::Attrs &){auto p=std::make_unique<Plan<C>>(a);p->set_size(a.input.numel());return p;},device});r.set_default<C>(device,id);}
struct cambricon_cnnl_adamw_pointwise final {
  static void publish(sdk::Registry&r);
};

void cambricon_cnnl_adamw_pointwise::publish(sdk::Registry&r) {reg<contracts::Sqrt>(r,"cambricon.cnnl.sqrt:");reg<contracts::AddcmulScalar>(r,"cambricon.cnnl.addcmul:");reg<contracts::AddcdivScalar>(r,"cambricon.cnnl.addcdiv:");}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_adamw_pointwise)

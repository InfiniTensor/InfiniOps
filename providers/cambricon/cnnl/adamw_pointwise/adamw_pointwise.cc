#include <infini/ops/contracts/sqrt.h>
#include <infini/ops/contracts/addcmul_scalar.h>
#include <infini/ops/contracts/addcdiv_scalar.h>
#include "../common/runtime.h"
#ifdef INFINIOPS_CAMBRICON_DIRECT_ADDCDIV
#include "addcdiv.h"
#endif
#ifdef INFINIOPS_CAMBRICON_LONG_SQRT
#include "long_sqrt.h"
#endif
#include <cstring>
#include <climits>
#include <cmath>
#include <type_traits>
namespace {
using namespace infini::ops;using namespace cambricon;
constexpr auto device=Device::Type::kCambricon;
template<class C> class Plan final:public sdk::Implementation<C>{
 using Args=typename C::Args;using Attrs=typename C::Attrs;
 cnnl::Handle h_;cnnl::Descriptor d_;std::size_t scratch_{},temporary_{};
#ifdef INFINIOPS_CAMBRICON_DIRECT_ADDCDIV
 int direct_count_ = 0;
#endif
#ifdef INFINIOPS_CAMBRICON_LONG_SQRT
 bool long_sqrt_ = false;
#endif
public:
 explicit Plan(const Args &a){const std::int64_t n=a.input.numel(),one=1;h_=cnnl::create_handle<true>();d_=cnnl::create_descriptor<true>(DataType::kFloat32,1,&n,&one);
#ifdef INFINIOPS_CAMBRICON_LONG_SQRT
  if constexpr (std::is_same_v<C, contracts::Sqrt>) {
    cnrtDeviceProp_t prop{};
    long_sqrt_ = n >= (1 << 24) && n <= (1 << 30) &&
        cnrtGetDeviceProperties(&prop, a.input.device().index()) == cnrtSuccess &&
        std::strcmp(prop.name, "MLU590-M9D") == 0;
  }
#endif
  if constexpr(!std::is_same_v<C,contracts::Sqrt>){
#ifdef INFINIOPS_CAMBRICON_DIRECT_ADDCDIV
   if constexpr (std::is_same_v<C, contracts::AddcdivScalar>) {
     cnrtDeviceProp_t prop{};
     if (n >= 128 && n <= INT_MAX / static_cast<int>(sizeof(float)) &&
         cnrtGetDeviceProperties(&prop, static_cast<int>(a.input.device().index())) == cnrtSuccess &&
         std::strcmp(prop.name, "MLU590-M9D") == 0) {
       // The direct path needs neither CNNL scratch nor an intermediate output.
       direct_count_ = static_cast<int>(n);
       return;
     }
   }
#endif
   auto status=std::is_same_v<C,contracts::AddcmulScalar>?cnnlGetAddcmulWorkspaceSize_v2(h_.get(),d_.get(),d_.get(),d_.get(),d_.get(),&scratch_):cnnlGetAddcdivWorkspaceSize_v2(h_.get(),d_.get(),d_.get(),d_.get(),d_.get(),&scratch_);
   cnnl::check<true>(status==CNNL_STATUS_SUCCESS,"CNNL ternary workspace");
   temporary_=((scratch_+255)/256+1)*256;
  }
 }
 std::size_t workspace_size_in_bytes()const override {if constexpr(std::is_same_v<C,contracts::Sqrt>)return 0;else return temporary_?temporary_+static_cast<std::size_t>(dsize_):scratch_;}
 bool capture_safe()const override{return false;}
 void set_size(std::size_t n){dsize_=n*sizeof(float);}
 void execute(const Context &c,const Args &a,const Attrs &v)override{
#ifdef INFINIOPS_CAMBRICON_LONG_SQRT
  if constexpr (std::is_same_v<C, contracts::Sqrt>) {
    if (long_sqrt_ && c.stream) {
      launch_long_sqrt(static_cast<cnrtQueue_t>(c.stream),
                       static_cast<const float *>(a.input.data()),
                       static_cast<float *>(const_cast<void *>(a.out.data())),
                       static_cast<int>(a.input.numel()));
      return;
    }
  }
#endif
  cnnl::check<true>(cnnlSetQueue(h_.get(),static_cast<cnrtQueue_t>(c.stream))==CNNL_STATUS_SUCCESS,"cnnlSetQueue");
  void* out=const_cast<void*>(a.out.data());
  if constexpr(std::is_same_v<C,contracts::Sqrt>){cnnl::check<true>(cnnlSqrt(h_.get(),d_.get(),a.input.data(),d_.get(),out)==CNNL_STATUS_SUCCESS,"cnnlSqrt");}
  else{float alpha=static_cast<float>(v.value);void* result_buffer=temporary_?static_cast<char*>(c.workspace)+temporary_:out;
#ifdef INFINIOPS_CAMBRICON_DIRECT_ADDCDIV
   if constexpr (std::is_same_v<C, contracts::AddcdivScalar>) {
     if (direct_count_) {
       launch_addcdiv(static_cast<cnrtQueue_t>(c.stream), a.input.data(), a.left.data(),
                      a.right.data(), out, direct_count_, alpha);
       return;
     }
   }
#endif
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

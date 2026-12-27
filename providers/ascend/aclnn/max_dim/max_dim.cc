#include <infini/ops/contracts/max_dim.h>
#include "../common/launch.h"
#include <aclnnop/aclnn_copy.h>
#include <aclnnop/aclnn_eq_scalar.h>
#include <aclnnop/aclnn_masked_fill_scalar.h>
#include <aclnnop/aclnn_max_dim.h>
#include <aclnnop/aclnn_gather.h>
#include <limits>
#include <memory>
#include <stdexcept>
namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::check;
using C=contracts::MaxDim;
constexpr auto device=Device::Type::kAscend;
using Desc=std::unique_ptr<aclTensor,decltype(&aclDestroyTensor)>;
using Scalar=std::unique_ptr<aclScalar,decltype(&aclDestroyScalar)>;
Desc desc(const Tensor &t){Desc d(BuildAclTensor(t),aclDestroyTensor);if(!d)throw std::runtime_error("Ascend MaxDim descriptor failed");return d;}
#define SUBMIT(op,...) do {uint64_t bytes=0;aclOpExecutor *e=nullptr;check(op##GetWorkspaceSize(__VA_ARGS__,&bytes,&e),#op " query");if(!e)throw std::runtime_error(#op " missing executor");auto *w = eager_.get(ctx, bytes);check(op(w,bytes,e,stream),#op " submit");}while(false)
class Plan final:public sdk::Implementation<C>{
  ascend::aclnn::EagerWorkspace eager_;
  std::size_t bytes_;
public:
  explicit Plan(const C::Args &a):bytes_(a.input.numel()*5){}
  std::size_t workspace_size_in_bytes()const override{return bytes_;}
  bool capture_safe()const override{return false;}
  void execute(const Context &ctx,const C::Args &a,const C::Attrs &at)override{
    auto stream=static_cast<aclrtStream>(ctx.stream);
    auto n=a.input.numel();
    Tensor norm(ctx.workspace,a.input.shape(),DataType::kFloat32,ctx.device);
    Tensor mask(static_cast<char*>(ctx.workspace)+n*sizeof(float),a.input.shape(),DataType::kBool,ctx.device);
    Tensor::Shape shape(a.input.shape().begin(),a.input.shape().end());shape.back()=1;
    Tensor index_view(const_cast<void*>(a.indices.data()),shape,DataType::kInt64,ctx.device);
    Tensor values_view(const_cast<void*>(a.values.data()),shape,DataType::kFloat32,ctx.device);
    auto x=desc(a.input),v=desc(a.values),i=desc(a.indices),normd=desc(norm),ig=desc(index_view),vg=desc(values_view);
    AclTensorCache mask_cache(std::vector<int64_t>(a.input.shape().begin(),a.input.shape().end()),ACL_BOOL,nullptr);
    auto *maskd=mask_cache.get(const_cast<void *>(mask.data()));
    if(!maskd)throw std::runtime_error("Ascend MaxDim mask descriptor failed");
    float zero=0;Scalar z(aclCreateScalar(&zero,ACL_FLOAT),aclDestroyScalar);
    if(!z)throw std::runtime_error("Ascend MaxDim scalar allocation failed");
    try{
      SUBMIT(aclnnInplaceCopy,normd.get(),x.get());
      SUBMIT(aclnnEqScalar,x.get(),z.get(),maskd);
      SUBMIT(aclnnInplaceMaskedFillScalar,normd.get(),maskd,z.get());
      SUBMIT(aclnnMaxDim,normd.get(),int64_t(-1),at.keepdim,v.get(),i.get());
      SUBMIT(aclnnGather,x.get(),int64_t(-1),ig.get(),vg.get());
      check(aclrtSynchronizeStream(stream),"Ascend MaxDim completion");
    }catch(...){if(aclrtSynchronizeStream(stream)!=ACL_SUCCESS)std::terminate();throw;}
  }
};
#undef SUBMIT
struct ascend_aclnn_max_dim final {
  static void publish(sdk::Registry&r);
};

void ascend_aclnn_max_dim::publish(sdk::Registry&r) {const auto id=std::string("ascend.aclnn.max_dim:")+C::hash;
  r.add<C>({id,C::hash,[](const Context &c,const C::Args &a,const C::Attrs &at){
    int current=-1;auto rank=a.input.ndim();
    if(c.device.type()!=device||!c.stream||!rank||a.input.dtype()!=DataType::kFloat32||
       (at.dim!=-1&&at.dim!=int64_t(rank)-1)||!a.input.numel()||
       !a.input.IsContiguous()||!a.values.IsContiguous()||!a.indices.IsContiguous()||
       a.input.numel()>std::numeric_limits<std::size_t>::max()/5||
       aclrtGetDevice(&current)!=ACL_SUCCESS||current!=c.device.index())
      return Support::No("Ascend MaxDim requires nonempty contiguous FP32 last-axis tensors and active device stream");
    return Support::Yes();},[](const Context &,const C::Args&a,const C::Attrs&){return std::make_unique<Plan>(a);},device});
  r.set_default<C>(device,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_max_dim)

#include "../../../common/copy/strided_unary.h"
#include <infini/ops/contracts/gelu.h>
#include <infini/ops/contracts/gelu_backward.h>
#include "../common/launch.h"
#include <aclnnop/aclnn_gelu_v2.h>
#include <aclnnop/aclnn_gelu_backward_v2.h>
#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::bind;
using infini::ops::ascend::aclnn::check;
using F=contracts::Gelu; using B=contracts::GeluBackward;
constexpr auto device=Device::Type::kAscend;
#define SUBMIT(op, ...) do { \
  uint64_t bytes=0; aclOpExecutor *executor=nullptr; \
  check(op##GetWorkspaceSize(__VA_ARGS__, &bytes, &executor), #op " query"); \
  if (!executor) throw std::runtime_error(#op " returned no executor"); \
  auto *scratch = eager_.get(c, bytes); \
  check(op(scratch,bytes,executor,stream), #op " submission"); \
} while(false)
class Forward final:public sdk::Implementation<F>{
  ascend::aclnn::EagerWorkspace eager_;
  AclTensorCache x_,y_;
public:
  explicit Forward(const F::Args &a):x_(a.input),y_(a.out){}
  void execute(const Context &c,const F::Args &a,const F::Attrs &attrs) override {
    if (!a.out.numel()) return;
    auto stream=static_cast<aclrtStream>(c.stream);
    SUBMIT(aclnnGeluV2,bind(x_,a.input),int64_t{attrs.tanh_approximation ? 1 : 0},bind(y_,a.out));
  }
};
class Backward final:public sdk::Implementation<B>{
  ascend::aclnn::EagerWorkspace eager_;
  AclTensorCache dy_,x_,dx_;
public:
  explicit Backward(const B::Args &a):dy_(a.grad_output),x_(a.input),dx_(a.grad_input){}
  void execute(const Context &c,const B::Args &a,const B::Attrs &attrs) override {
    if (!a.grad_input.numel()) return;
    auto stream=static_cast<aclrtStream>(c.stream);
    char exact[] = "none", tanh[] = "tanh";
    char *mode = attrs.tanh_approximation ? tanh : exact;
    SUBMIT(aclnnGeluBackwardV2,bind(dy_,a.grad_output),bind(x_,a.input),mode,bind(dx_,a.grad_input));
  }
};
#undef SUBMIT
template<class A> Support supports(const Context &c,const A &a){
  int current=-1; const auto dtype=a.input.dtype();
  if(c.device.type()!=device||!c.stream||
     (dtype!=DataType::kFloat32 && dtype!=DataType::kBFloat16)||
     !a.input.IsContiguous()||aclrtGetDevice(&current)!=ACL_SUCCESS||current!=c.device.index())
    return Support::No("Ascend GELU requires FP32/BF16 contiguous tensors and active device with explicit stream");
  return Support::Yes();
}
struct ascend_aclnn_gelu final {
  static void publish(sdk::Registry &r);
};

void ascend_aclnn_gelu::publish(sdk::Registry &r) {
  movement::register_strided<F, Forward>(r, device, "ascend.aclnn.views.");
  const std::string f=std::string("ascend.aclnn.gelu:")+F::hash,b=std::string("ascend.aclnn.gelu_backward:")+B::hash;
  r.add<F>({f,F::hash,[](const Context &c,const F::Args &a,const F::Attrs &){return supports(c,a)&&a.out.IsContiguous()?Support::Yes():Support::No("Ascend GELU unsupported geometry");},[](const Context &,const F::Args &a,const F::Attrs &){return std::make_unique<Forward>(a);},device});
  r.add<B>({b,B::hash,[](const Context &c,const B::Args &a,const B::Attrs &){return supports(c,a)&&a.grad_input.IsContiguous()&&a.grad_output.IsContiguous()?Support::Yes():Support::No("Ascend GELU backward unsupported geometry");},[](const Context &,const B::Args &a,const B::Attrs &){return std::make_unique<Backward>(a);},device});
#ifndef INFINIOPS_BUILDING_LIBRARY
  // Standalone source attachments have no product recipe.
  r.set_default<F>(device,f); r.set_default<B>(device,b);
#endif
}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_gelu)

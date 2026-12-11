#include <infini/ops/contracts/sum.h>
#include "../common/runtime.h"
#include <climits>

namespace {
using namespace infini::ops;
using namespace cambricon;
using Contract = contracts::Sum;
constexpr auto device = Device::Type::kCambricon;
class SumKernel final : public sdk::Kernel<Contract> {
public:
  explicit SumKernel(const Contract::Args &a) {
    const std::int64_t rows=a.input.size(0), cols=a.input.size(1);
    const std::int64_t input_dims[]={rows,cols}, output_dims[]={1,cols}, strides[]={cols,1};
    handle_=cnnl::create_handle<true>();
    input_=cnnl::create_descriptor<true>(a.input.dtype(),2,input_dims,strides);
    output_=cnnl::create_descriptor<true>(a.out.dtype(),2,output_dims,strides);
    cnnl::check<true>(cnnlCreateReduceDescriptor(&reduce_) == CNNL_STATUS_SUCCESS,"cnnlCreateReduceDescriptor");
    try {
      int axis=0;
      cnnl::check<true>(cnnlSetReduceDescriptor_v2(reduce_,&axis,1,CNNL_REDUCE_ADD,CNNL_DTYPE_FLOAT,
          CNNL_PROPAGATE_NAN,CNNL_REDUCE_NO_INDICES,CNNL_32BIT_INDICES,0) == CNNL_STATUS_SUCCESS,"cnnlSetReduceDescriptor_v2");
      cnnl::check<true>(cnnlGetReduceOpWorkspaceSize_v2(handle_.get(),input_.get(),output_.get(),nullptr,reduce_,&workspace_)
          == CNNL_STATUS_SUCCESS,"cnnlGetReduceOpWorkspaceSize_v2");
    } catch (...) { cnnlDestroyReduceDescriptor(reduce_); reduce_=nullptr; throw; }
  }
  ~SumKernel() override { if(reduce_) cnnlDestroyReduceDescriptor(reduce_); }
  std::size_t workspace_size_in_bytes() const override { return workspace_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx,const Contract::Args &a,const Contract::Attrs &) override {
    cnnl::check<true>(cnnlSetQueue(handle_.get(),static_cast<cnrtQueue_t>(ctx.stream)) == CNNL_STATUS_SUCCESS,"cnnlSetQueue");
    cnnl::check<true>(cnnlReduce_v2(handle_.get(),reduce_,input_.get(),a.input.data(),nullptr,nullptr,
       ctx.workspace,ctx.workspace_size_in_bytes,output_.get(),const_cast<void*>(a.out.data()),nullptr,nullptr)
       == CNNL_STATUS_SUCCESS,"cnnlReduce_v2");
  }
private:
  cnnl::Handle handle_; cnnl::Descriptor input_,output_; cnnlReduceDescriptor_t reduce_{}; std::size_t workspace_{};
};
void register_sum(sdk::Registry &registry) {
  const auto id=std::string("cambricon.cnnl.sum:")+Contract::hash;
  registry.add<Contract>({id,Contract::hash,
    [](const Context &ctx,const Contract::Args &a,const Contract::Attrs &attrs) {
      const auto &x=a.input,&y=a.out;
      const bool shape=x.ndim()==2 && (attrs.keepdim ? y.ndim()==2 && y.size(0)==1 && y.size(1)==x.size(1)
                                                : y.ndim()==1 && y.size(0)==x.size(1));
      if(!shape || !attrs.dim || attrs.dim->size()!=1 || (*attrs.dim)[0]!=0 || x.size(0)<=0 || x.size(1)<=0 ||
         x.size(0)>INT_MAX || x.size(1)>INT_MAX/x.size(0) || (x.dtype()!=DataType::kFloat32 && x.dtype()!=DataType::kBFloat16) || y.dtype()!=x.dtype() ||
         !x.IsContiguous() || !y.IsContiguous() || x.device()!=y.device() || (x.data() && x.data()==y.data()))
        return Support::No("CNNL Sum requires disjoint positive contiguous FP32/BF16 rank2 axis 0");
      int ordinal=-1;
      if(cnrtGetDevice(&ordinal)!=cnrtSuccess || ordinal!=ctx.device.index()) return Support::No("CNNL Sum requires its owning device");
      return Support::Yes();
    },
    [](const Context &,const Contract::Args &a,const Contract::Attrs &) {return std::make_unique<SumKernel>(a);},device});
  registry.set_default<Contract>(device,id);
}
}
INFINIOPS_REGISTER_PROVIDER_SET(cambricon_cnnl_sum, register_sum)


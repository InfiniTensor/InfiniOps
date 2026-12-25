#include <infini/ops/contracts/threshold_backward.h>
#include <cnrt.h>
#include <climits>
#include "launch.h"
namespace {
using namespace infini::ops;using Contract=contracts::ThresholdBackward;
class Plan final:public sdk::Implementation<Contract>{public:
 void execute(const Context &c,const Contract::Args &a,const Contract::Attrs &) override {
  launch_cambricon_threshold_backward(a.input.data(),a.other.data(),const_cast<void*>(a.out.data()),static_cast<int>(a.out.numel()),a.input.dtype()==DataType::kBFloat16 ? 1 : 0,static_cast<cnrtQueue_t>(c.stream));
 }
};
struct cambricon_bang_threshold_backward final {
  static void publish(sdk::Registry &r);
};

void cambricon_bang_threshold_backward::publish(sdk::Registry &r) {const auto id=std::string("cambricon.bang.threshold_backward:")+Contract::hash;
 r.add<Contract>({id,Contract::hash,[](const Context &ctx,const Contract::Args &a,const Contract::Attrs &v){
  int ordinal=-1;if(v.threshold!=0 || (a.input.dtype()!=DataType::kFloat32 && a.input.dtype()!=DataType::kBFloat16) || !a.input.IsContiguous() || !a.other.IsContiguous() || !a.out.IsContiguous() || !a.input.numel() || a.input.numel()>INT_MAX-16384 || cnrtGetDevice(&ordinal)!=cnrtSuccess || ordinal!=ctx.device.index())
   return Support::No("Cambricon threshold backward requires nonempty contiguous FP32/BF16, threshold zero and current device");
  return Support::Yes();},[](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},Device::Type::kCambricon});r.set_default<Contract>(Device::Type::kCambricon,id);}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_threshold_backward)

#include <infini/ops/contracts/avg_pool2d.h>
#include <infini/ops/contracts/max_pool2d.h>
#include "launch.h"
#include <climits>
#include <type_traits>

namespace {
using namespace infini::ops;
template<class C> constexpr bool is_max=std::is_same_v<C,contracts::MaxPool2d>;
template<class C> Support qualify(const Context &ctx, const typename C::Args &a, const typename C::Attrs &at) {
  const auto &x=a.input, &y=a.out;
  if(ctx.device.type()!=Device::Type::kNvidia || x.device()!=ctx.device || y.device()!=ctx.device ||
     x.ndim()!=4 || x.dtype()!=DataType::kFloat32 || !x.IsContiguous() || !y.IsContiguous() ||
     !x.numel() || !y.numel() || x.numel()>INT_MAX || y.numel()>INT_MAX-255 || at.ceil_mode)
    return Support::No("CUDA pooling requires bounded nonempty contiguous FP32 NCHW floor mode");
  if constexpr(is_max<C>) {
    if((a.indices && (a.indices->device()!=ctx.device || !a.indices->IsContiguous())) ||
       at.dilation[0]!=1 || at.dilation[1]!=1 || at.kernel[0]!=3 || at.kernel[1]!=3 ||
       at.stride.size()!=2 || at.stride[0]!=2 || at.stride[1]!=2 ||
       at.padding[0]!=1 || at.padding[1]!=1 || x.size(2)>16384 || x.size(3)>16384)
      return Support::No("CUDA max pooling supports 3x3 stride 2 pad 1 with contiguous indices");
  } else {
    if(y.size(2)!=1 || y.size(3)!=1 || at.kernel[0]!=x.size(2) || at.kernel[1]!=x.size(3) ||
       at.padding[0] || at.padding[1] || at.divisor_override || x.size(2)*x.size(3)>16384 ||
       (!at.stride.empty() && (at.stride[0]!=at.kernel[0] || at.stride[1]!=at.kernel[1])))
      return Support::No("CUDA average pooling supports global 1x1 only");
  }
  int current=-1;
  if(cudaGetDevice(&current)!=cudaSuccess || current!=ctx.device.index())
    return Support::No("CUDA pooling requires its owning current device");
  return Support::Yes();
}
template<class C> class Plan final : public sdk::Implementation<C> {
public:
  bool capture_safe() const override {return true;}
  void execute(const Context &ctx,const typename C::Args &a,const typename C::Attrs &at) override {
    const auto &s=at.stride.empty()?at.kernel:at.stride;
    std::int64_t *idx=nullptr;
    if constexpr(is_max<C>) if(a.indices) idx=static_cast<std::int64_t *>(const_cast<void *>(a.indices->data()));
    launch_pool(static_cast<const float *>(a.input.data()),static_cast<float *>(const_cast<void *>(a.out.data())),idx,
      int(a.input.size(0)*a.input.size(1)),int(a.input.size(2)),int(a.input.size(3)),int(a.out.size(2)),int(a.out.size(3)),
      int(at.kernel[0]),int(at.kernel[1]),int(s[0]),int(s[1]),int(at.padding[0]),int(at.padding[1]),!is_max<C>,static_cast<cudaStream_t>(ctx.stream));
  }
};
template<class C> void add(sdk::Registry &r,const char *name) {
  std::string id=name;
  r.add<C>({id,C::hash,qualify<C>,[](const Context &,const typename C::Args &,const typename C::Attrs &){return std::make_unique<Plan<C>>();},Device::Type::kNvidia});
  r.set_default<C>(Device::Type::kNvidia,id);
}
struct nvidia_cuda_vision_pooling final {
  static void publish(sdk::Registry &r);
};

void nvidia_cuda_vision_pooling::publish(sdk::Registry &r) {add<contracts::MaxPool2d>(r,"nvidia.cuda.max_pool2d"); add<contracts::AvgPool2d>(r,"nvidia.cuda.avg_pool2d");}
}
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_vision_pooling)

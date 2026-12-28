#include <infini/ops/contracts/layer_norm_training.h>
#include <infini/ops/contracts/layer_norm_backward.h>
#include "../common/launch.h"
#include <infini/rt/device_guard.h>
#include <aclnnop/aclnn_layer_norm.h>
#include <aclnnop/aclnn_layer_norm_backward.h>
#include <aclnnop/aclnn_cast.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::check;
using F = contracts::LayerNormTraining;
using B = contracts::LayerNormBackward;
constexpr auto device = Device::Type::kAscend;
using Desc = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using Ints = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;
using Bools = std::unique_ptr<aclBoolArray, decltype(&aclDestroyBoolArray)>;
Desc bind(const Tensor &t) {
  Desc p(BuildAclTensor(t), aclDestroyTensor);
  if (!p) throw std::runtime_error("Ascend LayerNorm tensor descriptor failed");
  return p;
}
#define SUBMIT(op, ...) do { \
  uint64_t bytes=0; aclOpExecutor *executor=nullptr; \
  check(op##GetWorkspaceSize(__VA_ARGS__, &bytes, &executor), #op " query"); \
  if (!executor) throw std::runtime_error(#op " returned no executor"); \
  auto *scratch = eager_.get(ctx, bytes); \
  check(op(scratch,bytes,executor,stream), #op " submission"); \
} while(false)
void cast(ascend::aclnn::EagerWorkspace &eager_, const Context &ctx, aclTensor *in, aclTensor *out, aclDataType type) {
  auto stream = static_cast<aclrtStream>(ctx.stream);
  SUBMIT(aclnnCast, in, type, out);
}
std::size_t scratch_bytes(const Tensor &input, unsigned full, unsigned vectors) {
  if (input.dtype() != DataType::kBFloat16) return 0;
  const auto n=input.numel(), width=input.size(-1);
  constexpr auto max=std::numeric_limits<std::size_t>::max()/sizeof(float);
  if (n > max/full || width > (max-full*n)/vectors)
    throw std::overflow_error("Ascend LayerNorm scratch overflow");
  return (full*n+vectors*width)*sizeof(float);
}
template<class A> Support supports(const Context &ctx,const A &a) {
  int current=-1;
  if (ctx.device.type()!=device || !ctx.stream ||
      (a.input.dtype()!=DataType::kFloat32 && a.input.dtype()!=DataType::kBFloat16) ||
      aclrtGetDevice(&current)!=ACL_SUCCESS || current!=ctx.device.index())
    return Support::No("Ascend LayerNorm requires FP32/BF16 and active device with explicit stream");
  try { (void)scratch_bytes(a.input,3,3); }
  catch (const std::overflow_error &) { return Support::No("Ascend LayerNorm scratch overflow"); }
  return Support::Yes();
}
class Scratch {
  float *p_;
  Device device_;
public:
  Scratch(void *p, Device d):p_(static_cast<float*>(p)),device_(d) {}
  Tensor make(const Tensor &original) {
    Tensor result(p_,original.shape(),DataType::kFloat32,device_);
    p_+=original.numel();
    return result;
  }
};
// Keep each submission's ACL metadata alive until its stream event completes.
struct Invocation {
  std::vector<Desc> tensors;
  Ints shape{nullptr, aclDestroyIntArray};
  Bools mask{nullptr, aclDestroyBoolArray};
  aclrtEvent event = nullptr;

  Invocation() {
    tensors.reserve(16);
    check(aclrtCreateEventWithFlag(&event, ACL_EVENT_SYNC), "create LayerNorm event");
  }
  ~Invocation() {
    if (event) aclrtDestroyEvent(event);
  }
};

class Pending {
  std::vector<std::unique_ptr<Invocation>> pending_;
  int owner_ = -1;

public:
  ~Pending() {
    if (pending_.empty()) return;
    infini::rt::DeviceGuard guard(infini::rt::Device::Type::kAscend, owner_);
    if (!guard.active()) std::terminate();
    for (auto &p : pending_) {
      if (aclrtSynchronizeEvent(p->event) != ACL_SUCCESS) std::terminate();
    }
    pending_.clear();
  }

  void set_owner(int device) {
    if (owner_ < 0) owner_ = device;
    if (owner_ != device) throw std::runtime_error("LayerNorm owner device changed");
  }
  void collect() {
    auto i = pending_.begin();
    while (i != pending_.end()) {
      aclrtEventRecordedStatus state{};
      check(aclrtQueryEventStatus((*i)->event, &state), "query LayerNorm event");
      if (state == ACL_EVENT_RECORDED_STATUS_COMPLETE) i = pending_.erase(i);
      else ++i;
    }
  }
  // Reserve before submitting, so retaining a submitted invocation cannot allocate.
  void reserve() {
    if (pending_.size() < pending_.capacity()) return;
    const auto limit = pending_.max_size();
    if (pending_.size() == limit) throw std::length_error("too many LayerNorm submissions");
    const auto capacity = pending_.capacity();
    const auto next = capacity == 0 ? 1 : capacity > limit / 2 ? limit : capacity * 2;
    pending_.reserve(next);
  }

  void add(std::unique_ptr<Invocation> &p, aclrtStream stream) {
    check(aclrtRecordEvent(p->event, stream), "record LayerNorm event");
    pending_.push_back(std::move(p));
  }
};
class Forward final : public sdk::Implementation<F> {
  ascend::aclnn::EagerWorkspace eager_;
  Pending pending_;
  std::size_t bytes_;
public:
  explicit Forward(const F::Args &a):bytes_(scratch_bytes(a.input,2,2)) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx,const F::Args &a,const F::Attrs &at) override {
    auto stream=static_cast<aclrtStream>(ctx.stream); bool promoted=bytes_!=0;
    Scratch memory(ctx.workspace,ctx.device);
    Tensor x=promoted?memory.make(a.input):a.input;
    Tensor out=promoted?memory.make(a.out):a.out;
    std::optional<Tensor> w,b;
    if(a.weight) w.emplace(promoted?memory.make(*a.weight):*a.weight);
    if(a.bias) b.emplace(promoted?memory.make(*a.bias):*a.bias);
    auto ix=bind(a.input),ox=bind(x),oo=bind(out),yo=bind(a.out),mean=bind(a.mean),rstd=bind(a.rstd);
    Desc iw(nullptr,aclDestroyTensor),ow(nullptr,aclDestroyTensor),ib(nullptr,aclDestroyTensor),ob(nullptr,aclDestroyTensor);
    if(a.weight){iw=bind(*a.weight);ow=bind(*w);} if(a.bias){ib=bind(*a.bias);ob=bind(*b);}
    int64_t width=a.input.size(-1); Ints shape(aclCreateIntArray(&width,1),aclDestroyIntArray);
    if(!shape) throw std::runtime_error("Ascend LayerNorm shape allocation failed");
    pending_.set_owner(ctx.device.index());
    pending_.collect();
    pending_.reserve();
    auto invocation = std::make_unique<Invocation>();
    try {
      if(promoted){cast(eager_,ctx,ix.get(),ox.get(),ACL_FLOAT);if(w)cast(eager_,ctx,iw.get(),ow.get(),ACL_FLOAT);if(b)cast(eager_,ctx,ib.get(),ob.get(),ACL_FLOAT);}
      SUBMIT(aclnnLayerNorm,ox.get(),shape.get(),ow.get(),ob.get(),at.eps,oo.get(),mean.get(),rstd.get());
      if(promoted)cast(eager_,ctx,oo.get(),yo.get(),ACL_BF16);
      invocation->tensors.push_back(std::move(ix));
      invocation->tensors.push_back(std::move(ox));
      invocation->tensors.push_back(std::move(oo));
      invocation->tensors.push_back(std::move(yo));
      invocation->tensors.push_back(std::move(mean));
      invocation->tensors.push_back(std::move(rstd));
      invocation->tensors.push_back(std::move(iw));
      invocation->tensors.push_back(std::move(ow));
      invocation->tensors.push_back(std::move(ib));
      invocation->tensors.push_back(std::move(ob));
      invocation->shape=std::move(shape);
      pending_.add(invocation, stream);
    } catch (...) {
      if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) std::terminate();
      throw;
    }
  }
};
class Backward final : public sdk::Implementation<B> {
  ascend::aclnn::EagerWorkspace eager_;
  Pending pending_;
  std::size_t bytes_;
public:
  explicit Backward(const B::Args &a):bytes_(scratch_bytes(a.input,3,3)) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx,const B::Args &a,const B::Attrs &at) override {
    if(!at.need_grad_input && !at.need_grad_weight && !at.need_grad_bias) return;
    auto stream=static_cast<aclrtStream>(ctx.stream); bool promoted=bytes_!=0;
    Scratch memory(ctx.workspace,ctx.device);
    Tensor x=promoted?memory.make(a.input):a.input, dy=promoted?memory.make(a.grad_out):a.grad_out;
    std::optional<Tensor> w,dx,dw,db;
    if(a.weight)w.emplace(promoted?memory.make(*a.weight):*a.weight);
    if(a.grad_input)dx.emplace(promoted?memory.make(*a.grad_input):*a.grad_input);
    if(a.grad_weight)dw.emplace(promoted?memory.make(*a.grad_weight):*a.grad_weight);
    if(a.grad_bias)db.emplace(promoted?memory.make(*a.grad_bias):*a.grad_bias);
    auto ix=bind(a.input), ox=bind(x), idy=bind(a.grad_out), ody=bind(dy), mean=bind(a.mean), rs=bind(a.rstd);
    Desc iw(nullptr,aclDestroyTensor),ow(nullptr,aclDestroyTensor),idx(nullptr,aclDestroyTensor),odx(nullptr,aclDestroyTensor),idw(nullptr,aclDestroyTensor),odw(nullptr,aclDestroyTensor),idb(nullptr,aclDestroyTensor),odb(nullptr,aclDestroyTensor);
    if(w){iw=bind(*a.weight);ow=bind(*w);} if(dx){idx=bind(*a.grad_input);odx=bind(*dx);}
    if(dw){idw=bind(*a.grad_weight);odw=bind(*dw);} if(db){idb=bind(*a.grad_bias);odb=bind(*db);}
    int64_t width=a.input.size(-1); Ints shape(aclCreateIntArray(&width,1),aclDestroyIntArray);
    bool values[]={at.need_grad_input,at.need_grad_weight,at.need_grad_bias}; Bools mask(aclCreateBoolArray(values,3),aclDestroyBoolArray);
    if(!shape||!mask)throw std::runtime_error("Ascend LayerNorm backward metadata allocation failed");
    pending_.set_owner(ctx.device.index());
    pending_.collect();
    pending_.reserve();
    auto invocation = std::make_unique<Invocation>();
    try {
      if(promoted){cast(eager_,ctx,ix.get(),ox.get(),ACL_FLOAT);cast(eager_,ctx,idy.get(),ody.get(),ACL_FLOAT);if(w)cast(eager_,ctx,iw.get(),ow.get(),ACL_FLOAT);}
      SUBMIT(aclnnLayerNormBackward,ody.get(),ox.get(),shape.get(),mean.get(),rs.get(),ow.get(),nullptr,mask.get(),odx.get(),odw.get(),odb.get());
      if(promoted){if(dx)cast(eager_,ctx,odx.get(),idx.get(),ACL_BF16);if(dw)cast(eager_,ctx,odw.get(),idw.get(),ACL_BF16);if(db)cast(eager_,ctx,odb.get(),idb.get(),ACL_BF16);}
      invocation->tensors.push_back(std::move(ix));
      invocation->tensors.push_back(std::move(ox));
      invocation->tensors.push_back(std::move(idy));
      invocation->tensors.push_back(std::move(ody));
      invocation->tensors.push_back(std::move(mean));
      invocation->tensors.push_back(std::move(rs));
      invocation->tensors.push_back(std::move(iw));
      invocation->tensors.push_back(std::move(ow));
      invocation->tensors.push_back(std::move(idx));
      invocation->tensors.push_back(std::move(odx));
      invocation->tensors.push_back(std::move(idw));
      invocation->tensors.push_back(std::move(odw));
      invocation->tensors.push_back(std::move(idb));
      invocation->tensors.push_back(std::move(odb));
      invocation->shape=std::move(shape);
      invocation->mask=std::move(mask);
      pending_.add(invocation, stream);
    } catch (...) {
      if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) std::terminate();
      throw;
    }
  }
};
#undef SUBMIT
struct ascend_aclnn_layer_norm_training final {
  static void publish(sdk::Registry &r);
};

void ascend_aclnn_layer_norm_training::publish(sdk::Registry &r) {
  const std::string f=std::string("ascend.aclnn.layer_norm_training:")+F::hash;
  const std::string b=std::string("ascend.aclnn.layer_norm_backward:")+B::hash;
  r.add<F>({f,F::hash,[](const Context &c,const F::Args &a,const F::Attrs &){return supports(c,a);},[](const Context &,const F::Args &a,const F::Attrs &){return std::make_unique<Forward>(a);},device});
  r.add<B>({b,B::hash,[](const Context &c,const B::Args &a,const B::Attrs &){return supports(c,a);},[](const Context &,const B::Args &a,const B::Attrs &){return std::make_unique<Backward>(a);},device});
  r.set_default<F>(device,f);r.set_default<B>(device,b);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_layer_norm_training)


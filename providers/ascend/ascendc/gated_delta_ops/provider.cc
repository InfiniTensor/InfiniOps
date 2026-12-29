#include <infini/ops/contracts/gated_delta_rule.h>
#include <infini/ops/contracts/gated_delta_rule_backward.h>
#include <acl/acl_rt.h>
#include "device/history_capacity.h"
#include "launch.h"
#include "../../../common/gated_delta_workspace.h"
#include "aclrtlaunch_infini_gdr_checkpoint_bf16.h"
#include "aclrtlaunch_infini_gdr_checkpoint_f32.h"
#include "aclrtlaunch_infini_gdr_forward_bf16.h"
#include "aclrtlaunch_infini_gdr_forward_f32.h"
#include "aclrtlaunch_infini_gdr_backward_bf16.h"
#include "aclrtlaunch_infini_gdr_backward_f32.h"
#include "aclrtlaunch_infini_gdr_finish_bf16.h"
#include "aclrtlaunch_infini_gdr_finish_f32.h"
#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
using Forward=contracts::GatedDeltaRule;
using Backward=contracts::GatedDeltaRuleBackward;

bool current(const Context& ctx) {
  int ordinal=-1;
  return ctx.device.type()==Device::Type::kAscend && ctx.stream &&
         aclrtGetDevice(&ordinal)==ACL_SUCCESS && ordinal>=0 &&
         ctx.device.index()==static_cast<std::size_t>(ordinal);
}
bool qualified_architecture() {
  const char* name=aclrtGetSocName();
  return name && std::strcmp(name,"Ascend910B2C")==0;
}
bool aligned_output(const Tensor& t) {
  return t.IsContiguous() && reinterpret_cast<std::uintptr_t>(t.data())%32==0;
}
void* writable(const Tensor& t) { return const_cast<void*>(t.data()); }
void check(uint32_t result,const char* operation) {
  if(result!=ACL_SUCCESS) throw std::runtime_error(std::string(operation)+" rc="+std::to_string(result));
}

struct Geometry {
  int batch,tokens,heads,key,value,window;
  explicit Geometry(const Tensor& q,const Tensor& v)
    : batch(static_cast<int>(q.size(0))),tokens(static_cast<int>(q.size(1))),
      heads(static_cast<int>(q.size(2))),key(static_cast<int>(q.size(3))),
      value(static_cast<int>(v.size(3))),
      window(static_cast<int>(std::ceil(std::sqrt(double(tokens))))) {}
  bool checkpoint_required() const {
    const auto windows=1+(tokens-1)/window;
    const uint64_t history=uint64_t(windows-1+window)*uint64_t(key)*infini_gdr::kValueTile;
    return history>uint64_t(infini_gdr::kLocalHistoryElements);
  }
  std::size_t workspace_bytes() const {
    const unsigned __int128 state=static_cast<unsigned>(key)*infini_gdr::kValueTile;
    const unsigned __int128 partial=2*static_cast<unsigned>(key)+infini_gdr::kValueTile;
    const int windows=1+(tokens-1)/window;
    const auto per_tile=state*(static_cast<unsigned>(windows-1)+window)+partial*tokens;
    const auto bytes=per_tile*batch*heads*(value/infini_gdr::kValueTile)*sizeof(float);
    if(bytes>std::numeric_limits<std::size_t>::max())
      throw std::overflow_error("Gated delta workspace size overflow");
    return static_cast<std::size_t>(bytes);
  }
};

template<class Contract>
Support supports(const Context& ctx,const typename Contract::Args& a,const typename Contract::Attrs&) {
  if(!current(ctx)||!qualified_architecture())
    return Support::No("CANN gated delta requires the qualified Ascend910B2C active device and explicit stream");
  const auto key=a.q.size(3),value=a.v.size(3);
  if(key<8||key>128||(key&(key-1))||value<infini_gdr::kValueTile||value%infini_gdr::kValueTile)
    return Support::No("CANN gated delta requires power-of-two Dk 8..128 and Dv divisible by eight");
  if(a.q.numel()>INT_MAX||a.v.numel()>INT_MAX||a.q.size(0)>INT_MAX||
     a.q.size(1)>INT_MAX||a.q.size(2)>INT_MAX||value>INT_MAX)
    return Support::No("CANN gated delta exceeds checked integer bounds");
  if(!a.q.IsContiguous()||!a.k.IsContiguous()||!a.v.IsContiguous()||
     !a.g.IsContiguous()||!a.beta.IsContiguous())
    return Support::No("CANN gated delta requires dense BTHD data and BTH gates");
  if constexpr(std::is_same_v<Contract,Forward>) {
    if(!aligned_output(a.out))return Support::No("CANN gated delta needs an aligned dense output");
  } else {
    if(!a.grad_out.IsContiguous()||!aligned_output(a.dq)||!aligned_output(a.dk)||
       !aligned_output(a.dv)||!aligned_output(a.dg)||!aligned_output(a.dbeta))
      return Support::No("CANN gated delta needs dense incoming and aligned dense outgoing gradients");
  }
  return Support::Yes();
}

template<class Contract>
class Plan final:public sdk::Implementation<Contract> {
  Geometry shape_;
  std::size_t workspace_=0;
public:
  explicit Plan(const typename Contract::Args& a):shape_(a.q,a.v) {
    if constexpr(std::is_same_v<Contract,Backward>) workspace_=shape_.workspace_bytes();
  }
  bool capture_safe() const override { return false; }
  std::size_t workspace_size_in_bytes() const override { return workspace_; }

  void execute(const Context& ctx,const typename Contract::Args& a,const typename Contract::Attrs&) override {
    if(!current(ctx))throw std::invalid_argument("Gated delta device or stream changed");
    int64_t cores=0;
    check(aclrtGetDeviceInfo(static_cast<uint32_t>(ctx.device.index()),ACL_DEV_ATTR_AICORE_CORE_NUM,&cores),"Gated delta core query");
    if(cores<1||cores>UINT32_MAX)throw std::runtime_error("Invalid Gated delta core count");
#ifdef INFINIOPS_GDR_EXPECTED_CORES
    const auto limit=infini_gdr::launch_limit(static_cast<uint32_t>(cores),
        INFINIOPS_GDR_EXPECTED_CORES,INFINIOPS_GDR_VECTOR_BLOCKS);
#else
    const auto limit=infini_gdr::launch_limit(static_cast<uint32_t>(cores));
#endif
    if(!limit)throw std::runtime_error("Static Gated delta launch profile does not match the active device");
    const auto& s=shape_;
    const auto [blocks,finish_blocks]=infini_gdr::launch_blocks(
        limit,uint64_t(s.batch)*s.heads,s.value/infini_gdr::kValueTile,s.tokens);
    const float scale=1/std::sqrt(float(s.key));
    const bool bf16=a.q.dtype()==DataType::kBFloat16;
    auto stream=static_cast<aclrtStream>(ctx.stream);
    if constexpr(std::is_same_v<Contract,Forward>) {
      auto launch=bf16?aclrtlaunch_infini_gdr_forward_bf16:aclrtlaunch_infini_gdr_forward_f32;
      check(launch(blocks,stream,writable(a.q),writable(a.k),writable(a.v),writable(a.g),writable(a.beta),
                   writable(a.out),s.batch,s.tokens,s.heads,s.key,s.value,scale),"Gated delta forward");
    } else {
      provider_detail::check_gated_delta_workspace(ctx,a,workspace_,32);
      if(s.checkpoint_required()) {
        auto checkpoint=bf16?aclrtlaunch_infini_gdr_checkpoint_bf16:aclrtlaunch_infini_gdr_checkpoint_f32;
        check(checkpoint(blocks,stream,writable(a.q),writable(a.k),writable(a.v),writable(a.g),writable(a.beta),
                         ctx.workspace,s.batch,s.tokens,s.heads,s.key,s.value,s.window,scale),"Gated delta checkpoint");
      }
      auto launch=bf16?aclrtlaunch_infini_gdr_backward_bf16:aclrtlaunch_infini_gdr_backward_f32;
      auto finish=bf16?aclrtlaunch_infini_gdr_finish_bf16:aclrtlaunch_infini_gdr_finish_f32;
      check(launch(blocks,stream,writable(a.q),writable(a.k),writable(a.v),writable(a.g),writable(a.beta),
                   writable(a.grad_out),writable(a.dv),ctx.workspace,s.batch,s.tokens,s.heads,s.key,s.value,s.window,scale),
            "Gated delta backward");
      check(finish(finish_blocks,stream,ctx.workspace,writable(a.dq),writable(a.dk),writable(a.dg),writable(a.dbeta),
                   s.batch,s.tokens,s.heads,s.key,s.value,s.window),"Gated delta finish");
    }
  }
};

template<class Contract>
void add(sdk::Registry& registry,const char* id) {
  registry.add<Contract>({id,Contract::hash,supports<Contract>,
     [](const Context&,const typename Contract::Args& a,const typename Contract::Attrs&){
       return std::make_unique<Plan<Contract>>(a);
     },Device::Type::kAscend});
  registry.set_default<Contract>(Device::Type::kAscend,id);
}
struct ascend_ascendc_gated_delta_ops final {
  static void publish(sdk::Registry& registry);
};

void ascend_ascendc_gated_delta_ops::publish(sdk::Registry& registry) {
  add<Forward>(registry,"ascend.ascendc.gated_delta_rule");
  add<Backward>(registry,"ascend.ascendc.gated_delta_rule_backward");
}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_ascendc_gated_delta_ops)

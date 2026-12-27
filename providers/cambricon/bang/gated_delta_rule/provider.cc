#include "submission.h"
#include "../../../common/gated_delta_workspace.h"
#include <infini/ops/contracts/gated_delta_rule.h>
#include <infini/ops/contracts/gated_delta_rule_backward.h>
#include <infini/rt/extensions.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
namespace gd=cambricon_delta;
using Forward=contracts::GatedDeltaRule;
using Backward=contracts::GatedDeltaRuleBackward;
constexpr auto device=Device::Type::kCambricon;

bool current(const Context &ctx) {
    int ordinal=-1;
    return ctx.device.type()==device && ctx.stream && cnrtGetDevice(&ordinal)==cnrtSuccess &&
           ordinal>=0 && ordinal==static_cast<int>(ctx.device.index());
}

int available_cores(const Context &ctx) {
    const int ordinal=static_cast<int>(ctx.device.index());
    int clusters=0,cores=0;
    if(cnrtDeviceGetAttribute(&clusters,cnrtAttrClusterCount,ordinal)!=cnrtSuccess ||
       cnrtDeviceGetAttribute(&cores,cnrtAttrMcorePerCluster,ordinal)!=cnrtSuccess ||
       clusters<=0 || cores<=0 || clusters>INT_MAX/cores) return 0;
    return clusters*cores;
}

// The staged kernels target mtp_592. Check the live queue on every rebind.
bool staging_available(const Context &ctx) {
    int isa = 0;
    if (cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, int(ctx.device.index())) != cnrtSuccess ||
        isa != 592) return false;
    const auto owner = infini::rt::runtime::CurrentGraphContext(static_cast<cnrtQueue_t>(ctx.stream));
    return owner.valid() && owner.scope == infini::rt::runtime::GraphContext::Scope::Native &&
           owner.context && owner.device == ctx.device;
}

template<class C>
Support qualify(const Context &ctx,const typename C::Args &a,const typename C::Attrs &) {
    if(!current(ctx)) return Support::No("BANG gated delta requires the active device and explicit queue");
    if(!available_cores(ctx)) return Support::No("BANG gated delta cannot query physical task capacity");
    if(a.q.dtype()!=DataType::kBFloat16 || (a.q.size(3)!=64 && a.q.size(3)!=gd::key_cap) ||
       a.v.size(3)%gd::value_tile || a.q.numel()>INT_MAX || a.v.numel()>INT_MAX)
        return Support::No("BANG gated delta requires BF16 Dk=64 or 128, Dv divisible by 32 and int32 data indices");
    if(!a.q.IsContiguous()||!a.k.IsContiguous()||!a.v.IsContiguous()||
       !a.g.IsContiguous()||!a.beta.IsContiguous())
        return Support::No("BANG gated delta requires contiguous data and gates");
    if constexpr(std::is_same_v<C,Forward>) {
        if(!a.out.IsContiguous()) return Support::No("BANG gated delta requires contiguous output");
    } else {
        if(!a.grad_out.IsContiguous()||!a.dq.IsContiguous()||!a.dk.IsContiguous()||
           !a.dv.IsContiguous()||!a.dg.IsContiguous()||!a.dbeta.IsContiguous())
            return Support::No("BANG gated delta requires contiguous gradients");
    }
    return Support::Yes();
}

void *writable(const Tensor &t) {return const_cast<void *>(t.data());}

template<class C, gd::Projection mode = gd::Projection::Direct>
class Plan final : public sdk::Implementation<C> {
    int B_,T_,H_,K_,V_,W_,blocks_;
    float scale_;
    std::size_t checkpoint_elements_=0,workspace_bytes_=0;
public:
    Plan(const Context &ctx,const typename C::Args &a)
        : B_(int(a.q.size(0))), T_(int(a.q.size(1))), H_(int(a.q.size(2))),
          K_(int(a.q.size(3))), V_(int(a.v.size(3))),
          W_(std::min(gd::window_cap,int(std::ceil(std::sqrt(double(T_)))))),
          blocks_(std::min(available_cores(ctx),B_*H_*(V_/gd::value_tile))),
          scale_(1.f/std::sqrt(float(K_))) {
        if(blocks_<=0) throw std::invalid_argument("BANG gated delta requires an available task");
        if constexpr(std::is_same_v<C,Backward>) {
            // For positive dimensions, the qualification above bounds B*T*H*K and B*T*H*V
            // by INT_MAX. On this 64-bit ABI all workspace products are representable.
            static_assert(sizeof(std::size_t)>=8);
            checkpoint_elements_=std::size_t(blocks_)*((T_-1)/W_)*gd::value_tile*K_;
            const auto partial_elements=std::size_t(B_)*T_*H_*(V_/gd::value_tile)*(2*K_+gd::value_tile);
            workspace_bytes_=sizeof(float)*(checkpoint_elements_+partial_elements);
        }
    }
    bool capture_safe() const override {return false;}
    std::size_t workspace_size_in_bytes() const override {return workspace_bytes_;}
    void execute(const Context &ctx,const typename C::Args &a,const typename C::Attrs &) override {
        if(!current(ctx)) throw std::invalid_argument("BANG gated delta device or queue changed");
        const auto *g=static_cast<const float *>(a.g.data());
        const auto *beta=static_cast<const float *>(a.beta.data());
        const auto queue=static_cast<cnrtQueue_t>(ctx.stream);
        cnrtRet_t rc;
        if constexpr(std::is_same_v<C,Forward>) {
            rc=gdr_forward_launch(a.q.data(),a.k.data(),a.v.data(),g,beta,writable(a.out),
                                  B_,T_,H_,K_,V_,scale_,blocks_,queue,mode);
        } else {
            constexpr auto alignment=gd::value_tile*sizeof(float);
            provider_detail::check_gated_delta_workspace(ctx,a,workspace_bytes_,alignment);
            auto *base=static_cast<float *>(ctx.workspace);
            // Keep the direct arithmetic and public ID, including on the unstaged fallback.
            auto launch_mode = mode;
            if constexpr (mode == gd::Projection::Direct) {
                if (K_ == gd::key_cap && staging_available(ctx))
                    launch_mode = gd::Projection::ReplayDirect;
            }
            rc=gdr_backward_launch(a.q.data(),a.k.data(),a.v.data(),g,beta,a.grad_out.data(),
                                   writable(a.dq),writable(a.dk),writable(a.dv),
                                   static_cast<float *>(writable(a.dg)),static_cast<float *>(writable(a.dbeta)),
                                   base,base+checkpoint_elements_,B_,T_,H_,K_,V_,W_,scale_,blocks_,queue,launch_mode);
        }
        if(rc!=cnrtSuccess) throw std::runtime_error("BANG gated delta launch failed: "+std::to_string(rc));
    }
};

template<class C, gd::Projection mode>
void add_staged(sdk::Registry &r, const char *name) {
    static_assert(mode == gd::Projection::Pairwise || mode == gd::Projection::StagedAdjoint);
    constexpr auto suffix = mode == gd::Projection::Pairwise ? ".pairwise_k128" : ".staged_adjoint_k128";
    // Training callers must pin both IDs before submission. Backward
    // rebuilds the state and has no way to infer the forward's arithmetic.
    r.add_variant<C>({std::string("cambricon.bang.") + name + suffix, C::hash,
        [](const Context &ctx, const typename C::Args &a, const typename C::Attrs &attrs) {
            if (a.q.size(3) != gd::key_cap)
                return Support::No(mode == gd::Projection::Pairwise
                    ? "pairwise projection requires 128 keys"
                    : "staged adjoint requires 128 keys");
            auto support = qualify<C>(ctx, a, attrs);
            if (!support) return support;
            if (!staging_available(ctx))
                return Support::No("K128 staging requires MTP592 and a queue owned by the active context");
            return Support::Yes();
        },
        [](const Context &ctx, const typename C::Args &a, const typename C::Attrs &) {
            return std::make_unique<Plan<C, mode>>(ctx, a);
        }, device});
}

template<class C>
void add(sdk::Registry &r,const char *name) {
    const auto id=std::string("cambricon.bang.")+name+":"+C::hash;
    r.add<C>({id,C::hash,qualify<C>,
        [](const Context &ctx,const typename C::Args &a,const typename C::Attrs &) {
            return std::make_unique<Plan<C>>(ctx,a);
        },device});
    r.set_default<C>(device,id);
    add_staged<C, gd::Projection::Pairwise>(r, name);
    add_staged<C, gd::Projection::StagedAdjoint>(r, name);
}
struct cambricon_bang_gated_delta_rule final {
  static void publish(sdk::Registry &r);
};

void cambricon_bang_gated_delta_rule::publish(sdk::Registry &r) {
    add<Forward>(r,"gated_delta_rule");
    add<Backward>(r,"gated_delta_rule_backward");
}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_gated_delta_rule)

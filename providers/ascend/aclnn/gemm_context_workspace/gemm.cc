#include "../../common/context_capture.h"
#include <infini/ops/contracts/gemm.h>
#include "gemm_submission.h"
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>

namespace {
using namespace infini::ops;
using Contract = contracts::Gemm;
using ascend::aclnn::check;
using ascend::aclnn::ContextGemmSubmission;
constexpr auto device = Device::Type::kAscend;

aclrtContext current(const Context &ctx) {
  aclrtContext owner = nullptr; int32_t ordinal = -1;
  check(aclrtGetCurrentContext(&owner), "read GEMM context");
  check(aclrtGetDevice(&ordinal), "read GEMM device");
  if (!owner || ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    throw std::invalid_argument("context-workspace GEMM requires its current device context");
  return owner;
}
bool compact(const Tensor &t) {
  if (t.ndim()!=2 || !t.size(0) || !t.size(1)) return false;
  const auto rows=t.size(0), cols=t.size(1);
  if (rows>static_cast<std::size_t>(std::numeric_limits<int64_t>::max()) ||
      cols>static_cast<std::size_t>(std::numeric_limits<int64_t>::max())) return false;
  const auto s0=t.stride(0), s1=t.stride(1);
  return ((rows==1 || s0==static_cast<int64_t>(cols)) && (cols==1 || s1==1)) ||
         ((rows==1 || s0==1) && (cols==1 || s1==static_cast<int64_t>(rows)));
}
struct State {
  aclrtContext owner=nullptr; aclrtStream stream=nullptr;
  std::thread::id thread; std::optional<ContextGemmSubmission> submission;
  aclOpExecutor *executor=nullptr; std::uint64_t bytes=0; bool submitted=false, failed=false;
  bool capture_qualified = false;
  bool close() noexcept {
    aclrtContext caller=nullptr;
    if (aclrtGetCurrentContext(&caller)!=ACL_SUCCESS || !caller ||
        (caller!=owner && aclrtSetCurrentContext(owner)!=ACL_SUCCESS)) return false;
    bool safe=!submitted || aclrtSynchronizeStream(stream)==ACL_SUCCESS;
    if (safe && executor) {
      safe=aclDestroyAclOpExecutor(executor)==ACL_SUCCESS;
      if (safe) executor=nullptr;
    }
    if (safe && submission) {
      submission->release_descriptors(true); submission->release_scalars(true); submission.reset();
    }
    if (caller!=owner) (void)aclrtSetCurrentContext(caller);
    return safe;
  }
};
class Plan final : public sdk::Implementation<Contract> {
 public:
  Plan(const Context &ctx,const Contract::Args &args,const Contract::Attrs &attrs)
      : state_(std::make_unique<State>()) {
    state_->owner=current(ctx); state_->stream=static_cast<aclrtStream>(ctx.stream);
    state_->thread=std::this_thread::get_id();
#ifdef INFINIOPS_ASCEND_CONTEXT_GEMM_CAPTURE
    state_->capture_qualified = ascend::capture_910b2c::matches(aclrtGetSocName());
#endif
    try {
      state_->submission.emplace(args.a,args.b,args.y,attrs.trans_a.value_or(0),
                                 attrs.trans_b.value_or(0),false,attrs.alpha.value_or(1.0f));
      if (!state_->submission->has_scalars()) throw std::runtime_error("GEMM scalar creation failed");
      const auto tensors=state_->submission->bind(nullptr,nullptr,nullptr);
      if (!tensors.self || !tensors.a || !tensors.b || !tensors.out)
        throw std::runtime_error("GEMM descriptor creation failed");
      check(state_->submission->query(tensors,&state_->bytes,&state_->executor),"query GEMM workspace");
      if (state_->bytes>std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("GEMM workspace exceeds host address range");
      if (!state_->executor) throw std::runtime_error("GEMM returned no executor");
      check(aclSetAclOpExecutorRepeatable(state_->executor),"enable GEMM executor reuse");
    } catch (...) {
      if (!state_->close()) (void)state_.release();
      throw;
    }
  }
  ~Plan() override {
    if (state_ && !state_->close()) {
      std::fputs("context-workspace GEMM: retaining resources after failed drain\n",stderr);
      (void)state_.release();
    }
  }
  bool capture_safe() const override {
    return state_->capture_qualified && !state_->failed;
  }
  std::size_t workspace_size_in_bytes() const override { return state_->bytes; }
  void execute(const Context &ctx,const Contract::Args &args,const Contract::Attrs &) override {
    auto &s=*state_;
    if (s.failed) throw std::runtime_error("context-workspace GEMM plan is retired");
    if (std::this_thread::get_id()!=s.thread || ctx.stream!=s.stream || current(ctx)!=s.owner)
      throw std::invalid_argument("context-workspace GEMM requires original thread, context and stream");
    WorkspaceLease lease;
    void *workspace=ctx.workspace; std::size_t capacity=ctx.workspace_size_in_bytes;
    if (s.bytes && !workspace && ctx.acquire_workspace) {
      lease=ctx.acquire_workspace(s.bytes); workspace=lease.data.get(); capacity=lease.size_in_bytes;
    }
    if (s.bytes && (!workspace || capacity<s.bytes))
      throw std::invalid_argument("context-workspace GEMM requires sufficient workspace");
    if (s.bytes) {
      const auto a=reinterpret_cast<std::uintptr_t>(workspace);
      const auto limit=std::numeric_limits<std::uintptr_t>::max();
      if (a%32 || s.bytes>limit-a) throw std::invalid_argument("GEMM workspace alignment or size invalid");
      for (const auto *tensor : {&args.a,&args.b,&args.y}) {
        const auto b=reinterpret_cast<std::uintptr_t>(tensor->data());
        if (tensor->numel()>limit/tensor->element_size()) throw std::invalid_argument("GEMM tensor size overflows");
        const auto n=tensor->numel()*tensor->element_size();
        if (n>limit-b || (a<b+n && b<a+s.bytes)) throw std::invalid_argument("GEMM workspace overlaps tensor or overflows");
      }
    }
    try {
      auto *a=const_cast<void *>(args.a.data()), *b=const_cast<void *>(args.b.data()), *y=const_cast<void *>(args.y.data());
      const auto tensors=s.submission->bind(a,b,y);
      check(aclSetInputTensorAddr(s.executor,0,tensors.self,y),"bind GEMM self");
      check(aclSetInputTensorAddr(s.executor,1,tensors.a,a),"bind GEMM A");
      check(aclSetInputTensorAddr(s.executor,2,tensors.b,b),"bind GEMM B");
      check(aclSetOutputTensorAddr(s.executor,0,tensors.out,y),"bind GEMM output");
      s.submitted=true;
      check(s.submission->launch(s.stream,workspace,s.bytes,s.executor),"submit GEMM");
    } catch (...) { s.failed=true; throw; }
  }
 private:
  std::unique_ptr<State> state_;
};
struct ascend_aclnn_gemm_context_workspace final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_gemm_context_workspace::publish(sdk::Registry &registry) {
  registry.add<Contract>({"ascend.aclnn.gemm.context_workspace.v1",Contract::hash,
    [](const Context &ctx,const Contract::Args &args,const Contract::Attrs &attrs) {
      if (attrs.allow_reduced_precision_reduction || !attrs.allow_split_k)
        return Support::No("GEMM implementation only qualifies the default reduction policy");
      const auto dtype=args.y.dtype();
      if (ctx.device.type()!=device || !ctx.stream || attrs.full_fp32 || args.y.ndim()!=2 ||
          !args.y.IsContiguous() || !compact(args.a) || !compact(args.b) || args.a.dtype()!=dtype ||
          args.b.dtype()!=dtype || (dtype!=DataType::kFloat32 && dtype!=DataType::kFloat16 && dtype!=DataType::kBFloat16))
        return Support::No("context-workspace GEMM requires compact rank-two matching floating matrices");
      return Support::Yes();
    },
    [](const Context &ctx,const Contract::Args &args,const Contract::Attrs &attrs) {
      return std::make_unique<Plan>(ctx,args,attrs);
    },device});
}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_gemm_context_workspace)

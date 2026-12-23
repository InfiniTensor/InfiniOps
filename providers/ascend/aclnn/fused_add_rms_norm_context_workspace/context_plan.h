#pragma once
#include "../common/first_query_guard.h"
#ifdef INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
#include "../common/decode_recording.h"
#include <optional>
#endif
#include "../../common/context_capture.h"
#include <infini/ops/contracts/fused_add_rms_norm.h>
#include <infini/ops/rules/fused_add_rms_norm_v1.h>
#include <infini/ops/rules/rms_norm_v1.h>
#include "../common/launch.h"
#include <aclnn/aclnn_base.h>
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_rms_norm.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace fused_workspace {
infini::ops::ascend::aclnn::FirstQueryGuard first_query;
using namespace infini::ops;
using Contract = contracts::FusedAddRmsNorm;
using ascend::AclTensorCache;
using ascend::aclnn::check;
namespace sizes = rules::rms_detail;
constexpr auto device = Device::Type::kAscend;

aclrtContext current(const Context &ctx) {
  aclrtContext owner = nullptr; int ordinal = -1;
  check(aclrtGetCurrentContext(&owner), "read FusedRMS context");
  check(aclrtGetDevice(&ordinal), "read FusedRMS device");
  if (!owner || ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    throw std::invalid_argument("context-workspace FusedRMS requires its current device context");
  return owner;
}
std::size_t aligned(std::size_t n) { return sizes::add(n, 31) & ~std::size_t(31); }
struct State {
  aclrtContext owner = nullptr;
  aclrtStream stream = nullptr;
  std::thread::id thread;
  AclTensorCache input, residual, weight, r32, w32, y32, rstd;
  std::array<aclOpExecutor *, 5> executors{};
  std::array<std::uint64_t, 5> bytes{};
  aclScalar *alpha = nullptr;
  float one = 1.0f;
  std::size_t total = 0, r32_offset = 0, w32_offset = 0, y32_offset = 0, rstd_offset = 0;
  bool submitted = false, failed = false;
  bool capture_qualified = false;
  std::array<aclTensor *, 7> descriptors{};
#ifdef INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
  std::optional<ascend::aclnn::DecodeRecording> recording;
#endif
  std::size_t reserve(std::size_t bytes) {
    const auto offset = aligned(total); total = sizes::add(offset, bytes); return offset;
  }
  bool close() noexcept {
    aclrtContext caller = nullptr;
    if (aclrtGetCurrentContext(&caller) != ACL_SUCCESS || !caller ||
        (caller != owner && aclrtSetCurrentContext(owner) != ACL_SUCCESS)) return false;
    bool safe = !submitted || aclrtSynchronizeStream(stream) == ACL_SUCCESS;
    if (safe) for (auto *&executor : executors) {
      if (executor && aclDestroyAclOpExecutor(executor) != ACL_SUCCESS) { safe = false; break; }
      executor = nullptr;
    }
    if (safe && alpha) { safe = aclDestroyScalar(alpha) == ACL_SUCCESS; if (safe) alpha = nullptr; }
    if (safe) for (auto *cache : {&input, &residual, &weight, &r32, &w32, &y32, &rstd}) cache->destroy();
    if (caller != owner && aclrtSetCurrentContext(caller) != ACL_SUCCESS) std::terminate();
    return safe;
  }
};

class Plan final : public sdk::Implementation<Contract> {
 public:
  Plan(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs)
      : state_(std::make_unique<State>()) {
    auto &s = *state_;
    s.owner = current(ctx); s.stream = static_cast<aclrtStream>(ctx.stream);
    s.thread = std::this_thread::get_id();
#ifdef INFINIOPS_ASCEND_CONTEXT_FUSED_RMS_CAPTURE
    s.capture_qualified = ascend::capture_910b2c::matches(aclrtGetSocName()) &&
                          ascend::capture_910b2c::fused_add_rms_norm(args.input);
#endif
    try {
#ifdef INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
      s.recording.emplace(ctx);
#endif
      s.input = AclTensorCache(args.input); s.residual = AclTensorCache(args.residual);
      s.weight = AclTensorCache(*args.weight);
      const std::vector<int64_t> shape(args.input.shape().begin(), args.input.shape().end());
      const std::vector<int64_t> outer(shape.begin(), shape.end() - 1);
      const auto width = args.input.size(-1), elements = args.input.numel();
      s.r32 = AclTensorCache(shape, ACL_FLOAT, nullptr);
      s.y32 = AclTensorCache(shape, ACL_FLOAT, nullptr);
      s.w32 = AclTensorCache({static_cast<int64_t>(width)}, ACL_FLOAT, nullptr);
      s.rstd = AclTensorCache(outer, ACL_FLOAT, nullptr);
      s.alpha = aclCreateScalar(&s.one, ACL_FLOAT);
      auto *x = s.input.get(nullptr), *r = s.residual.get(nullptr), *w = s.weight.get(nullptr);
      auto *rf = s.r32.get(nullptr), *wf = s.w32.get(nullptr), *yf = s.y32.get(nullptr), *rs = s.rstd.get(nullptr);
      if (!s.alpha || !x || !r || !w || !rf || !wf || !yf || !rs)
        throw std::runtime_error("FusedRMS descriptor creation failed");
      s.descriptors = {x, r, w, rf, wf, yf, rs};
      auto prepare = [&](std::size_t i, const char *label, auto query) {
        auto guard = first_query.enter();
        aclOpExecutor *executor = nullptr;
        const auto status = query(&s.bytes[i], &executor);
        if (!executor) {
          check(status, label);
          throw std::runtime_error("FusedRMS returned no executor");
        }
        if (status != ACL_SUCCESS)
          first_query.retire(label, status, state_);
        const auto repeat = aclSetAclOpExecutorRepeatable(executor);
        if (repeat != ACL_SUCCESS)
          first_query.retire("enable FusedRMS stage reuse", repeat, state_);
        s.executors[i] = executor;
        if (s.bytes[i] > std::numeric_limits<std::size_t>::max())
          throw std::overflow_error("FusedRMS workspace overflow");
      };
      // Preserve the original rounded residual -> FP32 RMS -> final cast order.
      prepare(0, "query rounded residual add", [&](auto *n, auto **e) { return aclnnInplaceAddGetWorkspaceSize(r, x, s.alpha, n, e); });
      prepare(1, "query residual promotion", [&](auto *n, auto **e) { return aclnnCastGetWorkspaceSize(r, ACL_FLOAT, rf, n, e); });
      prepare(2, "query weight promotion", [&](auto *n, auto **e) { return aclnnCastGetWorkspaceSize(w, ACL_FLOAT, wf, n, e); });
      prepare(3, "query rounded residual RMS", [&](auto *n, auto **e) { return aclnnRmsNormGetWorkspaceSize(rf, wf, attrs.epsilon, yf, rs, n, e); });
      prepare(4, "query normalized output cast", [&](auto *n, auto **e) { return aclnnCastGetWorkspaceSize(yf, ACL_BF16, x, n, e); });
      s.reserve(*std::max_element(s.bytes.begin(), s.bytes.end()));
      s.r32_offset = s.reserve(sizes::multiply(elements, sizeof(float)));
      s.w32_offset = s.reserve(sizes::multiply(width, sizeof(float)));
      s.y32_offset = s.reserve(sizes::multiply(elements, sizeof(float)));
      s.rstd_offset = s.reserve(sizes::multiply(elements / width, sizeof(float)));
      s.total = aligned(s.total);
    } catch (...) { if (state_ && !s.close()) (void)state_.release(); throw; }
  }
  ~Plan() override {
    if (state_ && !state_->close()) {
      std::fputs("context-workspace FusedRMS: retaining resources after failed drain\n", stderr);
      (void)state_.release();
    }
  }
  std::size_t workspace_size_in_bytes() const override { return state_->total; }
  bool capture_safe() const override {
    first_query.check();
#ifdef INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
    return !state_->failed && state_->recording->ready();
#else
    return state_->capture_qualified && !state_->failed;
#endif
  }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    auto &s = *state_;
    first_query.check();
    if (s.failed) throw std::runtime_error("context-workspace FusedRMS plan is retired");
    if (s.thread != std::this_thread::get_id() || ctx.stream != s.stream || current(ctx) != s.owner)
      throw std::invalid_argument("context-workspace FusedRMS requires original thread, context and stream");
    const auto begin = reinterpret_cast<std::uintptr_t>(ctx.workspace);
    const auto maximum = std::numeric_limits<std::uintptr_t>::max();
    if (!begin || ctx.workspace_size_in_bytes < s.total || begin % 32 || s.total > maximum - begin)
      throw std::invalid_argument("FusedRMS workspace is missing, short, unaligned or overflowing");
    for (const auto *tensor : {&args.input, &args.residual, &*args.weight}) {
      std::size_t span = 0; const auto address = reinterpret_cast<std::uintptr_t>(tensor->data());
      if (!rules::unary_detail::byte_span(*tensor, span) || span > maximum - address ||
          (begin < address + span && address < begin + s.total))
        throw std::invalid_argument("FusedRMS workspace overlaps tensor or overflows");
    }
#ifdef INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
    s.recording->begin(ctx);
#endif
    auto *arena = static_cast<std::uint8_t *>(ctx.workspace);
    try {
      auto *xp = const_cast<void *>(args.input.data()), *rp = const_cast<void *>(args.residual.data());
      auto *wp = const_cast<void *>(args.weight->data());
      auto *rfp = arena + s.r32_offset, *wfp = arena + s.w32_offset;
      auto *yfp = arena + s.y32_offset, *rsp = arena + s.rstd_offset;
      auto [x, r, w, rf, wf, yf, rs] = s.descriptors;
      const std::array<void *, 7> addresses{xp, rp, wp, rfp, wfp, yfp, rsp};
      for (std::size_t i = 0; i < addresses.size(); ++i)
        check(aclSetRawTensorAddr(s.descriptors[i], addresses[i]), "update FusedRMS descriptor");
      auto bind = [&](std::size_t stage, std::initializer_list<std::pair<aclTensor *, void *>> operands) {
        std::size_t index = 0;
        for (auto [descriptor, address] : operands)
          check(AclSetTensorAddr(s.executors[stage], index++, descriptor, address), "bind FusedRMS stage tensor");
      };
      // Complete every binding before mutating either public output.
      bind(0, {{r, rp}, {x, xp}}); bind(1, {{r, rp}, {rf, rfp}});
      bind(2, {{w, wp}, {wf, wfp}}); bind(3, {{rf, rfp}, {wf, wfp}, {yf, yfp}, {rs, rsp}});
      bind(4, {{yf, yfp}, {x, xp}});
      const std::array<decltype(&aclnnCast), 5> run{aclnnInplaceAdd, aclnnCast, aclnnCast, aclnnRmsNorm, aclnnCast};
      s.submitted = true;
      for (std::size_t i = 0; i < run.size(); ++i)
        check(run[i](arena, s.bytes[i], s.executors[i], s.stream), "submit FusedRMS stage");
#ifdef INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
      s.recording->submitted();
#endif
    } catch (...) { s.failed = true; throw; }
  }
 private:
  std::unique_ptr<State> state_;
};
} // namespace fused_workspace
} // namespace

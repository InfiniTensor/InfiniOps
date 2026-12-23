#pragma once
#include "../common/first_query_guard.h"
#ifdef INFINIOPS_ASCEND_DYNAMIC_DECODE
#include "../common/decode_recording.h"
#endif
#include "../../common/context_capture.h"
#include <infini/ops/contracts/embedding.h>
#include <infini/ops/rules/embedding_v1.h>
#include "../common/launch.h"
#include <aclnn/aclnn_base.h>
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_embedding.h>
#include <cstdio>
#include <limits>
#include <memory>
#include <thread>

namespace {
namespace embedding_workspace {
using namespace infini::ops;
ascend::aclnn::FirstQueryGuard first_query;
using Contract = contracts::Embedding;
using ascend::AclTensorCache;
using ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;

aclrtContext current(const Context &ctx) {
  aclrtContext owner = nullptr; int ordinal = -1;
  check(aclrtGetCurrentContext(&owner), "read Embedding context");
  check(aclrtGetDevice(&ordinal), "read Embedding device");
  if (!owner || ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    throw std::invalid_argument("context-workspace Embedding requires its current device context");
  return owner;
}
struct State {
  aclrtContext owner = nullptr;
  aclrtStream stream = nullptr;
  std::thread::id thread;
  AclTensorCache indices, table, output;
  aclOpExecutor *executor = nullptr;
  aclTensor *ids = nullptr, *weights = nullptr, *result = nullptr;
#ifdef INFINIOPS_ASCEND_DYNAMIC_DECODE
  std::unique_ptr<ascend::aclnn::DecodeRecording> recording;
#endif
  std::uint64_t bytes = 0;
  bool submitted = false, failed = false;
  bool capture_qualified = false;
  bool close() noexcept {
    aclrtContext caller = nullptr;
    if (aclrtGetCurrentContext(&caller) != ACL_SUCCESS || !caller ||
        (caller != owner && aclrtSetCurrentContext(owner) != ACL_SUCCESS)) return false;
    bool safe = !submitted || aclrtSynchronizeStream(stream) == ACL_SUCCESS;
    if (safe && executor) {
      safe = aclDestroyAclOpExecutor(executor) == ACL_SUCCESS;
      if (safe) executor = nullptr;
    }
    if (safe) { indices.destroy(); table.destroy(); output.destroy(); }
    if (caller != owner && aclrtSetCurrentContext(caller)!=ACL_SUCCESS) std::terminate();
    return safe;
  }
};
class Plan final : public sdk::Implementation<Contract> {
 public:
  Plan(const Context &ctx, const Contract::Args &args) : state_(std::make_unique<State>()) {
    auto &s = *state_;
    s.owner = current(ctx); s.stream = static_cast<aclrtStream>(ctx.stream);
    s.thread = std::this_thread::get_id();
#ifdef INFINIOPS_ASCEND_CONTEXT_EMBEDDING_CAPTURE
    s.capture_qualified = ascend::capture_910b2c::matches(aclrtGetSocName()) &&
                          ascend::capture_910b2c::embedding(args.input, args.weight, args.out);
#endif
    try {
      s.indices = AclTensorCache(args.input); s.table = AclTensorCache(args.weight);
      s.output = AclTensorCache(args.out);
      auto *indices = s.indices.get(nullptr), *table = s.table.get(nullptr), *out = s.output.get(nullptr);
      if (!indices || !table || !out) throw std::runtime_error("Embedding descriptor creation failed");
      s.ids = indices;
      s.weights = table;
      s.result = out;
      auto lock = first_query.enter();
      aclOpExecutor *raw = nullptr;
      const auto status = aclnnEmbeddingGetWorkspaceSize(table,indices,out,&s.bytes,&raw);
      if (status != ACL_SUCCESS || !raw)
        first_query.retire("query Embedding workspace",status,state_);
      const auto repeat = aclSetAclOpExecutorRepeatable(raw);
      if (repeat != ACL_SUCCESS)
        first_query.retire("enable Embedding executor reuse",repeat,state_);
      s.executor = raw;
      if (s.bytes > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("Embedding workspace exceeds host range");
#ifdef INFINIOPS_ASCEND_DYNAMIC_DECODE
      s.recording = std::make_unique<ascend::aclnn::DecodeRecording>(ctx);
#endif
    } catch (...) { if (state_ && !s.close()) (void)state_.release(); throw; }
  }
  ~Plan() override {
    if (state_ && !state_->close()) {
      std::fputs("context-workspace Embedding: retaining resources after failed drain\n", stderr);
      (void)state_.release();
    }
  }
  std::size_t workspace_size_in_bytes() const override { return state_->bytes; }
  bool capture_safe() const override {
    first_query.check();
#ifdef INFINIOPS_ASCEND_DYNAMIC_DECODE
    return !state_->failed && state_->recording->ready();
#else
    return state_->capture_qualified && !state_->failed;
#endif
  }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    auto &s = *state_;
    first_query.check();
    if (s.failed) throw std::runtime_error("context-workspace Embedding plan is retired");
    if (s.thread != std::this_thread::get_id() || ctx.stream != s.stream || current(ctx) != s.owner)
      throw std::invalid_argument("context-workspace Embedding requires original thread, context and stream");
    if (s.bytes) {
      const auto begin = reinterpret_cast<std::uintptr_t>(ctx.workspace);
      const auto maximum = std::numeric_limits<std::uintptr_t>::max();
      if (!begin || ctx.workspace_size_in_bytes < s.bytes || begin % 32 || s.bytes > maximum - begin)
        throw std::invalid_argument("Embedding workspace is missing, short, unaligned or overflowing");
      for (const auto *tensor : {&args.input, &args.weight, &args.out}) {
        std::size_t span = 0;
        const auto address = reinterpret_cast<std::uintptr_t>(tensor->data());
        if (!rules::unary_detail::byte_span(*tensor, span) || span > maximum - address ||
            (begin < address + span && address < begin + s.bytes))
          throw std::invalid_argument("Embedding workspace overlaps tensor or overflows");
      }
    }
#ifdef INFINIOPS_ASCEND_DYNAMIC_DECODE
    s.recording->begin(ctx);
#endif
    try {
      auto *ids = const_cast<void *>(args.input.data()), *table = const_cast<void *>(args.weight.data());
      auto *out = const_cast<void *>(args.out.data());
      auto *ids_desc=s.ids, *table_desc=s.weights, *out_desc=s.result;
      check(aclSetRawTensorAddr(ids_desc,ids), "update Embedding indices");
      check(aclSetRawTensorAddr(table_desc,table), "update Embedding table");
      check(aclSetRawTensorAddr(out_desc,out), "update Embedding result");
      if (!ids_desc || !table_desc || !out_desc) throw std::runtime_error("Embedding live descriptor missing");
      check(aclSetInputTensorAddr(s.executor, 0, table_desc, table), "bind Embedding table");
      check(aclSetInputTensorAddr(s.executor, 1, ids_desc, ids), "bind Embedding indices");
      check(aclSetOutputTensorAddr(s.executor, 0, out_desc, out), "bind Embedding output");
      s.submitted = true;
      check(aclnnEmbedding(ctx.workspace, s.bytes, s.executor, s.stream), "submit Embedding");
#ifdef INFINIOPS_ASCEND_DYNAMIC_DECODE
      s.recording->submitted();
#endif
    } catch (...) { s.failed = true; throw; }
  }
 private:
  std::unique_ptr<State> state_;
};

} // namespace embedding_workspace
} // namespace

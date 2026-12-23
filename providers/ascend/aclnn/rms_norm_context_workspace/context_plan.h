#pragma once
#include "../common/first_query_guard.h"
#ifdef INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
#include "../common/decode_recording.h"
#include <aclnnop/aclnn_cast.h>
#endif
#include "../../common/context_capture.h"
#include <infini/ops/contracts/rms_norm.h>
#include <infini/ops/rules/rms_norm_v1.h>
#include "../common/launch.h"
#include <aclnn/aclnn_base.h>
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_rms_norm.h>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
namespace rms_workspace {
using namespace infini::ops;
using ascend::aclnn::FirstQueryGuard;
FirstQueryGuard first_query;
using Contract = contracts::RmsNorm;
using ascend::AclTensorCache;
using ascend::aclnn::check;
namespace sizes = rules::rms_detail;
constexpr auto device = Device::Type::kAscend;

aclrtContext current(const Context &ctx) {
  aclrtContext owner = nullptr; int ordinal = -1;
  check(aclrtGetCurrentContext(&owner), "read RMSNorm context");
  check(aclrtGetDevice(&ordinal), "read RMSNorm device");
  if (!owner || ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    throw std::invalid_argument("context-workspace RMSNorm requires its current device context");
  return owner;
}
std::size_t aligned(std::size_t bytes) { return sizes::add(bytes, 31) & ~std::size_t(31); }
struct State {
  aclrtContext owner = nullptr;
  aclrtStream stream = nullptr;
  std::thread::id thread;
  AclTensorCache input, weight, output;
  // Borrow the initial cache entries. No unchecked cache updates on replay.
  aclTensor *x_desc = nullptr, *w_desc = nullptr, *y_desc = nullptr;
  aclTensor *rstd = nullptr;
  aclOpExecutor *executor = nullptr;
#ifdef INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
  std::optional<ascend::aclnn::DecodeRecording> recording;
  AclTensorCache promoted;
  aclTensor *fp32_desc = nullptr;
  aclOpExecutor *cast_executor = nullptr;
  std::uint64_t cast_bytes = 0;
  std::size_t cast_offset = 0, promoted_offset = 0;
#endif
  std::vector<int64_t> shape, input_strides, output_strides;
  std::uint64_t norm_bytes = 0;
  std::size_t rows = 0, row_bytes = 0, element_bytes = 0, total = 0;
  std::size_t rstd_offset = 0, input_offset = 0, output_offset = 0;
  bool pack_input = false, pack_output = false, submitted = false, failed = false;
  bool capture_qualified = false;
  std::size_t reserve(std::size_t bytes) {
    const auto offset = aligned(total);
    total = sizes::add(offset, bytes);
    return offset;
  }
  bool close() noexcept {
    aclrtContext caller = nullptr;
    if (aclrtGetCurrentContext(&caller) != ACL_SUCCESS || !caller ||
        (caller != owner && aclrtSetCurrentContext(owner) != ACL_SUCCESS)) return false;
    bool safe = !submitted || aclrtSynchronizeStream(stream) == ACL_SUCCESS;
    if (safe && executor) {
      safe = aclDestroyAclOpExecutor(executor) == ACL_SUCCESS;
      if (safe) executor = nullptr;
    }
#ifdef INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
    if (safe && cast_executor) {
      safe = aclDestroyAclOpExecutor(cast_executor) == ACL_SUCCESS;
      if (safe) cast_executor = nullptr;
    }
    if (safe) promoted.destroy();
#endif
    if (safe && rstd) {
      safe = aclDestroyTensor(rstd) == ACL_SUCCESS;
      if (safe) rstd = nullptr;
    }
    if (safe) { input.destroy(); weight.destroy(); output.destroy(); }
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
#ifdef INFINIOPS_ASCEND_CONTEXT_RMS_CAPTURE
    s.capture_qualified = ascend::capture_910b2c::matches(aclrtGetSocName()) &&
                          args.input.dtype() == args.weight.dtype();
#endif
    try {
      s.shape.assign(args.input.shape().begin(), args.input.shape().end());
      s.input_strides.assign(args.input.strides().begin(), args.input.strides().end());
      s.output_strides.assign(args.out.strides().begin(), args.out.strides().end());
      s.rows = args.input.numel() / args.input.size(-1);
      s.element_bytes = args.input.element_size();
      s.row_bytes = sizes::multiply(args.input.size(-1), s.element_bytes);
      const auto tensor_bytes = sizes::multiply(s.rows, s.row_bytes);
      s.pack_input = !args.input.IsContiguous(); s.pack_output = !args.out.IsContiguous();
      const auto dtype = ascend::ToAclDtype(args.input.dtype());
      s.input = s.pack_input ? AclTensorCache(s.shape, dtype, nullptr) : AclTensorCache(args.input);
      s.output = s.pack_output ? AclTensorCache(s.shape, dtype, nullptr) : AclTensorCache(args.out);
      s.weight = AclTensorCache(args.weight);
      std::vector<int64_t> rshape(s.shape.begin(), s.shape.end() - 1), rstrides(rshape.size());
      int64_t stride = 1;
      for (std::size_t i = rshape.size(); i; --i) { rstrides[i-1] = stride; stride *= rshape[i-1]; }
      s.rstd = aclCreateTensor(rshape.data(), rshape.size(), ACL_FLOAT, rstrides.data(),
                              0, ACL_FORMAT_ND, rshape.data(), rshape.size(), nullptr);
      auto *input = s.input.get(nullptr), *weight = s.weight.get(nullptr), *out = s.output.get(nullptr);
      s.x_desc = input;
      s.y_desc = out;
      s.w_desc = weight;
      if (!input || !weight || !out || !s.rstd) throw std::runtime_error("RMSNorm descriptor creation failed");
#ifdef INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
      s.recording.emplace(ctx);
      if (args.input.dtype() != args.weight.dtype()) {
        const auto width = args.input.size(-1);
        s.promoted = AclTensorCache({static_cast<int64_t>(width)}, ACL_FLOAT, nullptr);
        auto *dst = s.promoted.get(nullptr);
        s.fp32_desc = dst;
        if (!dst) throw std::runtime_error("missing RMSNorm promotion descriptor");
        s.cast_executor = prepare_executor([&](aclOpExecutor **out_exec) {
          return aclnnCastGetWorkspaceSize(weight, ACL_FLOAT, dst, &s.cast_bytes, out_exec);
        });
        if (s.cast_bytes > std::numeric_limits<std::size_t>::max())
          throw std::overflow_error("RMSNorm conversion workspace overflow");
        s.cast_offset = s.reserve(s.cast_bytes);
        s.promoted_offset = s.reserve(sizes::multiply(width, sizeof(float)));
        weight = dst;
      }
#endif
      s.executor = prepare_executor([&](aclOpExecutor **out_exec) {
        return aclnnRmsNormGetWorkspaceSize(input, weight, attrs.eps, out, s.rstd,
                                            &s.norm_bytes, out_exec);
      });
      if (!s.executor || s.norm_bytes > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("RMSNorm returned invalid executor or workspace size");
      norm_offset_ = s.reserve(static_cast<std::size_t>(s.norm_bytes));
      s.rstd_offset = s.reserve(sizes::multiply(s.rows, sizeof(float)));
      if (s.pack_input) s.input_offset = s.reserve(tensor_bytes);
      // Alias relationships can change on rebind. Always reserve the output
      // slot, but use it only when required by layout or exact input alias.
      s.output_offset = s.reserve(tensor_bytes);
      s.total = aligned(s.total);
    } catch (...) { if (state_ && !s.close()) (void)state_.release(); throw; }
  }
  ~Plan() override {
    if (state_ && !state_->close()) {
      std::fputs("context-workspace RMSNorm: retaining resources after failed drain\n", stderr);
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
    if (s.failed) throw std::runtime_error("context-workspace RMSNorm plan is retired");
    if (s.thread != std::this_thread::get_id() || ctx.stream != s.stream || current(ctx) != s.owner)
      throw std::invalid_argument("context-workspace RMSNorm requires original thread, context and stream");
    const auto begin = reinterpret_cast<std::uintptr_t>(ctx.workspace);
    const auto maximum = std::numeric_limits<std::uintptr_t>::max();
    if (!begin || ctx.workspace_size_in_bytes < s.total || begin % 32 || s.total > maximum - begin)
      throw std::invalid_argument("RMSNorm workspace is missing, short, unaligned or overflowing");
    for (const auto *tensor : {&args.input, &args.weight, &args.out}) {
      const auto data = reinterpret_cast<std::uintptr_t>(tensor->data()), span = sizes::span(*tensor);
      if (span > maximum - data || (begin < data + span && data < begin + s.total))
        throw std::invalid_argument("RMSNorm workspace overlaps tensor or overflows");
    }
#ifdef INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
    s.recording->begin(ctx);
#endif
    auto *arena = static_cast<std::uint8_t *>(ctx.workspace);
    auto *input = const_cast<void *>(args.input.data()), *out = const_cast<void *>(args.out.data());
    const bool stage_output = s.pack_output || (!s.pack_input && input == out);
    try {
      // The first pack may enqueue work before a later binding fails.
      s.submitted = true;
      if (s.pack_input) { copy_rows<true>(arena+s.input_offset, input, s.input_strides); input=arena+s.input_offset; }
      if (stage_output) out = arena+s.output_offset;
      auto *input_desc = s.x_desc, *out_desc = s.y_desc;
      auto *weight = const_cast<void *>(args.weight.data());
      auto *weight_desc = s.w_desc;
#ifdef INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
      // Re-read the caller's weight on every replay, including after an update.
      if (s.cast_executor) {
        auto *fp32 = arena + s.promoted_offset;
        auto *desc = s.fp32_desc;
        if (!weight_desc || !desc) throw std::runtime_error("missing RMSNorm weight descriptor");
        check(aclSetRawTensorAddr(weight_desc, weight), "update RMSNorm source descriptor");
        check(aclSetRawTensorAddr(desc, fp32), "update RMSNorm conversion descriptor");
        check(AclSetTensorAddr(s.cast_executor, 0, weight_desc, weight), "bind BF16 weight");
        check(AclSetTensorAddr(s.cast_executor, 1, desc, fp32), "bind promoted weight");
        check(aclnnCast(arena+s.cast_offset, s.cast_bytes, s.cast_executor, s.stream),
              "submit RMSNorm weight conversion");
        weight = fp32;
        weight_desc = desc;
      }
#endif
      auto *rstd = arena+s.rstd_offset;
      if (!input_desc || !out_desc || !weight_desc) throw std::runtime_error("RMSNorm live descriptor missing");
      check(aclSetRawTensorAddr(input_desc, input), "update RMSNorm input descriptor");
      if (weight_desc == s.w_desc)
        check(aclSetRawTensorAddr(weight_desc, weight), "update RMSNorm weight descriptor");
      check(aclSetRawTensorAddr(out_desc, out), "update RMSNorm output descriptor");
      check(aclSetRawTensorAddr(s.rstd, rstd), "bind RMSNorm rstd");
      check(AclSetTensorAddr(s.executor, 0, input_desc, input), "bind RMSNorm input");
      check(AclSetTensorAddr(s.executor, 1, weight_desc, weight), "bind RMSNorm weight");
      check(AclSetTensorAddr(s.executor, 2, out_desc, out), "bind RMSNorm output");
      check(AclSetTensorAddr(s.executor, 3, s.rstd, rstd), "bind RMSNorm rstd output");
      check(aclnnRmsNorm(arena+norm_offset_, s.norm_bytes, s.executor, s.stream), "submit RMSNorm");
      if (stage_output) copy_rows<false>(out, const_cast<void *>(args.out.data()), s.output_strides);
#ifdef INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
      s.recording->submitted();
#endif
    } catch (...) { s.failed = true; throw; }
  }
 private:
  template<bool Pack> void copy_rows(void *packed, void *original, const std::vector<int64_t> &strides) {
    auto &s = *state_;
    // The innermost dimension is one contiguous normalization row.
    // Copy maximal dense suffixes without crossing gaps between outer slices.
    std::size_t rows_per_copy = 1;
    for (std::size_t i = s.shape.size() - 1; i > 0; --i) {
      const auto extent = static_cast<std::size_t>(s.shape[i - 1]);
      if (extent == 1) continue;
      if (static_cast<std::size_t>(strides[i - 1]) !=
          rows_per_copy * static_cast<std::size_t>(s.shape.back())) break;
      rows_per_copy *= extent;
    }
    // Both products are bounded by the checked tensor size from prepare.
    const auto bytes = rows_per_copy * s.row_bytes;
    for (std::size_t row = 0; row < s.rows; row += rows_per_copy) {
      std::size_t remaining=row, offset=0;
      for (std::size_t i=s.shape.size()-1; i; --i) {
        const auto axis=i-1, extent=static_cast<std::size_t>(s.shape[axis]);
        offset += (remaining % extent) * static_cast<std::size_t>(strides[axis]); remaining /= extent;
      }
      auto *flat=static_cast<std::uint8_t *>(packed)+row*s.row_bytes;
      auto *strided=static_cast<std::uint8_t *>(original)+offset*s.element_bytes;
      check(aclrtMemcpyAsync(Pack ? flat : strided, bytes, Pack ? strided : flat,
                             bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, s.stream), "copy contiguous RMSNorm rows");
    }
  }
  // Until the repeatable flag is confirmed the executor is vendor-owned.
  // On ambiguity keep the descriptors and close this family in the worker.
  template <class Query>
  aclOpExecutor *prepare_executor(Query query) {
    auto lock = first_query.enter();
    aclOpExecutor *exec = nullptr;
    const auto status = query(&exec);
    if (!exec) {
      check(status, "query RMSNorm executor");
      throw std::runtime_error("RMSNorm query produced no executor");
    }
    if (status != ACL_SUCCESS) first_query.retire("query RMSNorm executor", status, state_);
    const auto repeat = aclSetAclOpExecutorRepeatable(exec);
    if (repeat != ACL_SUCCESS)
      first_query.retire("enable RMSNorm executor reuse", repeat, state_);
    return exec;
  }
  std::size_t norm_offset_ = 0;
  std::unique_ptr<State> state_;
};


} // namespace rms_workspace
} // namespace

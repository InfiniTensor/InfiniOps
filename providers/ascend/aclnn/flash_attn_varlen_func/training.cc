#include "training.h"

#include "bsh_scratch.h"
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_copy.h>
#include <aclnnop/aclnn_expand.h>
#include <aclnnop/aclnn_fill_scalar.h>
#include <aclnnop/aclnn_flash_attention_score.h>
#include <aclnnop/aclnn_flash_attention_score_grad.h>
#include <aclnnop/aclnn_log.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace infini::ops::ascend::bsh::training {
namespace {
using Shape = std::vector<int64_t>;
using AclTensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using AclArray = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;
using AclScalar = std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)>;
constexpr auto device = Device::Type::kAscend;

AclTensor descriptor(void *ptr, const Shape &shape, aclDataType dtype,
                     Shape strides = {}, Shape storage = {}, int64_t offset = 0) {
  if (strides.empty()) {
    strides.resize(shape.size(), 1);
    for (std::size_t i = shape.size(); i > 1; --i)
      strides[i - 2] = strides[i - 1] * shape[i - 1];
  }
  if (storage.empty())
    storage = shape;
  AclTensor result(aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(),
                                  offset, ACL_FORMAT_ND, storage.data(), storage.size(), ptr),
                   aclDestroyTensor);
  if (!result)
    throw std::runtime_error("CANN training attention descriptor failed");
  return result;
}

AclTensor bf16(const Tensor &tensor, bool single_batch = false) {
  Shape shape(tensor.shape().begin(), tensor.shape().end());
  if (single_batch)
    shape.insert(shape.begin(), 1);
  return descriptor(const_cast<void *>(tensor.data()), shape, ACL_BF16);
}

AclArray endpoints(const Context &ctx, const Tensor &q, const Tensor &cq,
                   const Tensor &ck, int64_t bound, Shape &ends) {
  const auto n = cq.size(0);
  std::vector<int32_t> host(n * 2);
  const auto stream = static_cast<aclrtStream>(ctx.stream);
  const auto bytes = n * sizeof(int32_t);
  check(aclrtMemcpyAsync(host.data(), bytes, cq.data(), bytes,
                        ACL_MEMCPY_DEVICE_TO_HOST, stream), "read training Q prefixes");
  const auto status = aclrtMemcpyAsync(host.data() + n, bytes, ck.data(), bytes,
                                      ACL_MEMCPY_DEVICE_TO_HOST, stream);
  check(aclrtSynchronizeStream(stream), "read training prefixes");
  check(status, "read training KV prefixes");
  if (host[0] || std::size_t(host[n - 1]) != q.size(0) ||
      !std::equal(host.begin(), host.begin() + n, host.begin() + n))
    throw std::invalid_argument("CANN training attention requires equal Q/K endpoints");
  for (std::size_t i = 1; i < n; ++i) {
    const int64_t len = int64_t(host[i]) - host[i - 1];
    if (len <= 0 || len > bound)
      throw std::invalid_argument("Invalid CANN training attention segment length");
    ends.push_back(host[i]);
  }
  AclArray result(aclCreateIntArray(ends.data(), ends.size()), aclDestroyIntArray);
  if (!result)
    throw std::runtime_error("CANN training attention endpoints descriptor failed");
  return result;
}

#ifdef INFINIOPS_ASCEND_VARLEN_D72
#ifdef INFINIOPS_ASCEND_VARLEN_D72_PIPELINE
// The dense SDPA route supplies one shared [0, S] prefix. Validate it
// on every binding, including when the caller reuses the same address.
// No native endpoint array is consumed by the dense BSND kernel.
class DensePrefix {
  alignas(64) int32_t pair_[2]{};
  aclrtStream pending_ = nullptr;

public:
  DensePrefix() = default;
  DensePrefix(const DensePrefix &) = delete;
  DensePrefix &operator=(const DensePrefix &) = delete;
  ~DensePrefix() {
    // Descriptor construction may throw while the copy is in flight.
    if (pending_)
      aclrtSynchronizeStream(pending_);
  }
  void start(aclrtStream stream, const Tensor &cu) {
    check(aclrtMemcpyAsync(pair_, sizeof(pair_), cu.data(), sizeof(pair_),
                          ACL_MEMCPY_DEVICE_TO_HOST, stream), "read dense attention prefix");
    pending_ = stream;
  }
  void validate(std::size_t tokens) {
    if (!pending_)
      return;
    check(aclrtSynchronizeStream(pending_), "finish dense attention prefix");
    pending_ = nullptr;
    if (pair_[0] != 0 || pair_[1] != static_cast<int32_t>(tokens))
      throw std::invalid_argument("Invalid CANN dense attention endpoints");
  }
};
#endif

// On CANN 9.1 a foreign stream on this device can pass capture and ID
// queries. Reading (never changing) the overflow switch checks ownership
// against the current context. Prefix readback also rules out capture.
bool eager_stream(const Context &ctx) {
  aclrtContext current = nullptr;
  aclmdlRICaptureStatus state{};
  aclmdlRI graph = nullptr;
  uint32_t ignored = 0;
  return ctx.stream && aclrtGetCurrentContext(&current) == ACL_SUCCESS && current &&
         aclrtGetStreamOverflowSwitch(ctx.stream, &ignored) == ACL_SUCCESS &&
         aclmdlRICaptureGetInfo(ctx.stream, &state, &graph) == ACL_SUCCESS &&
         state == ACL_MODEL_RI_CAPTURE_STATUS_NONE;
}
#endif

int32_t owning_device(const Context &ctx, [[maybe_unused]] const Tensor &q) {
  int32_t ordinal = -1;
  check(aclrtGetDevice(&ordinal), "training attention device");
  if (ordinal < 0 || std::size_t(ordinal) != ctx.device.index())
    throw std::invalid_argument("CANN training attention requires its owning device");
#ifdef INFINIOPS_ASCEND_VARLEN_D72
  if (q.size(2) == 72 && !eager_stream(ctx))
    throw std::invalid_argument("D72 attention requires a non-capturing stream in the active context");
#endif
  return ordinal;
}

template<class Query, class Run>
void launch(DeviceScratch::Lease &arena, aclrtStream stream, Query query, Run run,
            const char *name) {
  uint64_t bytes = 0;
  aclOpExecutor *exec = nullptr;
  check(query(&bytes, &exec), name);
  if (!exec)
    throw std::runtime_error("CANN training attention returned no executor");
  check(run(arena.get(Slot::TrainingWorkspace, bytes), bytes, exec, stream), name);
}

struct Stats {
  int64_t tokens, heads;
  AclTensor max, sum;
  void *max_ptr, *sum_ptr;
  Stats(DeviceScratch::Lease &arena, const Tensor &q, bool single_batch = false)
      : tokens(q.size(0)), heads(q.size(1)),
        max(nullptr, aclDestroyTensor), sum(nullptr, aclDestroyTensor),
        max_ptr(arena.get(Slot::TrainingMax, std::size_t(tokens) * heads * 8 * sizeof(float))),
        sum_ptr(arena.get(Slot::TrainingSum, std::size_t(tokens) * heads * 8 * sizeof(float))) {
    const Shape shape = single_batch ? Shape{1, heads, tokens, 8} : Shape{tokens, heads, 8};
    max = descriptor(max_ptr, shape, ACL_FLOAT);
    sum = descriptor(sum_ptr, shape, ACL_FLOAT);
  }

  void export_lse(DeviceScratch::Lease &arena, aclrtStream stream, const Tensor &lse,
                  const Shape &ends) {
    float one = 1.f;
    AclScalar alpha(aclCreateScalar(&one, ACL_FLOAT), aclDestroyScalar);
    if (!alpha)
      throw std::runtime_error("training attention scalar failed");
    // Native TND and BSND statistics are packed by sequence, then head,
    // then local query position, with eight identical FP32 lanes. Public
    // LSE instead indexes [head, absolute packed query token].
    int64_t begin = 0;
    for (const int64_t end : ends) {
      const int64_t length = end - begin;
      const Shape view{heads, length}, native_stride{length * 8, 8};
      const Shape storage{tokens * heads * 8};
      const auto native_offset = begin * heads * 8;
      auto lane_max = descriptor(max_ptr, view, ACL_FLOAT, native_stride, storage, native_offset);
      auto lane_sum = descriptor(sum_ptr, view, ACL_FLOAT, native_stride, storage, native_offset);
      auto log = descriptor(arena.get(Slot::TrainingLog, std::size_t(heads) * length * sizeof(float)),
                            view, ACL_FLOAT);
      auto public_out = descriptor(const_cast<void *>(lse.data()), view, ACL_FLOAT,
                                   {tokens, 1}, {heads * tokens}, begin);
      AclTensor packed(nullptr, aclDestroyTensor);
      if (length != tokens)
        packed = descriptor(arena.get(Slot::TrainingLse, std::size_t(heads) * length * sizeof(float)),
                            view, ACL_FLOAT);
      auto *result = packed ? packed.get() : public_out.get();
      launch(arena, stream, [&](auto *b, auto **e) {
        return aclnnLogGetWorkspaceSize(lane_sum.get(), log.get(), b, e);
      }, aclnnLog, "training attention LSE log");
      launch(arena, stream, [&](auto *b, auto **e) {
        return aclnnAddGetWorkspaceSize(lane_max.get(), log.get(), alpha.get(), result, b, e);
      }, aclnnAdd, "training attention LSE add");
      if (packed)
        launch(arena, stream, [&](auto *b, auto **e) {
          return aclnnInplaceCopyGetWorkspaceSize(public_out.get(), packed.get(), b, e);
        }, aclnnInplaceCopy, "write packed public training LSE");
      begin = end;
    }
  }

  void import_lse(DeviceScratch::Lease &arena, aclrtStream stream, const Tensor &lse,
                  const Shape &ends) {
    // exp(score - LSE)/1 is the same softmax; rebuild the private native
    // representation in per-sequence H,S order without retaining forward state.
    float one = 1.f;
    AclScalar value(aclCreateScalar(&one, ACL_FLOAT), aclDestroyScalar);
    if (!value)
      throw std::runtime_error("training attention gradient scalar failed");
    int64_t begin = 0;
    for (const int64_t end : ends) {
      const int64_t length = end - begin;
      const Shape expanded_shape{heads, length, 8};
      auto input = descriptor(const_cast<void *>(lse.data()), {heads, length, 1}, ACL_FLOAT,
                              {tokens, 1, 1}, {tokens * heads}, begin);
      auto native_view = descriptor(max_ptr, expanded_shape, ACL_FLOAT, {},
                                    {tokens * heads * 8}, begin * heads * 8);
      AclArray expanded(aclCreateIntArray(expanded_shape.data(), expanded_shape.size()), aclDestroyIntArray);
      if (!expanded)
        throw std::runtime_error("training attention gradient expand shape failed");
      AclTensor packed(nullptr, aclDestroyTensor);
      if (length != tokens)
        packed = descriptor(arena.get(Slot::TrainingLse, std::size_t(heads) * length * 8 * sizeof(float)),
                            expanded_shape, ACL_FLOAT);
      auto *result = packed ? packed.get() : native_view.get();
      launch(arena, stream, [&](auto *b, auto **e) {
        return aclnnExpandGetWorkspaceSize(input.get(), expanded.get(), result, b, e);
      }, aclnnExpand, "expand training LSE for native gradient");
      if (packed)
        launch(arena, stream, [&](auto *b, auto **e) {
          return aclnnInplaceCopyGetWorkspaceSize(native_view.get(), packed.get(), b, e);
        }, aclnnInplaceCopy, "write private training gradient stats");
      begin = end;
    }
    launch(arena, stream, [&](auto *b, auto **e) {
      return aclnnInplaceFillScalarGetWorkspaceSize(sum.get(), value.get(), b, e);
    }, aclnnInplaceFillScalar, "fill training softmax sum");
  }
};

template<class A, class AT>
bool geometry(const Context &ctx, const A &a, const AT &at, const Tensor *lse) {
  int32_t ordinal = -1;
  if (!ctx.stream || ctx.device.type() != device ||
      aclrtGetDevice(&ordinal) != ACL_SUCCESS || ordinal < 0 ||
      static_cast<std::size_t>(ordinal) != ctx.device.index() || a.q.dtype() != DataType::kBFloat16 ||
      !a.q.IsContiguous() || !a.k.IsContiguous() || !a.v.IsContiguous() ||
      !a.out.IsContiguous() || (lse && !lse->IsContiguous()) ||
      !a.cu_seqlens_q.IsContiguous() || !a.cu_seqlens_k.IsContiguous() ||
      a.cu_seqlens_q.size(0) != a.cu_seqlens_k.size(0) || a.cu_seqlens_q.size(0) < 2 ||
      !a.q.size(0) || a.q.size(0) != a.k.size(0) || a.q.size(0) > std::numeric_limits<int32_t>::max() ||
      !a.q.size(1) || a.q.size(1) > 128 ||
      !a.k.size(1) || a.q.size(1) % a.k.size(1) ||
      a.q.size(0) > std::size_t(std::numeric_limits<int32_t>::max()) / (a.q.size(1) * 8) ||
      at.window_size != std::vector<int64_t>{-1, -1} ||
      at.max_seqlen_q <= 0 || at.max_seqlen_q != at.max_seqlen_k)
    return false;
#ifdef INFINIOPS_ASCEND_VARLEN_D72
  if (a.q.size(2) == 72)
    return !at.causal && a.cu_seqlens_q.size(0) == 2 &&
           a.q.size(1) == a.k.size(1) && a.q.size(1) == 16 &&
           std::size_t(at.max_seqlen_q) == a.q.size(0) && at.max_seqlen_q <= 4096 &&
           eager_stream(ctx);
#endif
  return lse && (a.q.size(2) == 64 || a.q.size(2) == 128) && at.max_seqlen_q <= 2048;
}

// CANN sparse mode 0 uses both the optional mask and the visible token
// window. Forward and backward must agree on both for full attention.
struct Pattern {
  AclTensor mask{nullptr, aclDestroyTensor};
  int64_t next_tokens;
  Pattern(DeviceScratch::Lease &arena, bool causal, int64_t side)
      : next_tokens(causal ? 0 : std::numeric_limits<int32_t>::max()) {
    if (causal)
      mask = descriptor(arena.training_mask(side), {side, side}, ACL_BOOL);
  }
};

using F = contracts::FlashAttnVarlenFunc;
using G = contracts::FlashAttnVarlenBackward;
class Backward final : public sdk::Implementation<G> {
public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const G::Args &a, const G::Attrs &at) override {
    const auto stream = static_cast<aclrtStream>(ctx.stream);
    Shape ends;
    const auto ordinal = owning_device(ctx, a.q);
    auto prefix = endpoints(ctx, a.q, a.cu_seqlens_q, a.cu_seqlens_k, at.max_seqlen_q, ends);
    auto arena = borrow_scratch(ordinal, stream);
    auto q = bf16(a.q), k = bf16(a.k), v = bf16(a.v), y = bf16(a.out), dy = bf16(a.grad_out);
    auto dq = bf16(a.dq), dk = bf16(a.dk), dv = bf16(a.dv);
    Pattern pattern(arena, at.causal, at.max_seqlen_q);
    auto empty = descriptor(arena.get(Slot::TrainingDummy, 64), {0}, ACL_BF16);
    Stats stats(arena, a.q);
    stats.import_lse(arena, stream, a.softmax_lse, ends);
    char layout[] = "TND";
    launch(arena, stream, [&](auto *bytes, auto **exec) {
      return aclnnFlashAttentionUnpaddingScoreGradGetWorkspaceSize(
          q.get(), k.get(), v.get(), dy.get(), nullptr, nullptr, nullptr, pattern.mask.get(),
          stats.max.get(), stats.sum.get(), nullptr, y.get(), nullptr, prefix.get(), prefix.get(),
          at.softmax_scale.value_or(1. / std::sqrt(double(a.q.size(2)))), 1.,
          std::numeric_limits<int32_t>::max(), pattern.next_tokens, a.q.size(1), layout, 0, 0,
          dq.get(), dk.get(), dv.get(), empty.get(), bytes, exec);
    }, aclnnFlashAttentionUnpaddingScoreGrad, "CANN training attention backward");
    arena.finish();
  }
};
} // namespace

bool supports(const Context &ctx, const F::Args &a, const F::Attrs &at) {
  return !a.block_table && !a.alibi_slopes &&
         geometry(ctx, a, at, a.softmax_lse ? &*a.softmax_lse : nullptr);
}

void submit(const Context &ctx, const F::Args &a, const F::Attrs &at) {
  const auto stream = static_cast<aclrtStream>(ctx.stream);
  Shape ends;
  const auto ordinal = owning_device(ctx, a.q);
  // For one full sequence, packed [T,N,D] is already [1,S,N,D].
  // CANN's dense tiling avoids the varlen kernel without a transpose.
  // Both APIs expose identical per-head FP32 stats for one sequence.
#ifdef INFINIOPS_ASCEND_VARLEN_D72
  const bool single_batch = a.q.size(2) == 72;
#else
  constexpr bool single_batch = false;
#endif
  AclArray prefix(nullptr, aclDestroyIntArray);
#ifdef INFINIOPS_ASCEND_VARLEN_D72_PIPELINE
  DensePrefix shared;
  if (single_batch && a.cu_seqlens_q.data() == a.cu_seqlens_k.data()) {
    shared.start(stream, a.cu_seqlens_q);
    if (a.softmax_lse)
      ends.push_back(a.q.size(0));
  } else
#endif
    prefix = endpoints(ctx, a.q, a.cu_seqlens_q, a.cu_seqlens_k, at.max_seqlen_q, ends);
  auto q = bf16(a.q, single_batch), k = bf16(a.k, single_batch);
  auto v = bf16(a.v, single_batch), y = bf16(a.out, single_batch);
#ifdef INFINIOPS_ASCEND_VARLEN_D72_PIPELINE
  shared.validate(a.q.size(0));
#endif
  auto arena = borrow_scratch(ordinal, stream);
  Pattern pattern(arena, at.causal, at.max_seqlen_q);
  auto empty = descriptor(arena.get(Slot::TrainingDummy, 64), {0}, ACL_BF16);
  Stats stats(arena, a.q, single_batch);
  const double scale = at.softmax_scale.value_or(1. / std::sqrt(double(a.q.size(2))));
  constexpr auto full = std::numeric_limits<int32_t>::max();
#ifdef INFINIOPS_ASCEND_VARLEN_D72
  if (single_batch) {
    char layout[] = "BSND";
    launch(arena, stream, [&](auto *bytes, auto **exec) {
      return aclnnFlashAttentionScoreGetWorkspaceSize(
          q.get(), k.get(), v.get(), nullptr, nullptr, nullptr, nullptr, nullptr,
          scale, 1., full, full, a.q.size(1), layout, 0, 0,
          stats.max.get(), stats.sum.get(), empty.get(), y.get(), bytes, exec);
    }, aclnnFlashAttentionScore, "CANN single-sequence attention forward");
  } else
#endif
  {
    char layout[] = "TND";
    launch(arena, stream, [&](auto *bytes, auto **exec) {
      return aclnnFlashAttentionVarLenScoreGetWorkspaceSize(
          q.get(), k.get(), v.get(), nullptr, nullptr, nullptr, pattern.mask.get(), nullptr,
          prefix.get(), prefix.get(), scale, 1., full, pattern.next_tokens, a.q.size(1), layout, 0, 0,
          stats.max.get(), stats.sum.get(), empty.get(), y.get(), bytes, exec);
    }, aclnnFlashAttentionVarLenScore, "CANN training attention forward");
  }
  if (a.softmax_lse)
    stats.export_lse(arena, stream, *a.softmax_lse, ends);
  arena.finish();
}

void register_backward(sdk::Registry &registry) {
  const auto id = std::string("pilot.ascend.cann91.flash_attn_varlen_training_backward.0:") + G::hash;
  registry.add<G>({
      id, G::hash,
      [](const Context &ctx, const G::Args &a, const G::Attrs &at) {
        if (!geometry(ctx, a, at, &a.softmax_lse) || !a.grad_out.IsContiguous() ||
            !a.dq.IsContiguous() || !a.dk.IsContiguous() || !a.dv.IsContiguous())
          return Support::No("CANN packed training attention requires supported dense BF16 self-attention geometry and no local window");
        return Support::Yes();
      },
      [](const Context &, const G::Args &, const G::Attrs &) {
        return std::make_unique<Backward>();
      }, device});
  registry.set_default<G>(device, id);
}
} // namespace infini::ops::ascend::bsh::training

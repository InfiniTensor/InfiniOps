#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include <infini/ops/contracts/attention_with_kv_cache.h>
#include <flash_attn/flash_attn.h>
#include <common/maca_bfloat16.h>
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
#include "../stream_context.h"
#include <initializer_list>
#include <type_traits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>

#include <cmath>
#include <limits>
#include <memory>
#include <deque>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::FlashAttnVarlenFunc;
constexpr auto device = Device::Type::kMetax;

constexpr std::size_t workspace_alignment = 256;

std::size_t checked_add(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::overflow_error("attention workspace addition overflow");
  return a + b;
}

std::size_t checked_multiply(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::overflow_error("attention workspace multiplication overflow");
  return a * b;
}

std::size_t align_workspace(std::size_t offset) {
  return checked_add(offset, workspace_alignment - 1) & ~(workspace_alignment - 1);
}

std::uint8_t *checked_workspace(const Context &context, std::size_t bytes,
                           std::initializer_list<const infini::ops::Tensor *> tensors) {
  if (!context.workspace || context.workspace_size_in_bytes < bytes)
    throw std::invalid_argument("MetaX attention workspace is missing or undersized");
  const auto base = reinterpret_cast<std::uintptr_t>(context.workspace);
  const auto end = checked_add(base, bytes);
  for (const auto *tensor : tensors) {
    if (!tensor->numel()) continue;
    std::size_t span = 1;
    for (std::size_t i = 0; i < tensor->ndim(); ++i) {
      if (tensor->stride(i) < 0)
        throw std::invalid_argument("MetaX attention workspace check requires nonnegative strides");
      span = checked_add(span, checked_multiply(tensor->size(i) - 1, tensor->stride(i)));
    }
    const auto begin = reinterpret_cast<std::uintptr_t>(tensor->data());
    const auto limit = checked_add(begin, checked_multiply(span, tensor->element_size()));
    if (base < limit && begin < end)
      throw std::invalid_argument("MetaX attention workspace overlaps a tensor");
  }
  return reinterpret_cast<std::uint8_t *>(align_workspace(base));
}


using Backward = contracts::FlashAttnVarlenBackward;
#if defined(INFINIOPS_METAX_MCFLASH_D72_SAVED_FORWARD)
#include "d72_lse.cuh"
#endif
#if defined(INFINIOPS_METAX_MCFLASH_D72_PAIRED)
#include "d72_backward.cuh"
#endif

constexpr bool paired_d72(std::size_t length) {
#if defined(INFINIOPS_METAX_MCFLASH_D72_PAIRED)
  return length == 4096;
#else
  (void)length;
  return false;
#endif
}

// The native [B,H,max_q] LSE has the same order as packed [H,T] only
// for a single sequence. Keep this contract separate from inference.
bool dense_aligned(const infini::ops::Tensor &t, std::size_t alignment) {
  return t.IsContiguous() && reinterpret_cast<std::uintptr_t>(t.data()) % alignment == 0;
}

// Rotary embedding arithmetic may materialize Q and K head-major. Only
// accept these dense permutations; explicit pitched/gapped views fall back.
bool training_qkv(const infini::ops::Tensor &q, const infini::ops::Tensor &k,
                  const infini::ops::Tensor &v) {
  const auto by_head = [](const infini::ops::Tensor &t) {
    return t.stride(2)==1 && t.stride(0)==std::ptrdiff_t(t.size(2)) &&
         t.stride(1)==std::ptrdiff_t(t.size(0)*t.size(2)) &&
         reinterpret_cast<std::uintptr_t>(t.data())%16==0;
  };
  if (dense_aligned(q,16) && dense_aligned(k,16)) return dense_aligned(v,16);
  return by_head(q) && by_head(k) && (dense_aligned(v,16) || by_head(v));
}

template<class Args, class Attrs>
Support trainable(const Args &a, const Attrs &at, const infini::ops::Tensor &lse) {
  const auto length = a.q.size(0), heads = a.q.size(1), width = a.q.size(2);
  const float scale = static_cast<float>(at.softmax_scale.value_or(1.0 / std::sqrt(double(width))));
  const auto keys = a.k.size(0);
  // Rectangular causal masks need verified bottom-right alignment in both vendor calls.
#if defined(INFINIOPS_METAX_MCFLASH_D72_SAVED_FORWARD)
  if (width == d72::width) {
    // Only the explicitly selected forward accepts unpaired lengths.
    constexpr bool forward = std::is_same_v<Args, Contract::Args>;
    if (length < 2 || (forward ? length > 4096 : !paired_d72(length)) ||
        keys != length || at.causal || heads != d72::heads || a.k.size(1) != heads)
      return Support::No("domain.shape: unsupported D72 training length, mask or head count");
    if (!a.q.IsContiguous() || !a.k.IsContiguous() || !a.v.IsContiguous())
      return Support::No("domain.layout: D72 training requires contiguous Q, K and V");
  } else
#endif
  {
    if (length < 2 || length > 1536 || keys < 2 || keys > 1536 || (at.causal && keys != length))
      return Support::No("domain.shape: packed attention requires 2..1536 tokens and square causal masks");
    if (heads > 32 || (width != 64 && width != 128))
      return Support::No("domain.shape: packed attention requires at most 32 heads of width 64 or 128");
  }
  if (a.cu_seqlens_q.size(0) != 2 || a.cu_seqlens_k.size(0) != 2 ||
      static_cast<std::size_t>(at.max_seqlen_q) != length ||
      static_cast<std::size_t>(at.max_seqlen_k) != keys)
    return Support::No("domain.shape: packed attention requires one sequence with exact length bounds");
  if (a.q.dtype() != DataType::kBFloat16)
    return Support::No("domain.dtype: packed attention requires BF16");
  if (at.window_size.size() != 2 || at.window_size[0] != -1 || at.window_size[1] != -1 ||
      !(scale > 0) || !std::isfinite(scale))
    return Support::No("domain.attribute: requires unrestricted window and finite positive scale");
  if (!training_qkv(a.q, a.k, a.v) || !dense_aligned(a.out, 16) ||
      !dense_aligned(a.cu_seqlens_q, 4) || !dense_aligned(a.cu_seqlens_k, 4) ||
      !dense_aligned(lse, alignof(float)))
    return Support::No("domain.layout: packed attention requires aligned dense views");
  return Support::Yes();
}

// Only the vendor dQ accumulator uses a 128-wide tile for D72. All
// public tensors, both vendor calls and the softmax scale use width 72.
constexpr std::size_t accumulator_width(std::size_t width) {
  return width == 72 ? 128 : width;
}

struct TrainingWorkspace {
  std::size_t rounded, lse_bytes, lse_region, d, accumulation, dk, dv, bytes;
  TrainingWorkspace(std::size_t t, std::size_t keys, std::size_t heads, std::size_t width, bool grouped) {
    // Sizes are bounded by trainable(). Reserve aligned padded rows for the
    // vendor's vector accesses, and copy only logical LSE elements.
    rounded = (t+127)/128*128;
    lse_bytes = t*heads*sizeof(float);
    lse_region = align_workspace(rounded*heads*sizeof(float)) + workspace_alignment;
    d = lse_region;
    accumulation = d + lse_region;
    dk = accumulation + align_workspace((rounded+128)*heads*accumulator_width(width)*sizeof(float));
    const auto expanded = grouped ? align_workspace(keys*heads*width*sizeof(std::uint16_t)) : 0;
    dv = dk + expanded;
    bytes = dv + expanded + workspace_alignment - 1;
  }
};

void training_check(mcError_t result, const char *operation) {
  if (result != mcSuccess)
    throw std::runtime_error(std::string(operation) + ": " + std::to_string(int(result)));
}

// Saved LSE signals a training request on the default route. A generic
// backward domain may qualify even when the native VJP cannot run. Keep
// unpaired D72 forward available only by its explicit provider ID.
Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs,
                 bool standalone_d72) {
  if (!ctx.stream) return Support::No("MetaX native varlen attention requires an explicit stream");
  if (args.softmax_lse && !metax::owns_stream(ctx))
    return Support::No("MetaX native attention training requires an owning stream");
  const bool saved_d72 = args.softmax_lse && args.q.size(2) == 72;
  if (standalone_d72 && !saved_d72)
    return Support::No("MetaX standalone D72 forward requires a saved D72 request");
  if (saved_d72 && !standalone_d72 && !paired_d72(args.q.size(0)))
    return Support::No("MetaX saved D72 forward requires its standalone provider");
  constexpr auto max = std::numeric_limits<int>::max();
  if (args.block_table || args.alibi_slopes)
    return Support::No("domain.optional: packed attention does not accept page tables or ALiBi");
  if (args.softmax_lse)
    return trainable(args, attrs, *args.softmax_lse);
  if (attrs.max_seqlen_q <= 0 || attrs.max_seqlen_q > max ||
      attrs.max_seqlen_k <= 0 || attrs.max_seqlen_k > max)
    return Support::No("domain.shape: expected positive int32 sequence bounds");
  if (attrs.window_size.size() != 2 || attrs.window_size[0] != -1 || attrs.window_size[1] != -1 ||
      (attrs.softmax_scale && !std::isfinite(static_cast<float>(*attrs.softmax_scale))))
    return Support::No("domain.attribute: requires unrestricted window and finite scale");
  if (args.q.dtype() != DataType::kFloat16 && args.q.dtype() != DataType::kBFloat16)
    return Support::No("domain.dtype: requires FP16 or BF16");
  if (args.q.size(-1) > 256 || args.q.size(-1) % 8)
    return Support::No("domain.shape: head width must be a multiple of 8 up to 256");
  if (!args.cu_seqlens_q.IsContiguous() || !args.cu_seqlens_k.IsContiguous())
    return Support::No("domain.layout: cumulative lengths must be contiguous");
  for (const auto *tensor : {&args.q, &args.k, &args.v, &args.out,
                             &args.cu_seqlens_q, &args.cu_seqlens_k}) {
    for (int i = 0; i < tensor->ndim(); ++i)
      if (tensor->size(i) > max || tensor->stride(i) < 0 || tensor->stride(i) > max)
        return Support::No("MetaX attention descriptor exceeds int range");
    if (tensor->stride(-1) != 1)
      return Support::No("MetaX attention requires unit last stride");
  }
  if (args.q.size(0) && args.q.size(1) > std::numeric_limits<std::size_t>::max() / args.q.size(0) / sizeof(float))
    return Support::No("MetaX attention workspace size overflow");
  return Support::Yes();
}

class Descriptors {
  struct Releaser { void operator()(::Tensor *tensor) const { if (tensor) release_tensor(tensor); } };
  using Descriptor = std::unique_ptr<::Tensor, Releaser>;
  struct Batch { mcEvent_t event; std::vector<Descriptor> descriptors; };
  std::vector<Descriptor> current_;
  std::deque<Batch> pending_;

public:
  ~Descriptors() {
    for (auto &batch : pending_) {
      if (!batch.event) continue;
      if (mcEventSynchronize(batch.event) != mcSuccess) std::terminate();
      if (mcEventDestroy(batch.event) != mcSuccess) std::terminate();
    }
  }
  void collect() {
    while (!pending_.empty()) {
      auto status = mcEventQuery(pending_.front().event);
      if (status == mcErrorNotReady) break;
      if (status != mcSuccess) throw std::runtime_error("MetaX attention event query failed");
      if (mcEventDestroy(pending_.front().event) != mcSuccess) std::terminate();
      pending_.pop_front();
    }
  }
  void retain(Tensor_t result) {
    if (!result) throw std::runtime_error("MetaX attention descriptor creation failed");
    Descriptor owner(result);
    current_.push_back(std::move(owner));
  }
  // A descriptor may fail to construct after earlier ones succeeded.
  // Submission moves ownership to pending_. Only unsubmitted entries remain.
  struct SubmissionScope {
    Descriptors &owner;
    ~SubmissionScope() { owner.current_.clear(); }
  };
  void submitted(mcStream_t stream) {
    mcEvent_t event{};
    try { pending_.emplace_back(); }
    catch (...) {
      if (mcStreamSynchronize(stream) != mcSuccess) std::terminate();
      throw;
    }
    if (mcEventCreateWithFlags(&event, mcEventDisableTiming) != mcSuccess ||
        mcEventRecord(event, stream) != mcSuccess) {
      if (mcStreamSynchronize(stream) != mcSuccess) std::terminate();
      if (event) mcEventDestroy(event);
      current_.clear();
      pending_.pop_back();
      throw std::runtime_error("MetaX attention event record failed");
    }
    pending_.back().event = event;
    pending_.back().descriptors.swap(current_);
  }
  Tensor_t tensor(const infini::ops::Tensor &t) {
    auto type = t.dtype() == DataType::kFloat16 ? MCFLASHATTN_DATATYPE_FP16 :
                t.dtype() == DataType::kBFloat16 ? MCFLASHATTN_DATATYPE_BF16 : MCFLASHATTN_DATATYPE_INT32;
    Tensor_t result = nullptr;
    if (t.ndim() == 1)
      result = make_tensor1d(const_cast<void *>(t.data()), type, int(t.size(0)), int(t.stride(0)));
    else if (t.ndim() == 3)
      result = make_tensor3d(const_cast<void *>(t.data()), type, int(t.size(0)), int(t.size(1)), int(t.size(2)),
                             int(t.stride(0)), int(t.stride(1)), int(t.stride(2)));
    else if (t.ndim() == 2)
      result = make_tensor2d(const_cast<void *>(t.data()), type, int(t.size(0)), int(t.size(1)), int(t.stride(0)), int(t.stride(1)));
    else if (t.ndim() == 4)
      result = make_tensor4d(const_cast<void *>(t.data()), type, int(t.size(0)), int(t.size(1)), int(t.size(2)), int(t.size(3)),
                             int(t.stride(0)), int(t.stride(1)), int(t.stride(2)), int(t.stride(3)));
    retain(result);
    return result;
  }
};

class VarlenPlan final : public sdk::Implementation<Contract> {
  Descriptors descriptors_;
  std::size_t bytes_;
public:
  explicit VarlenPlan(const Contract::Args &args) : bytes_(args.softmax_lse
      ? TrainingWorkspace(args.q.size(0), args.k.size(0), args.q.size(1), args.q.size(2), false).lse_region + workspace_alignment - 1
      : args.q.size(0) * args.q.size(1) * sizeof(float)) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) override {
    descriptors_.collect();
    Descriptors::SubmissionScope submission{descriptors_};
    auto *workspace = args.softmax_lse
        ? checked_workspace(ctx, bytes_, {&args.q, &args.k, &args.v, &args.out,
                                          &args.cu_seqlens_q, &args.cu_seqlens_k, &*args.softmax_lse})
        : static_cast<std::uint8_t *>(ctx.workspace);
    const auto q = descriptors_.tensor(args.q), k = descriptors_.tensor(args.k), v = descriptors_.tensor(args.v), out = descriptors_.tensor(args.out);
    const auto cuq = descriptors_.tensor(args.cu_seqlens_q), cuk = descriptors_.tensor(args.cu_seqlens_k);
    const auto lse = args.softmax_lse
        ? make_contiguous_tensor3d(workspace, MCFLASHATTN_DATATYPE_FP32, 1, int(args.q.size(1)), int(args.q.size(0)))
        : make_contiguous_tensor3d(workspace, MCFLASHATTN_DATATYPE_FP32, int(args.q.size(1)), int(args.q.size(0)), 1);
    if (!lse) throw std::runtime_error("MetaX attention workspace descriptor creation failed");
    descriptors_.retain(lse);
    float scale = float(attrs.softmax_scale.value_or(1.0 / std::sqrt(double(args.q.size(-1)))));
    auto status = mha_varlen_fwd(args.cu_seqlens_q.size(0) - 1, args.q.size(0), args.q.size(1),
      args.k.size(0), args.k.size(1), args.q.size(2), q, k, v, out, cuq, cuk, nullptr, nullptr,
      lse, nullptr, nullptr, int(attrs.max_seqlen_q), int(attrs.max_seqlen_k), 0, scale,
      attrs.causal, -1, -1, static_cast<mcStream_t>(ctx.stream), nullptr);
    descriptors_.submitted(static_cast<mcStream_t>(ctx.stream));
    if (status != MCFLASHATTN_STATUS_SUCCESS)
      throw std::runtime_error("MetaX mha_varlen_fwd failed: " + std::to_string(int(status)));
#if defined(INFINIOPS_METAX_MCFLASH_D72_SAVED_FORWARD)
    if (args.softmax_lse && args.q.size(2) == d72::width) {
      const int count = int(args.softmax_lse->numel());
      d72::save_lse<<<(count+255)/256,256,0,static_cast<mcStream_t>(ctx.stream)>>>(
          static_cast<const d72::B *>(args.q.data()), static_cast<const d72::B *>(args.k.data()),
          reinterpret_cast<const float *>(workspace),
          static_cast<float *>(const_cast<void *>(args.softmax_lse->data())), int(args.q.size(0)), scale);
      training_check(mcPeekAtLastError(), "MetaX D72 saved LSE");
      return;
    }
#endif
    if (args.softmax_lse)
      training_check(mcMemcpyAsync(const_cast<void *>(args.softmax_lse->data()), workspace,
          args.softmax_lse->numel()*sizeof(float), mcMemcpyDeviceToDevice,
          static_cast<mcStream_t>(ctx.stream)), "MetaX attention saved LSE output");
  }
};

using KV = contracts::FlashAttnWithKvcache;
Support supports_kv(const KV::Args &args, const KV::Attrs &attrs) {
  if (!args.block_table || !args.cache_seqlens || args.k || args.v || args.rotary_cos ||
      args.rotary_sin || args.cache_batch_idx || args.cache_leftpad || args.alibi_slopes ||
      args.softmax_lse || args.q.size(1) != 1 || attrs.softcap != 0 ||
      (attrs.num_splits != 0 && attrs.num_splits != 1) || attrs.window_size.size() != 2 ||
      attrs.window_size[0] != -1 || attrs.window_size[1] != -1 ||
      (attrs.softmax_scale && !std::isfinite(static_cast<float>(*attrs.softmax_scale))))
    return Support::No("MetaX native KV attention supports single-token read-only paged attention");
  if ((args.q.dtype() != DataType::kFloat16 && args.q.dtype() != DataType::kBFloat16) ||
      args.q.size(-1) > 256 || args.q.size(-1) % 8 || !args.cache_seqlens->IsContiguous() ||
      !args.block_table->IsContiguous())
    return Support::No("MetaX native KV attention unsupported dtype or layout");
  constexpr auto max = std::numeric_limits<int>::max();
  for (const auto *tensor : {&args.q, &args.k_cache, &args.v_cache, &args.out,
                             &*args.cache_seqlens, &*args.block_table}) {
    for (int i = 0; i < tensor->ndim(); ++i)
      if (tensor->size(i) > max || tensor->stride(i) < 0 || tensor->stride(i) > max)
        return Support::No("MetaX attention descriptor exceeds int range");
    if (tensor->stride(-1) != 1) return Support::No("MetaX attention requires unit last stride");
  }
  if (args.q.size(0) && args.q.size(2) > std::numeric_limits<std::size_t>::max() / args.q.size(0) / sizeof(float))
    return Support::No("MetaX attention workspace size overflow");
  return Support::Yes();
}

class KVPlan final : public sdk::Implementation<KV> {
  Descriptors descriptors_;
  std::size_t bytes_;
public:
  explicit KVPlan(const KV::Args &args) : bytes_(args.q.size(0) * args.q.size(2) * sizeof(float)) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const KV::Args &args, const KV::Attrs &attrs) override {
    descriptors_.collect();
    auto q = descriptors_.tensor(args.q), k = descriptors_.tensor(args.k_cache), v = descriptors_.tensor(args.v_cache);
    auto lengths = descriptors_.tensor(*args.cache_seqlens), pages = descriptors_.tensor(*args.block_table);
    auto out = descriptors_.tensor(args.out);
    auto lse = make_contiguous_tensor3d(ctx.workspace, MCFLASHATTN_DATATYPE_FP32,
                                        int(args.q.size(0)), int(args.q.size(2)), 1);
    descriptors_.retain(lse);
    float scale = float(attrs.softmax_scale.value_or(1.0 / std::sqrt(double(args.q.size(-1)))));
    auto stream = static_cast<mcStream_t>(ctx.stream);
    auto status = mha_fwd_kvcache(q, k, v, nullptr, nullptr, lengths, nullptr, nullptr, nullptr,
      pages, nullptr, lse, out, scale, attrs.causal, -1, -1, false, stream, 1);
    descriptors_.submitted(stream);
    if (status != MCFLASHATTN_STATUS_SUCCESS)
      throw std::runtime_error("MetaX mha_fwd_kvcache failed: " + std::to_string(int(status)));
  }
};

// The C ABI emits one BF16 dK and dV row per query head for GQA.
// Collapse groups using float32 accumulation and one BF16 store.
__global__ void collapse_groups(const __maca_bfloat16 *src_k, const __maca_bfloat16 *src_v,
                                 __maca_bfloat16 *dst_k, __maca_bfloat16 *dst_v,
                                 int elements, int width, int groups) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < elements) {
    const int base = (i / width) * groups * width + i % width;
    float dk = 0, dv = 0;
    for (int g = 0; g < groups; ++g) {
      dk += float(src_k[base + g*width]);
      dv += float(src_v[base + g*width]);
    }
    dst_k[i] = __maca_bfloat16(dk);
    dst_v[i] = __maca_bfloat16(dv);
  }
}

#if defined(INFINIOPS_METAX_MCFLASH_ORDERED_DQ)
#include "ordered_dq.cuh"
#if defined(INFINIOPS_METAX_MCFLASH_PAIRED_KEYS)
#include "paired_dq.cuh"
#endif
#if defined(INFINIOPS_METAX_MCFLASH_FOLDED_DQ)
#include "folded_dq.cuh"
#endif
#endif

enum class DQKernel { Ordered, Paired, Folded };
template<DQKernel DQMode = DQKernel::Ordered>
class TrainingBackwardPlan final : public sdk::Implementation<Backward> {
  Descriptors owner_;
  TrainingWorkspace w_;
  [[maybe_unused]] bool ordered_;
public:
  explicit TrainingBackwardPlan(const Backward::Args &a, bool ordered)
      : w_(a.q.size(0), a.k.size(0), a.q.size(1), a.q.size(2), a.q.size(1) != a.k.size(1)),
        ordered_(ordered) {}
  std::size_t workspace_size_in_bytes() const override { return w_.bytes; }
  bool capture_safe() const override { return false; }

  void execute(const Context &ctx, const Backward::Args &a, const Backward::Attrs &at) override {
    owner_.collect();
    Descriptors::SubmissionScope submission{owner_};
    auto *scratch = checked_workspace(ctx, w_.bytes, {&a.q,&a.k,&a.v,&a.cu_seqlens_q,&a.cu_seqlens_k,
        &a.out,&a.softmax_lse,&a.grad_out,&a.dq,&a.dk,&a.dv});
    const int t=int(a.q.size(0)), h=int(a.q.size(1)), hk=int(a.k.size(1)), dim=int(a.q.size(2));
    const int keys = int(a.k.size(0));
    const int rounded=int(w_.rounded);
    auto stream=static_cast<mcStream_t>(ctx.stream);
    auto owned = [&](Tensor_t t) { owner_.retain(t); return t; };
    const auto q = owner_.tensor(a.q), k = owner_.tensor(a.k), v = owner_.tensor(a.v);
    const auto out = owner_.tensor(a.out), dout=owner_.tensor(a.grad_out), dq=owner_.tensor(a.dq);
    const auto cuq = owner_.tensor(a.cu_seqlens_q), cuk = owner_.tensor(a.cu_seqlens_k);
    const auto lse = owned(make_contiguous_tensor3d(scratch, MCFLASHATTN_DATATYPE_FP32, 1, h, t));
    const auto ds = owned(make_contiguous_tensor3d(scratch+w_.d, MCFLASHATTN_DATATYPE_FP32, 1, h, rounded));
    const auto accum = owned(make_contiguous_tensor4d(scratch+w_.accumulation, MCFLASHATTN_DATATYPE_FP32,
                                                       1, rounded, h, int(accumulator_width(dim))));
    const auto dk = h==hk ? owner_.tensor(a.dk) : owned(make_contiguous_tensor3d(
        scratch+w_.dk, MCFLASHATTN_DATATYPE_BF16, keys, h, dim));
    const auto dv = h==hk ? owner_.tensor(a.dv) : owned(make_contiguous_tensor3d(
        scratch+w_.dv, MCFLASHATTN_DATATYPE_BF16, keys, h, dim));
    const float scale = static_cast<float>(at.softmax_scale.value_or(1.0/std::sqrt(double(dim))));
    training_check(mcMemsetAsync(scratch+w_.accumulation,0,w_.dk-w_.accumulation,stream),
                   "MetaX attention dQ accumulator initialization");
#if defined(INFINIOPS_METAX_MCFLASH_D72_PAIRED)
    if (dim == d72::width) {
      d72::stage_lse<<<(t*h+255)/256,256,0,stream>>>(
          static_cast<const float *>(a.softmax_lse.data()), reinterpret_cast<float *>(scratch), t*h);
      training_check(mcPeekAtLastError(), "MetaX D72 staged LSE");
    } else
#endif
    {
      training_check(mcMemcpyAsync(scratch,a.softmax_lse.data(),w_.lse_bytes,mcMemcpyDeviceToDevice,stream),
                     "MetaX attention saved LSE staging");
    }
    auto status=mha_varlen_bwd(1,t,h,keys,hk,dim,dout,q,k,v,out,ds,lse,dq,dk,dv,accum,cuq,cuk,nullptr,
                               nullptr,t,keys,0,scale,at.causal,-1,-1,false,stream,nullptr);
    owner_.submitted(stream);
    if (status != MCFLASHATTN_STATUS_SUCCESS)
      throw std::runtime_error("MetaX mha_varlen_bwd failed: " + std::to_string(int(status)));
#if defined(INFINIOPS_METAX_MCFLASH_D72_PAIRED)
    if (dim == d72::width) {
      // dQ is complete on this stream. Its FP32 scratch has more than
      // one word per key/head plus a counter. No host readback is needed.
      auto *queue = reinterpret_cast<int *>(scratch + w_.accumulation);
      training_check(mcMemsetAsync(queue,0,sizeof(int),stream), "MetaX D72 dV queue reset");
      d72::select_rows<<<(keys*h*d72::lanes+255)/256,256,0,stream>>>(
          static_cast<const d72::B *>(a.dv.data()), keys*h, queue);
      training_check(mcPeekAtLastError(), "MetaX D72 dV row selection");
      d72::refine_dv<<<1024,d72::threads,0,stream>>>(
          static_cast<const d72::B *>(a.q.data()), static_cast<const d72::B *>(a.k.data()),
          static_cast<const float *>(a.softmax_lse.data()), static_cast<const d72::B *>(a.grad_out.data()),
          static_cast<d72::B *>(const_cast<void *>(a.dv.data())), t, scale, queue);
      training_check(mcPeekAtLastError(), "MetaX D72 FP32 value gradient");
    }
#endif
#if defined(INFINIOPS_METAX_MCFLASH_ORDERED_DQ)
    if (ordered_) {
#if defined(INFINIOPS_METAX_MCFLASH_PAIRED_KEYS)
      if constexpr (DQMode == DQKernel::Paired) {
        if (dim == 64) ordered_dq::submit_paired<64>(a, scale, at.causal, stream);
        else ordered_dq::submit_paired<128>(a, scale, at.causal, stream);
      } else
#endif
#if defined(INFINIOPS_METAX_MCFLASH_FOLDED_DQ)
      if constexpr (DQMode == DQKernel::Folded) {
        if (dim == 64) ordered_dq::submit_folded<64>(a, scale, at.causal, stream);
        else ordered_dq::submit_folded<128>(a, scale, at.causal, stream);
      } else
#endif
      {
        if (dim == 64) ordered_dq::submit<64>(a, scale, at.causal, stream);
        else ordered_dq::submit<128>(a, scale, at.causal, stream);
      }
      training_check(mcPeekAtLastError(), "MetaX ordered packed dQ");
    }
#endif
    if (h!=hk) {
      using B = __maca_bfloat16;
      const int elements = keys*hk*dim;
      collapse_groups<<<(elements+255)/256,256,0,stream>>>(
          reinterpret_cast<const B *>(scratch+w_.dk),reinterpret_cast<const B *>(scratch+w_.dv),
          static_cast<B *>(const_cast<void *>(a.dk.data())),static_cast<B *>(const_cast<void *>(a.dv.data())),
          elements,dim,h/hk);
      training_check(mcPeekAtLastError(),"MetaX attention grouped dK/dV reduction");
    }
  }
};

struct metax_maca_mcflash_attention final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_mcflash_attention::publish(sdk::Registry &registry) {
  const auto grad_id = std::string("metax.mcflash.varlen_backward:") + Backward::hash;
  const auto qualify = [](const Context &ctx, const Backward::Args &a, const Backward::Attrs &at) {
    if (a.q.ndim() != 3 || a.k.ndim() != 3 || a.v.ndim() != 3)
      return Support::No("domain.shape: packed attention requires rank-three Q, K and V");
    if (!metax::owns_stream(ctx)) return Support::No("domain.stream: expected owning MetaX stream");
    if (auto status = trainable(a, at, a.softmax_lse); !status) return status;
    if (!dense_aligned(a.grad_out, 16) || !dense_aligned(a.dq, 16) ||
        !dense_aligned(a.dk, 16) || !dense_aligned(a.dv, 16))
      return Support::No("domain.layout: gradients must be dense and aligned to 16 bytes");
    return Support::Yes();
  };
  registry.add<Backward>({grad_id, Backward::hash, qualify,
    [](const Context &, const Backward::Args &a, const Backward::Attrs &) {
      return std::make_unique<TrainingBackwardPlan<>>(a, false);
    }, device});
#if defined(INFINIOPS_METAX_MCFLASH_ORDERED_DQ)
  const auto ordered_id = std::string("metax.mcflash.varlen_backward.ordered_dq_64_128:") + Backward::hash;
  const auto ordered_support = [qualify](const Context &ctx, const Backward::Args &a,
                                          const Backward::Attrs &at) {
    if (auto ok = qualify(ctx, a, at); !ok) return ok;
    if (a.q.size(2) == 64 || a.q.size(2) == 128) {
      int wave = 0;
      if (mcDeviceGetAttribute(&wave, mcDeviceAttributeWarpSize, ctx.device.index()) != mcSuccess || wave != 64)
        return Support::No("MetaX ordered dQ requires wave64");
    }
    return Support::Yes();
  };
  registry.add_variant<Backward>({ordered_id, Backward::hash, ordered_support,
    [](const Context &, const Backward::Args &a, const Backward::Attrs &) {
      // D72 keeps its separate, already qualified vendor + dV path.
      return std::make_unique<TrainingBackwardPlan<>>(a, a.q.size(2) == 64 || a.q.size(2) == 128);
    }, device});
#if defined(INFINIOPS_METAX_MCFLASH_PAIRED_KEYS)
  const auto pair_id = std::string("metax.mcflash.varlen_backward.paired_keys_64_128:") + Backward::hash;
  registry.add_variant<Backward>({pair_id, Backward::hash, ordered_support,
    [](const Context &, const Backward::Args &a, const Backward::Attrs &) {
      return std::make_unique<TrainingBackwardPlan<DQKernel::Paired>>(a, a.q.size(2) == 64 || a.q.size(2) == 128);
    }, device});
  const auto &preferred_id = pair_id;
#else
  const auto &preferred_id = ordered_id;
#endif
#if defined(INFINIOPS_METAX_MCFLASH_FOLDED_DQ)
  const auto folded_id = std::string("metax.mcflash.varlen_backward.folded_dq_64_128:") + Backward::hash;
  registry.add_variant<Backward>({folded_id, Backward::hash,
    [ordered_support](const Context &ctx, const Backward::Args &a, const Backward::Attrs &at) {
      if (auto ok = ordered_support(ctx, a, at); !ok) return ok;
      if (a.q.size(2) != 64 && a.q.size(2) != 128)
        return Support::No("MetaX folded dQ requires width 64 or 128");
      return Support::Yes();
    },
    [](const Context &, const Backward::Args &a, const Backward::Attrs &) {
      return std::make_unique<TrainingBackwardPlan<DQKernel::Folded>>(a, true);
    }, device});
#endif
  // Snapshot once at registry assembly. Explicit pins bypass automatic
  // selection. Leave capture, D72 and unsupported devices on the baseline.
  const char *prefer = std::getenv("INFINIOPS_PREFER_ORDERED_DQ");
  if (prefer && std::strcmp(prefer, "1") == 0) {
    registry.install_selector<Backward>(device,
        [policy = Policy{preferred_id}
#if defined(INFINIOPS_METAX_MCFLASH_FOLDED_DQ)
         , folded = Policy{folded_id}
#endif
        ](const sdk::Registry &reg, const Context &ctx,
            const Backward::Args &a, const Backward::Attrs &at, sdk::Use,
            std::optional<bool> capture) -> std::optional<sdk::Plan<Backward>> {
          if (capture.value_or(false) || a.q.ndim() != 3 || a.k.ndim() != 3 || a.v.ndim() != 3 ||
              (a.q.size(2) != 64 && a.q.size(2) != 128))
            return std::nullopt;
#if defined(INFINIOPS_METAX_MCFLASH_FOLDED_DQ)
          // Four lanes help long dense, non-causal MHA. Keep the existing
          // paired choice for short sequences, GQA and layout permutations.
          constexpr std::size_t min_folded_length = 1024;
          if (!at.causal && a.q.size(2) == 64 && a.q.size(0) >= min_folded_length &&
              a.q.size(0) == a.k.size(0) && a.q.size(1) == a.k.size(1) &&
              a.q.IsContiguous() && a.k.IsContiguous() && a.v.IsContiguous() &&
              reg.can_prepare<Backward>(ctx, a, at, folded))
            return reg.prepare_fixed<Backward>(ctx, a, at, folded);
#endif
          if (!reg.can_prepare<Backward>(ctx, a, at, policy)) return std::nullopt;
          return reg.prepare_fixed<Backward>(ctx, a, at, policy);
        });
  }
#endif
  registry.set_default<Backward>(device, grad_id);

  const auto id = std::string("metax.mcflash.varlen:") + Contract::hash;
  const auto make_plan = [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
    return std::make_unique<VarlenPlan>(a);
  };
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &at) {
      return supports(ctx, a, at, false);
    }, make_plan, device});
#if defined(INFINIOPS_METAX_MCFLASH_D72_SAVED_FORWARD)
  registry.add<Contract>({std::string("metax.mcflash.varlen_saved_d72:") + Contract::hash, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &at) {
      return supports(ctx, a, at, true);
    }, make_plan, device});
#endif
  registry.set_default<Contract>(device, id);
  const auto kv_id = std::string("metax.mcflash.kv:") + KV::hash;
  registry.add<KV>({kv_id, KV::hash,
    [](const Context &ctx, const KV::Args &args, const KV::Attrs &attrs) {
      if (!ctx.stream) return Support::No("MetaX native KV attention requires an explicit stream");
      return supports_kv(args, attrs);
    },
    [](const Context &, const KV::Args &args, const KV::Attrs &) { return std::make_unique<KVPlan>(args); }, device});
  registry.set_default<KV>(device, kv_id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_mcflash_attention)

#include "submission.h"
#ifdef INFINIOPS_ASCEND_VARLEN_TRAINING
#include "training.h"
#endif

#include "aclnnop/aclnn_copy.h"
#include "aclnnop/aclnn_fused_infer_attention_score_v3.h"
#include "bsh_scratch.h"
#include "native/ascend/common.h"
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include <infini/ops/rules/stateful_views_v1.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

namespace infini::ops::ascend::bsh {
namespace {
namespace scratch = infini::ops::ascend::bsh;

constexpr int64_t mask_side = 2048;
constexpr auto index_limit = std::size_t(std::numeric_limits<int32_t>::max());

using AclTensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using AclTensorList = std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>;
using AclLengths = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;

AclTensor descriptor(void *data, std::array<int64_t, 3> shape, DataType dtype) {
  const int64_t strides[]{shape[1] * shape[2], shape[2], 1};
  AclTensor tensor(aclCreateTensor(shape.data(), shape.size(), ascend::ToAclDtype(dtype),
                                 strides, 0, ACL_FORMAT_ND, shape.data(), shape.size(), data),
                   aclDestroyTensor);
  if (!tensor)
    throw std::runtime_error("CANN attention could not create a BSH descriptor");
  return tensor;
}

AclTensorList tensor_list(AclTensor tensor) {
  const aclTensor *entry[]{tensor.get()};
  AclTensorList list(aclCreateTensorList(entry, 1), aclDestroyTensorList);
  if (!list)
    throw std::runtime_error("CANN attention could not create a KV descriptor list");
  tensor.release(); // CANN owns the entry through the list from this point.
  return list;
}

AclTensor causal_mask(scratch::DeviceScratch::Lease &arena) {
  static const auto upper_triangle = [] {
    std::vector<uint8_t> mask(mask_side * mask_side);
    for (int64_t row = 0; row < mask_side; ++row)
      std::fill(mask.begin() + row * mask_side + row + 1,
                mask.begin() + (row + 1) * mask_side, uint8_t{1});
    return mask;
  }();
  auto *data = arena.mask(upper_triangle.data(), upper_triangle.size());
  const int64_t shape[]{mask_side, mask_side}, strides[]{mask_side, 1};
  AclTensor mask(aclCreateTensor(shape, 2, ACL_BOOL, strides, 0, ACL_FORMAT_ND,
                                shape, 2, data), aclDestroyTensor);
  if (!mask)
    throw std::runtime_error("CANN attention could not describe the causal mask");
  return mask;
}

struct Sequences {
  std::vector<int64_t> lengths;
  int64_t longest = 0;
  bool uniform = true;

  Sequences(const int32_t *prefixes, std::size_t count, int64_t bound,
            std::optional<std::size_t> packed_rows, bool empty_allowed = false) {
    if (prefixes[0] != 0 || prefixes[count] < 0 ||
        (packed_rows && std::size_t(prefixes[count]) != *packed_rows))
      throw std::invalid_argument("CANN attention received invalid cumulative endpoints");
    lengths.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      const auto length = int64_t(prefixes[i + 1]) - prefixes[i];
      if (length < 0 || (!empty_allowed && !length) || length > bound)
        throw std::invalid_argument("invalid CANN BSH sequence length");
      longest = std::max(longest, length);
      lengths.push_back(length);
      uniform = uniform && length == lengths.front();
    }
  }

  std::size_t scratch_bytes(std::size_t row_bytes) const {
    const auto padded_rows = lengths.size() * std::size_t(longest);
    if (padded_rows > (std::numeric_limits<std::size_t>::max() - 511) / row_bytes)
      throw std::invalid_argument("CANN attention padding size overflows");
    return (padded_rows * row_bytes + 511) & ~std::size_t{511};
  }

  AclLengths descriptor() const {
    // CANN needs a positive length. Empty packed KV sequences get a
    // synthetic zero key and value in the padded scratch buffer.
    auto physical = lengths;
    for (auto &length : physical) if (!length) length = 1;
    AclLengths result(aclCreateIntArray(physical.data(), physical.size()), aclDestroyIntArray);
    if (!result)
      throw std::runtime_error("CANN attention could not describe sequence lengths");
    return result;
  }
};

bool packed_heads(const Tensor &tensor) {
  const auto width = tensor.size(2);
  return tensor.stride(2) == 1 &&
         (tensor.size(1) == 1 || tensor.stride(1) == Tensor::Stride(width)) &&
         (tensor.size(0) == 1 || (tensor.stride(0) >= 0 &&
          std::size_t(tensor.stride(0)) >= tensor.size(1) * width));
}

std::size_t row_pitch(const Tensor &tensor, std::size_t row_bytes) {
  return tensor.size(0) == 1 ? row_bytes
                            : std::size_t(tensor.stride(0)) * tensor.element_size();
}

void copy_pitched_rows(aclrtStream stream, scratch::DeviceScratch::Lease &arena,
                       const Tensor &metadata, std::size_t rows,
                       std::size_t width, std::size_t pitch, const void *src, void *dst) {
  const auto element = metadata.element_size();
  const Tensor::Shape shape{rows, width / element};
  Tensor input(const_cast<void *>(src), shape, metadata.dtype(), metadata.device(),
               {Tensor::Stride(pitch / element), 1});
  Tensor output(dst, shape, metadata.dtype(), metadata.device());
  AclTensor from(ascend::BuildAclTensor(input), aclDestroyTensor);
  AclTensor to(ascend::BuildAclTensor(output), aclDestroyTensor);
  if (!from || !to)
    throw std::runtime_error("CANN attention could not describe the pitched copy");
  uint64_t bytes = 0;
  aclOpExecutor *executor = nullptr;
  check(aclnnInplaceCopyGetWorkspaceSize(to.get(), from.get(), &bytes, &executor),
        "prepare CANN attention pitched copy");
  if (!executor)
    throw std::runtime_error("CANN pitched copy returned no executor");
  check(aclnnInplaceCopy(arena.get(scratch::Slot::RowCopy, bytes), bytes, executor, stream),
        "copy CANN attention pitched rows");
}

// The caller enqueues these copies with the vendor attention on one stream.
// Each physical page stays in its original allocation.
void reformat(aclrtStream stream, scratch::DeviceScratch::Lease &arena,
              const Sequences &sequences, std::size_t width,
              std::size_t compact_stride, const Tensor &metadata, const void *source,
              void *destination, bool to_padded) {
  const auto *src = static_cast<const char *>(source);
  auto *dst = static_cast<char *>(destination);
  if (sequences.uniform) {
    if (compact_stride != width) {
      copy_pitched_rows(stream, arena, metadata, sequences.lengths.size() * sequences.longest,
                        width, compact_stride, src, dst);
    }
    return;
  }
  const auto padded_stride = std::size_t(sequences.longest) * width;
  std::size_t compact_offset = 0;
  for (std::size_t i = 0; i < sequences.lengths.size(); ++i) {
    const auto rows = std::size_t(sequences.lengths[i]);
    const auto padded_offset = i * padded_stride;
    if (!rows) {
      check(aclrtMemsetAsync(dst+padded_offset, padded_stride, 0, padded_stride, stream),
            "initialize empty attention sequence");
      continue;
    }
    const auto *input = src + (to_padded ? compact_offset : padded_offset);
    auto *output = dst + (to_padded ? padded_offset : compact_offset);
    // aclrtMemcpyAsync requires 64-byte aligned device addresses.
    constexpr std::size_t alignment = 64;
    if (compact_stride == width && reinterpret_cast<std::uintptr_t>(input) % alignment == 0 &&
        reinterpret_cast<std::uintptr_t>(output) % alignment == 0) {
      const auto bytes = rows * width;
      check(aclrtMemcpyAsync(output, bytes, input, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE,
                            stream), "copy CANN attention sequence");
    } else {
      copy_pitched_rows(stream, arena, metadata, rows, width, compact_stride, input, output);
    }
    compact_offset += rows * compact_stride;
  }
}

} // namespace

static Support binding_support(const Tensor &q, const Tensor &k, const Tensor &v,
              const Tensor &cq, const Tensor &ck, const std::optional<Tensor> &pages,
              int64_t max_q, int64_t max_k, std::optional<double> scale,
              bool causal, const std::vector<int64_t> &window, const Tensor &out) {
  if (q.dtype() != DataType::kFloat16 && q.dtype() != DataType::kBFloat16)
    return Support::No("domain.dtype: BSH requires FP16 or BF16 queries");
  if (q.size(2) > 256)
    return Support::No("domain.shape: BSH head width exceeds 256");
  if ((scale && !std::isfinite(*scale)) || (!causal && (window[0] >= 0 || window[1] >= 0)))
    return Support::No("domain.attribute: BSH needs finite scale and causal windowing");
  if (pages && !pages->IsContiguous())
    return Support::No("domain.layout: BSH page table must be contiguous");
  const auto width = q.size(2), batch = cq.size(0) - 1;
  if (!q.size(0) || !k.size(0) || !width || width % 16 != 0)
    return Support::No("domain.shape: BSH needs nonempty Q/K and width divisible by 16");
  if (q.size(1) > index_limit / width || q.size(0) > index_limit ||
      batch > q.size(0) || std::uint64_t(max_q) > q.size(0))
    return Support::No("domain.shape: BSH query bounds exceeded");
  if (pages) {
    if (k.size(1) != 256 || !pages->size(1) || pages->size(1) > index_limit / k.size(1) ||
        std::uint64_t(max_k) > pages->size(1) * k.size(1))
      return Support::No("domain.shape: BSH requires 256-token pages and bounded key count");
  } else if (k.size(0) > index_limit || std::uint64_t(max_k) > k.size(0)) {
    return Support::No("domain.shape: BSH key bounds exceeded");
  }
  if (!packed_heads(q) || (pages ? !k.IsContiguous() || !v.IsContiguous()
                                : !packed_heads(k) || !packed_heads(v)) ||
      !cq.IsContiguous() || !ck.IsContiguous() || !out.IsContiguous())
    return Support::No("domain.layout: BSH requires packed heads and contiguous indices and output");
  const Tensor *tensors[]{&q, &k, &v, &cq, &ck, &out, pages ? &*pages : nullptr};
  for (const auto *tensor : tensors) {
    if (tensor && !rules::stateful_detail::view(*tensor, false, false))
      return Support::No("domain.layout: unsupported BSH tensor view");
  }
  return Support::Yes();
}

bool supports(const Tensor &q, const Tensor &k, const Tensor &v,
              const Tensor &cq, const Tensor &ck, const std::optional<Tensor> &pages,
              int64_t max_q, int64_t max_k, std::optional<double> scale,
              bool causal, const std::vector<int64_t> &window, const Tensor &out) {
  return bool(binding_support(q, k, v, cq, ck, pages, max_q, max_k, scale, causal, window, out));
}

void submit(void *execution_stream, const Tensor &q, const Tensor &k, const Tensor &v,
            const Tensor &cq, const Tensor &ck, const std::optional<Tensor> &pages,
            int64_t max_q, int64_t max_k, std::optional<double> scale, bool causal,
            const std::vector<int64_t> &window, const Tensor &out) {
  const auto stream = static_cast<aclrtStream>(execution_stream);
  if (!stream)
    throw std::invalid_argument("CANN BSH attention requires an explicit stream");
  int32_t ordinal = -1;
  check(aclrtGetDevice(&ordinal), "read BSH scratch device");
  if (ordinal != q.device().index())
    throw std::invalid_argument("CANN BSH attention requires its owning device");
  const auto batch = cq.size(0) - 1;
  const auto prefix_count = batch + 1;
  std::vector<int32_t> prefixes(prefix_count * 2);
  const auto prefix_bytes = prefix_count * sizeof(prefixes.front());
  check(aclrtMemcpyAsync(prefixes.data(), prefix_bytes, cq.data(), prefix_bytes,
                        ACL_MEMCPY_DEVICE_TO_HOST, stream), "copy Q prefix lengths");
  const auto ck_status = aclrtMemcpyAsync(prefixes.data() + prefix_count, prefix_bytes,
                                         ck.data(), prefix_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
  check(aclrtSynchronizeStream(stream), "read attention prefix lengths");
  check(ck_status, "copy KV prefix lengths");
  const Sequences q_sequences(prefixes.data(), batch, max_q, q.size(0));
  const Sequences kv_sequences(prefixes.data() + prefix_count, batch, max_k,
                               pages ? std::nullopt : std::optional<std::size_t>(k.size(0)), !pages);
#if defined(INFINIOPS_ASCEND_VARLEN_CANN91_PREVIEW) && INFINIOPS_ASCEND_VARLEN_CANN91_PREVIEW
  // A right-aligned causal window may leave entire leading rows masked.
  if (causal) {
    for (std::size_t i = 0; i < batch; ++i) {
      if (kv_sequences.lengths[i] && q_sequences.lengths[i] > kv_sequences.lengths[i])
        throw std::invalid_argument("BSH attention cannot guarantee zero fully masked rows");
    }
  }
#endif
  auto arena = scratch::borrow_scratch(ordinal, stream);

  const auto heads = q.size(1), kv_heads = k.size(-2), width = q.size(2);
  const auto q_width = heads * width, kv_width = kv_heads * width;
  const auto q_row_bytes = q_width * q.element_size(), kv_row_bytes = kv_width * k.element_size();
  const auto q_pitch = row_pitch(q, q_row_bytes);
  const auto k_pitch = pages ? kv_row_bytes : row_pitch(k, kv_row_bytes);
  const auto v_pitch = pages ? kv_row_bytes : row_pitch(v, kv_row_bytes);
  auto *packed_q = q_sequences.uniform && q_pitch == q_row_bytes ? const_cast<void *>(q.data()) :
      arena.get(scratch::Slot::Q, q_sequences.scratch_bytes(q_row_bytes));
  auto *packed_out = q_sequences.uniform ? const_cast<void *>(out.data()) :
      arena.get(scratch::Slot::Output, q_sequences.scratch_bytes(q_row_bytes));
  auto *packed_k = pages || (kv_sequences.uniform && k_pitch == kv_row_bytes) ? const_cast<void *>(k.data()) :
      arena.get(scratch::Slot::K, kv_sequences.scratch_bytes(kv_row_bytes));
  auto *packed_v = pages || (kv_sequences.uniform && v_pitch == kv_row_bytes) ? const_cast<void *>(v.data()) :
      arena.get(scratch::Slot::V, kv_sequences.scratch_bytes(kv_row_bytes));
  const std::array<int64_t, 3> q_shape{int64_t(batch), q_sequences.longest, int64_t(q_width)};
  const std::array<int64_t, 3> kv_shape{
      int64_t(pages ? k.size(0) : batch),
      pages ? int64_t(k.size(1)) : kv_sequences.longest,
      int64_t(kv_width)};
  auto tq = descriptor(packed_q, q_shape, q.dtype());
  auto tout = descriptor(packed_out, q_shape, out.dtype());
  auto keys = tensor_list(descriptor(packed_k, kv_shape, k.dtype()));
  auto values = tensor_list(descriptor(packed_v, kv_shape, v.dtype()));
  AclTensor table(pages ? ascend::BuildAclTensor(*pages) : nullptr, aclDestroyTensor);
  if (pages && !table)
    throw std::runtime_error("CANN attention could not describe the page table");
  // A single bottom-right query can attend to the full prefix without a causal mask.
  const bool single_query_full_window = q_sequences.longest == 1 && window[0] < 0 && window[1] < 0;
  const bool use_causal_mask = causal && !single_query_full_window;
  AclTensor mask = use_causal_mask ? causal_mask(arena) : AclTensor(nullptr, aclDestroyTensor);
  auto q_lengths = q_sequences.descriptor();
  auto kv_lengths = kv_sequences.descriptor();

  char layout[] = "BSH";
  const auto max_tokens = std::numeric_limits<int32_t>::max();
  const auto sparse_mode = !use_causal_mask ? 0 : window[0] < 0 ? 3 : 4;
  // CANN only accepts modes 0 and 1 when dispatching to incremental tiling.
  const auto inner_precision = q.dtype() == DataType::kBFloat16 || single_query_full_window ? 0 : 2;
  uint64_t bytes = 0;
  aclOpExecutor *executor = nullptr;
  check(aclnnFusedInferAttentionScoreV3GetWorkspaceSize(
            tq.get(), keys.get(), values.get(), nullptr, mask.get(),
            q_lengths.get(), kv_lengths.get(), nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, table.get(), nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, heads, scale.value_or(1.0 / std::sqrt(double(width))),
            window[0] < 0 ? max_tokens : window[0], use_causal_mask ? 0 : max_tokens, layout,
            kv_heads, sparse_mode, inner_precision, pages ? k.size(1) : 0, 0, false, 0, 0,
            tout.get(), nullptr, &bytes, &executor), "prepare CANN BSH attention");
  if (!executor)
    throw std::runtime_error("CANN attention returned no executor");
  auto *attention_workspace = arena.get(scratch::Slot::Attention, bytes);
  reformat(stream, arena, q_sequences, q_row_bytes, q_pitch, q, q.data(), packed_q, true);
  if (!pages) {
    reformat(stream, arena, kv_sequences, kv_row_bytes, k_pitch, k, k.data(), packed_k, true);
    reformat(stream, arena, kv_sequences, kv_row_bytes, v_pitch, v, v.data(), packed_v, true);
  }
  check(aclnnFusedInferAttentionScoreV3(attention_workspace, bytes, executor, stream),
        "execute CANN BSH attention");
  reformat(stream, arena, q_sequences, q_row_bytes, q_row_bytes, out, packed_out, const_cast<void *>(out.data()), false);
  if (!pages) for (std::size_t i = 0; i < batch; ++i) {
    if (kv_sequences.lengths[i]) continue;
    const auto bytes = std::size_t(q_sequences.lengths[i]) * q_row_bytes;
    auto *row = static_cast<char *>(const_cast<void *>(out.data())) + prefixes[i] * q_row_bytes;
    check(aclrtMemsetAsync(row, bytes, 0, bytes, stream), "zero empty attention output");
  }
  arena.finish();
}

namespace {
using Contract = contracts::FlashAttnVarlenFunc;
constexpr auto device = Device::Type::kAscend;

class BshAttentionPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
#ifdef INFINIOPS_ASCEND_VARLEN_TRAINING
    if (training::requested(args)) {
      training::submit(context, args, attrs);
      return;
    }
#endif
    submit(context.stream, args.q, args.k, args.v, args.cu_seqlens_q,
           args.cu_seqlens_k, args.block_table, attrs.max_seqlen_q, attrs.max_seqlen_k,
           attrs.softmax_scale, attrs.causal, attrs.window_size, args.out);
  }
};

struct ascend_aclnn_flash_attn_varlen_bsh final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_flash_attn_varlen_bsh::publish(sdk::Registry &registry) {
  const auto id = std::string(provider_id) + ":" + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        if (!context.stream)
          return Support::No("CANN BSH attention requires an explicit stream");
#ifdef INFINIOPS_ASCEND_VARLEN_TRAINING
        if (training::requested(args))
          return training::supports(context, args, attrs) ? Support::Yes() : Support::No("provider rejected training metadata");
#endif
        if (args.alibi_slopes || args.softmax_lse)
          return Support::No("domain.optional: BSH does not provide ALiBi or saved LSE");
        return binding_support(args.q, args.k, args.v, args.cu_seqlens_q, args.cu_seqlens_k,
                               args.block_table, attrs.max_seqlen_q, attrs.max_seqlen_k,
                               attrs.softmax_scale, attrs.causal, attrs.window_size, args.out);
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<BshAttentionPlan>();
      },
      device});
  registry.set_default<Contract>(device, id);
#ifdef INFINIOPS_ASCEND_VARLEN_TRAINING
  training::register_backward(registry);
#endif
}
} // namespace
} // namespace infini::ops::ascend::bsh

using ascend_aclnn_flash_attn_varlen_bsh = ::infini::ops::ascend::bsh::ascend_aclnn_flash_attn_varlen_bsh;
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_flash_attn_varlen_bsh)

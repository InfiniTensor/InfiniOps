#pragma once

#include <infini/ops/rules/unary_pointwise_v1.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
#include <infini/ops/detail/dtype.h>

namespace infini::ops::rules::attention_pack {

inline Support dense(std::initializer_list<const Tensor *> inputs,
                     std::initializer_list<const Tensor *> outputs, bool execution) {
  for (auto group : {inputs, outputs}) {
    for (const auto *t : group) {
      std::size_t count;
      if (!unary_detail::element_count(*t, count) || !count || !t->IsContiguous())
        return Support::No("expected a dense nonempty tensor");
    }
  }
  for (const auto *y : outputs) {
    auto status = unary_detail::validate_inputs(inputs, *y, execution);
    if (!status)
      return status;
    for (const auto *z : outputs) {
      if (z == y)
        break;
      status = unary_detail::validate_inputs({z}, *y, execution);
      if (!status)
        return status;
    }
  }
  return Support::Yes();
}

template <unsigned Version, class A, class V>
Support pack_bits(const Context &, const A &a, const V &, bool execution, bool) {
  static_assert(Version == 1);
  if (a.input.ndim() != 1 || a.out.ndim() != 1 ||
      !detail::is_boolean_dtype(a.input.dtype()) || a.out.dtype() != DataType::kUInt8 ||
      a.out.size(0) != a.input.size(0) / 8 + (a.input.size(0) % 8 != 0))
    return Support::No("expected bool[N] and uint8[ceil(N/8)]");
  return dense({&a.input}, {&a.out}, execution);
}

template <unsigned Version, class A, class V>
Support gelu_and_mul(const Context &, const A &a, const V &, bool execution, bool) {
  static_assert(Version == 1);
  if (!a.input.ndim() || a.input.size(-1) % 2)
    return Support::No("expected an even last dimension");
  if (a.out.ndim() != a.input.ndim() || a.out.size(-1) != a.input.size(-1) / 2 ||
      a.out.dtype() != a.input.dtype())
    return Support::No("packed gate output shape or dtype mismatch");
  for (std::size_t i = 0; i + 1 < a.input.ndim(); ++i)
    if (a.input.size(i) != a.out.size(i))
      return Support::No("packed gate leading shape mismatch");
  return dense({&a.input}, {&a.out}, execution);
}

template <unsigned Version, class A, class V>
Support rms_norm_offset(const Context &, const A &a, const V &v, bool execution, bool) {
  static_assert(Version == 1);
  if (a.input.ndim() < 1 || a.weight.ndim() != 1 || a.weight.size(0) != a.input.size(-1) ||
      a.input.shape() != a.out.shape() || a.input.dtype() != a.weight.dtype() ||
      a.out.dtype() != a.input.dtype() || !std::isfinite(v.eps) || v.eps <= 0)
    return Support::No("invalid affine RMSNorm operands or epsilon");
  return dense({&a.input, &a.weight}, {&a.out}, execution);
}

inline bool state(const Tensor &value, const Tensor &log2_lse) {
  return value.ndim() == 3 && log2_lse.ndim() == 2 &&
         log2_lse.dtype() == DataType::kFloat32 &&
         value.size(0) == log2_lse.size(0) && value.size(1) == log2_lse.size(1);
}

template <unsigned Version, class A, class V>
Support merge_attention_state(const Context &, const A &a, const V &, bool execution, bool) {
  static_assert(Version == 1);
  if (!state(a.left, a.left_lse) || !state(a.right, a.right_lse) || !state(a.out, a.lse) ||
      a.left.dtype() != a.right.dtype() || a.left.dtype() != a.out.dtype() ||
      a.left.shape() != a.right.shape() || a.left.shape() != a.out.shape())
    return Support::No("attention states must have matching values and FP32 log2 sums");
  return dense({&a.left, &a.left_lse, &a.right, &a.right_lse}, {&a.out, &a.lse}, execution);
}

template <unsigned Version, class A, class V>
Support merge_attention_states(const Context &, const A &a, const V &, bool execution, bool) {
  static_assert(Version == 1);
  if (a.values.ndim() != 4 || a.scores.ndim() != 3 || !state(a.out, a.lse) ||
      a.values.dtype() != a.out.dtype() || a.scores.dtype() != DataType::kFloat32 ||
      a.values.size(0) != a.out.size(0) || a.values.size(2) != a.out.size(1) ||
      a.values.size(3) != a.out.size(2) || a.scores.size(0) != a.values.size(0) ||
      a.scores.size(1) != a.values.size(1) || a.scores.size(2) != a.values.size(2))
    return Support::No("expected values [N,S,H,D], FP32 log2 sums [N,S,H] and reduced state");
  return dense({&a.values, &a.scores}, {&a.out, &a.lse}, execution);
}
template <class A>
Support probabilities(const A &a, bool execution) {
  if (a.input.ndim() != 2 || a.input.shape() != a.out.shape() ||
      a.input.dtype() != DataType::kFloat32 || a.out.dtype() != a.input.dtype())
    return Support::No("expected matching FP32 probability matrices");
  return dense({&a.input}, {&a.out}, execution);
}

template <unsigned Version, class A, class V>
Support top_k_renorm_probs(const Context &, const A &a, const V &v, bool execution, bool) {
  static_assert(Version == 1);
  auto ok = probabilities(a, execution);
  if (!ok)
    return ok;
  if (v.top_k < 1 || static_cast<std::size_t>(v.top_k) > a.input.size(1))
    return Support::No("top_k must be within vocabulary");
  return ok;
}

template <unsigned Version, class A, class V>
Support top_p_renorm_probs(const Context &, const A &a, const V &v, bool execution, bool) {
  static_assert(Version == 1);
  if (!(v.top_p > 0 && v.top_p <= 1))
    return Support::No("top_p must lie in (0,1]");
  return probabilities(a, execution);
}

template <unsigned Version, class A, class V>
Support rotary_embedding_from_positions(const Context &, const A &a, const V &v, bool execution, bool) {
  static_assert(Version == 1);
  if (a.query.ndim() != 3 || a.key.ndim() != 3 || a.positions.ndim() != 1 ||
      a.query.shape() != a.out.shape() || a.key.shape() != a.key_out.shape() ||
      a.positions.size(0) != a.query.size(0) || a.key.size(0) != a.query.size(0) ||
      a.query.size(2) != a.key.size(2) || a.query.size(2) % 2 ||
      a.positions.dtype() != DataType::kInt32 || a.key.dtype() != a.query.dtype() ||
      (a.query.dtype() != DataType::kFloat16 && a.query.dtype() != DataType::kBFloat16) ||
      a.out.dtype() != a.query.dtype() || a.key_out.dtype() != a.key.dtype() ||
      !std::isfinite(v.scale) || !std::isfinite(v.theta) || v.scale <= 0 || v.theta <= 0)
    return Support::No("expected Q/K [N,H,D], int32 positions [N] and positive finite rotary parameters");
  return dense({&a.query, &a.key, &a.positions}, {&a.out, &a.key_out}, execution);
}

template <unsigned Version, class A, class V>
Support scaled_dot_product_attention_state(const Context &, const A &a, const V &v, bool execution, bool) {
  static_assert(Version == 1);
  if (!state(a.query, a.log2_lse) || a.key.ndim() != 3 || a.key.shape() != a.value.shape() ||
      a.out.shape() != a.query.shape() || a.key.size(2) != a.query.size(2) ||
      !a.key.size(1) || a.query.size(1) % a.key.size(1) ||
      (v.causal && a.query.size(0) > a.key.size(0)) || !std::isfinite(v.scale) || v.scale < 0)
    return Support::No("invalid grouped query, KV dimensions, mask or scale");
  const auto dt = a.query.dtype();
  if ((dt != DataType::kFloat16 && dt != DataType::kBFloat16) ||
      dt != a.key.dtype() || dt != a.value.dtype() || dt != a.out.dtype())
    return Support::No("expected matching FP16 or BF16 query, keys, values and output");
  return dense({&a.query, &a.key, &a.value}, {&a.out, &a.log2_lse}, execution);
}

template <unsigned Version, class A, class V>
Support sample_from_probs(const Context &, const A &a, const V &v, bool execution, bool) {
  static_assert(Version == 1);
  if (a.probabilities.ndim() != 2 || a.probabilities.dtype() != DataType::kFloat32 ||
      a.out.ndim() != 1 || a.out.size(0) != a.probabilities.size(0) ||
      a.out.dtype() != DataType::kInt32 || a.valid.shape() != a.out.shape() ||
      !detail::is_boolean_dtype(a.valid.dtype()))
    return Support::No("expected FP32 probabilities [B,V], int32 indices and boolean validity [B]");
  if (!(v.top_p > 0 && v.top_p <= 1 && v.min_p >= 0 && v.min_p <= 1) ||
      v.top_k < 0 || std::size_t(v.top_k) > a.probabilities.size(1) ||
      (v.min_p > 0 && (v.top_k || v.top_p < 1)) || a.offset < 0)
    return Support::No("invalid or conflicting probability filters or RNG offset");
  return dense({&a.probabilities}, {&a.out, &a.valid}, execution);
}

inline bool host_indices(const Tensor &t, bool execution) {
  return t.dtype() == DataType::kInt32 && t.device().type() == Device::Type::kCpu &&
         (!execution || (t.data() && reinterpret_cast<std::uintptr_t>(t.data()) % alignof(int32_t) == 0));
}

template <unsigned Version, class A, class V>
Support chain_speculative_sampling(const Context &, const A &a, const V &, bool execution, bool) {
  static_assert(Version == 1);
  if (a.draft.ndim() != 3 || a.target.ndim() != 3 || a.token_ids.ndim() != 2 ||
      a.out.ndim() != 2 || a.accepted.ndim() != 1 || a.emitted.shape() != a.accepted.shape() ||
      a.draft.dtype() != DataType::kFloat32 || a.target.dtype() != DataType::kFloat32 ||
      !host_indices(a.token_ids, execution) || a.out.dtype() != DataType::kInt32 ||
      a.accepted.dtype() != DataType::kInt32 || a.emitted.dtype() != DataType::kInt32 || a.offset < 0)
    return Support::No("expected draft and target probabilities, host token IDs and int32 outputs");
  if (a.draft.size(0) != a.target.size(0) || a.token_ids.size(0) != a.target.size(0) ||
      a.accepted.size(0) != a.target.size(0) || a.out.size(0) != a.target.size(0) ||
      a.target.size(1) != a.draft.size(1) + 1 || a.out.size(1) != a.target.size(1) ||
      a.token_ids.size(1) != a.draft.size(1) || a.draft.size(2) != a.target.size(2))
    return Support::No("expected BxNxV drafts and Bx(N+1)xV targets");
  auto ok = dense({&a.draft, &a.target, &a.token_ids}, {&a.out, &a.accepted, &a.emitted}, execution);
  if (ok && execution) {
    const auto *ids = static_cast<const int32_t *>(a.token_ids.data());
    for (std::size_t i = 0; i < a.token_ids.numel(); ++i)
      if (ids[i] < 0 || std::size_t(ids[i]) >= a.target.size(2))
        return Support::No("draft token ID out of bounds");
  }
  return ok;
}

template <class A>
Support validate_csr(const A &a) {
  const auto *ptr = static_cast<const int32_t *>(a.indptr.data());
  const auto *indices = static_cast<const int32_t *>(a.indices.data());
  const auto rows = a.indptr.size(0) - 1;
  if (ptr[0] != 0 || std::size_t(ptr[rows]) != a.indices.size(0))
    return Support::No("CSR bounds differ from index count");
  for (std::size_t i = 0; i < rows; ++i)
    if (ptr[i + 1] < ptr[i])
      return Support::No("CSR offsets must be nondecreasing");
  for (std::size_t i = 0; i < a.indices.size(0); ++i)
    if (indices[i] < 0 || std::size_t(indices[i]) >= a.key_cache.size(0))
      return Support::No("page index out of bounds");
  return Support::Yes();
}

template <bool Paged, class A, class V>
Support batch_attention(const A &a, const V &v, bool execution) {
  if (!state(a.query, a.log2_lse) || a.query.shape() != a.out.shape() ||
      a.query.dtype() != a.out.dtype() || v.scale < 0 || !std::isfinite(v.scale))
    return Support::No("invalid queries, output or attention scale");
  const auto dt = a.query.dtype();
  if (dt != DataType::kFloat16 && dt != DataType::kBFloat16)
    return Support::No("expected FP16 or BF16 data");
  for (const Tensor *t : {&a.indptr, &a.query_offsets})
    if (t->ndim() != 1 || !host_indices(*t, execution) || t->size(0) < 2)
      return Support::No("expected host query and KV offsets");
  const auto rows = a.indptr.size(0) - 1;
  if (a.query_offsets.size(0) != rows + 1)
    return Support::No("inconsistent number of requests");
  const auto check_kv = [&](const Tensor &k, const Tensor &value, unsigned rank) {
    return k.ndim() == rank && k.shape() == value.shape() && k.size(-2) > 0 &&
           a.query.size(1) % k.size(-2) == 0 && k.size(-1) == a.query.size(2) &&
           k.dtype() == dt && value.dtype() == dt;
  };
  if constexpr (Paged) {
    if (!check_kv(a.key_cache, a.value_cache, 4) || a.indices.ndim() != 1 ||
        a.last_page_len.ndim() != 1 || a.last_page_len.size(0) != rows ||
        !host_indices(a.indices, execution) || !host_indices(a.last_page_len, execution))
      return Support::No("invalid paged KV layout");
    auto ok = dense({&a.query, &a.query_offsets, &a.indptr, &a.key_cache, &a.value_cache,
                     &a.indices, &a.last_page_len}, {&a.out, &a.log2_lse}, execution);
    if (!ok || !execution)
      return ok;
    ok = validate_csr(a);
    if (!ok)
      return ok;
  } else {
    if (!check_kv(a.key, a.value, 3))
      return Support::No("invalid ragged KV layout");
    auto ok = dense({&a.query, &a.query_offsets, &a.indptr, &a.key, &a.value},
                    {&a.out, &a.log2_lse}, execution);
    if (!ok || !execution)
      return ok;
  }
  const auto *q = static_cast<const int32_t *>(a.query_offsets.data());
  const auto *kv = static_cast<const int32_t *>(a.indptr.data());
  if (q[0] || std::size_t(q[rows]) != a.query.size(0))
    return Support::No("invalid query offsets");
  if constexpr (!Paged)
    if (kv[0] || std::size_t(kv[rows]) != a.key.size(0))
      return Support::No("invalid KV offsets");
  for (std::size_t i = 0; i < rows; ++i) {
    if (q[i] >= q[i+1] || kv[i] >= kv[i+1])
      return Support::No("expected nonempty query and KV spans");
    std::size_t len = kv[i+1] - kv[i];
    if constexpr (Paged) {
      const auto last = static_cast<const int32_t *>(a.last_page_len.data())[i];
      if (last <= 0 || std::size_t(last) > a.key_cache.size(1))
        return Support::No("invalid occupied page length");
      len = (len - 1) * a.key_cache.size(1) + last;
    }
    if (v.causal && std::size_t(q[i+1] - q[i]) > len)
      return Support::No("query precedes beginning of KV span");
  }
  return Support::Yes();
}

template <unsigned Version, class A, class V>
Support paged_prefill_attention_state(const Context &, const A &a, const V &v, bool execution, bool) {
  static_assert(Version == 1);
  return batch_attention<true>(a, v, execution);
}

template <unsigned Version, class A, class V>
Support ragged_prefill_attention_state(const Context &, const A &a, const V &v, bool execution, bool) {
  static_assert(Version == 1);
  return batch_attention<false>(a, v, execution);
}

template <unsigned Version, class A, class V>
Support paged_decode_attention_state(const Context &, const A &a, const V &v, bool execution, bool) {
  static_assert(Version == 1);
  if (!state(a.query, a.log2_lse) || a.query.shape() != a.out.shape() ||
      a.key_cache.ndim() != 4 || a.value_cache.shape() != a.key_cache.shape() ||
      !a.key_cache.size(2) || a.query.size(1) % a.key_cache.size(2) ||
      a.query.size(2) != a.key_cache.size(3) || v.scale < 0 || !std::isfinite(v.scale))
    return Support::No("invalid token, page dimensions or scale");
  const auto dt = a.query.dtype();
  if ((dt != DataType::kFloat16 && dt != DataType::kBFloat16) ||
      a.key_cache.dtype() != dt || a.value_cache.dtype() != dt || a.out.dtype() != dt)
    return Support::No("matching FP16 or BF16 required");
  for (const auto *t : {&a.indices, &a.indptr, &a.last_page_len})
    if (t->ndim() != 1 || !host_indices(*t, execution))
      return Support::No("expected host int32 page vectors");
  if (a.last_page_len.size(0) != a.query.size(0) || a.indptr.size(0) != a.query.size(0) + 1)
    return Support::No("expected one length per query and CSR row");
  auto ok = dense({&a.query, &a.key_cache, &a.value_cache, &a.indices, &a.indptr, &a.last_page_len},
                  {&a.out, &a.log2_lse}, execution);
  if (!ok || !execution)
    return ok;
  ok = validate_csr(a);
  if (!ok)
    return ok;
  const auto *last = static_cast<const int32_t *>(a.last_page_len.data());
  const auto *ptr = static_cast<const int32_t *>(a.indptr.data());
  for (std::size_t i = 0; i < a.query.size(0); ++i)
    if (ptr[i] == ptr[i+1] || last[i] < 1 || std::size_t(last[i]) > a.key_cache.size(1))
      return Support::No("empty request or invalid final page length");
  return Support::Yes();
}

template <unsigned Version, class A, class V>
Support scatter_paged_kv(const Context &, const A &a, const V &, bool execution, bool) {
  static_assert(Version == 1);
  if (a.key.ndim() != 3 || a.key.shape() != a.value.shape() ||
      a.key_cache.ndim() != 4 || a.key_cache.shape() != a.value_cache.shape() ||
      a.key_cache.size(2) != a.key.size(1) || a.key_cache.size(3) != a.key.size(2) ||
      a.batch_ids.ndim() != 1 || a.batch_ids.size(0) != a.key.size(0) ||
      a.positions.shape() != a.batch_ids.shape() || a.indices.ndim() != 1 ||
      a.indptr.ndim() != 1 || a.indptr.size(0) < 2)
    return Support::No("invalid token, cache or CSR dimensions");
  const auto dt = a.key.dtype();
  if ((dt != DataType::kFloat16 && dt != DataType::kBFloat16) || dt != a.value.dtype() ||
      dt != a.key_cache.dtype() || dt != a.value_cache.dtype())
    return Support::No("KV tokens and caches require matching FP16 or BF16");
  for (const auto *t : {&a.batch_ids, &a.positions, &a.indices, &a.indptr})
    if (!host_indices(*t, execution))
      return Support::No("CSR page metadata must be aligned host int32");
  auto ok = dense({&a.key, &a.value, &a.batch_ids, &a.positions, &a.indices, &a.indptr},
                  {&a.key_cache, &a.value_cache}, execution);
  if (!ok || !execution)
    return ok;
  const auto *batch = static_cast<const int32_t *>(a.batch_ids.data());
  const auto *positions = static_cast<const int32_t *>(a.positions.data());
  const auto *indices = static_cast<const int32_t *>(a.indices.data());
  const auto *ptr = static_cast<const int32_t *>(a.indptr.data());
  const std::size_t page = a.key_cache.size(1), rows = a.indptr.size(0) - 1;
  ok = validate_csr(a);
  if (!ok)
    return ok;
  std::vector<std::size_t> slots;
  slots.reserve(a.key.size(0));
  for (std::size_t i = 0; i < a.key.size(0); ++i) {
    const auto b = batch[i], pos = positions[i];
    if (b < 0 || std::size_t(b) >= rows || pos < 0 ||
        std::size_t(pos) / page >= std::size_t(ptr[b + 1] - ptr[b]))
      return Support::No("token addresses an unallocated slot");
    slots.push_back(indices[ptr[b] + pos / page] * page + pos % page);
  }
  std::sort(slots.begin(), slots.end());
  if (std::adjacent_find(slots.begin(), slots.end()) != slots.end())
    return Support::No("duplicate physical cache slot");
  return Support::Yes();
}
template <unsigned Version, class A, class V>
Support sample_from_logits(const Context &, const A &a, const V &, bool execution, bool) {
  static_assert(Version == 1);
  if (a.logits.ndim() != 2 || a.logits.dtype() != DataType::kFloat32 || a.offset < 0 ||
      a.out.ndim() != 1 || a.out.size(0) != a.logits.size(0) || a.out.dtype() != DataType::kInt32)
    return Support::No("expected FP32 logits and one int32 sample per row");
  return dense({&a.logits}, {&a.out}, execution);
}

template <unsigned Version, class A, class V>
Support segment_pack_bits(const Context &, const A &a, const V &, bool execution, bool) {
  static_assert(Version == 1);
  if (a.input.ndim() != 1 || a.input.dtype() != DataType::kBool ||
      a.out.ndim() != 1 || a.out.dtype() != DataType::kUInt8 ||
      a.offsets.ndim() != 1 || a.offsets.size(0) < 2 || a.offsets.shape() != a.byte_offsets.shape() ||
      !host_indices(a.offsets, execution) || !host_indices(a.byte_offsets, execution))
    return Support::No("expected a boolean vector with host bit and byte offsets");
  auto ok = dense({&a.input, &a.offsets, &a.byte_offsets}, {&a.out}, execution);
  if (!ok || !execution)
    return ok;
  const auto *bits = static_cast<const int32_t *>(a.offsets.data());
  const auto *bytes = static_cast<const int32_t *>(a.byte_offsets.data());
  const auto n = a.offsets.size(0) - 1;
  if (bits[0] || bytes[0] || std::size_t(bits[n]) != a.input.numel() || std::size_t(bytes[n]) != a.out.numel())
    return Support::No("mismatched segment boundaries");
  for (std::size_t i = 0; i < n; ++i)
    if (bits[i+1] < bits[i] || int64_t(bytes[i+1]) - bytes[i] != (int64_t(bits[i+1]) - bits[i] + 7) / 8)
      return Support::No("invalid segment byte count");
  return Support::Yes();
}

template <unsigned Version, class A, class V>
Support group_quantize_i8(const Context &, const A &a, const V &v, bool execution, bool) {
  static_assert(Version == 1);
  if (a.input.ndim() != 2 || a.input.shape() != a.out.shape() || a.scales.ndim() != 2 ||
      (a.input.dtype() != DataType::kFloat16 && a.input.dtype() != DataType::kBFloat16) ||
      a.out.dtype() != DataType::kInt8 || a.scales.dtype() != DataType::kFloat32 ||
      v.group_size <= 0 || a.input.size(1) % v.group_size || !std::isfinite(v.eps) ||
      v.eps < std::numeric_limits<float>::min() * 127.f ||
      a.input.size(0) != a.scales.size(0) || a.input.size(1) / v.group_size != a.scales.size(1))
    return Support::No("expected FP16/BF16 rows, complete groups, positive epsilon and one scale per group");
  return dense({&a.input}, {&a.out, &a.scales}, execution);
}

} // namespace infini::ops::rules::attention_pack

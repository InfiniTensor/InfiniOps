// Public API fixtures shared by the old and candidate SDKs. FP16 attention
// tolerances inherit the fixed upstream tests (2e-3 absolute and relative).
#include "lm_nvidia_fixture.h"
#include <cstring>
#include <string_view>
#if __has_include(<infini/ops/contracts/top_k_top_p_sampling_from_logits.h>)
#include <infini/ops/contracts/top_k_top_p_sampling_from_logits.h>
#define INFINIOPS_TEST_MODERN_SAMPLING 1
#endif
#if __has_include(<infini/ops/contracts/flash_attn_varlen_func.h>)
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#define INFINIOPS_TEST_MODERN_VARLEN 1
#endif
#if __has_include(<infini/ops/contracts/attention_with_kv_cache.h>)
#include <infini/ops/contracts/attention_with_kv_cache.h>
#include <infini/ops/contracts/copy.h>
#define INFINIOPS_TEST_MODERN_KV_ATTENTION 1
#endif

using namespace lm_nvidia_test;
namespace {
std::vector<float> values(std::size_t count, int offset) {
  std::vector<float> result(count);
  for (std::size_t i = 0; i < count; ++i)
    result[i] = float((int(i * 7) + offset) % 17 - 8) / 16.f;
  return result; // binary fractions are exactly representable in FP16
}

// Dense scalar softmax attention, independent of native Flash launch/layout.
std::vector<float> attention(const std::vector<float> &q,
                             const std::vector<float> &k,
                             const std::vector<float> &v,
                             const std::vector<int> &q_offsets,
                             const std::vector<int> &k_offsets, int dim) {
  std::vector<float> result(q.size());
  for (std::size_t batch = 0; batch + 1 < q_offsets.size(); ++batch) {
    for (int row = q_offsets[batch]; row < q_offsets[batch + 1]; ++row) {
      std::vector<double> scores;
      for (int token = k_offsets[batch]; token < k_offsets[batch + 1];
           ++token) {
        double score = 0;
        for (int d = 0; d < dim; ++d)
          score += double(q[row * dim + d]) * k[token * dim + d];
        scores.push_back(score / std::sqrt(double(dim)));
      }
      const double peak = *std::max_element(scores.begin(), scores.end());
      double denominator = 0;
      for (double &score : scores)
        denominator += (score = std::exp(score - peak));
      for (int d = 0; d < dim; ++d) {
        double sum = 0;
        for (std::size_t token = 0; token < scores.size(); ++token)
          sum += scores[token] / denominator *
                 v[(k_offsets[batch] + token) * dim + d];
        result[row * dim + d] = float(sum);
      }
    }
  }
  return result;
}

#if defined(INFINIOPS_TEST_MODERN_VARLEN) || defined(INFINIOPS_TEST_MODERN_KV_ATTENTION)
template <class T> bool same_bits(const std::vector<T> &a, const std::vector<T> &b) {
  return a.size() == b.size() &&
      (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}
// Independent packed GQA oracle. Paged test data is gathered from these logical
// sequences before upload; the oracle never calls the GPU page-table path.
std::vector<float> grouped_attention(
    const std::vector<float> &q, const std::vector<float> &k, const std::vector<float> &v,
    const std::vector<int32_t> &cq, const std::vector<int32_t> &ck,
    int heads, int kv_heads, int dim, double scale, bool causal, int left) {
  std::vector<float> result(q.size(), 0);
  for (std::size_t b = 0; b + 1 < cq.size(); ++b)
    for (int row = cq[b]; row < cq[b + 1]; ++row)
      for (int h = 0; h < heads; ++h) {
        const int anchor = row - cq[b] + (ck[b + 1] - ck[b]) - (cq[b + 1] - cq[b]);
        std::vector<int> tokens;
        std::vector<double> scores;
        for (int j = 0; j < ck[b + 1] - ck[b]; ++j) {
          if ((causal && j > anchor) || (left >= 0 && (j < anchor - left || j > anchor))) continue;
          double dot = 0;
          for (int d = 0; d < dim; ++d)
            dot += double(q[(row * heads + h) * dim + d]) *
                k[((ck[b] + j) * kv_heads + h / (heads / kv_heads)) * dim + d];
          tokens.push_back(ck[b] + j);
          scores.push_back(dot * scale);
        }
        if (scores.empty()) continue;
        const double peak = *std::max_element(scores.begin(), scores.end());
        double total = 0;
        for (auto &x : scores) total += (x = std::exp(x - peak));
        for (int d = 0; d < dim; ++d) {
          double sum = 0;
          for (std::size_t j = 0; j < scores.size(); ++j)
            sum += scores[j] / total * v[(tokens[j] * kv_heads + h / (heads / kv_heads)) * dim + d];
          result[(row * heads + h) * dim + d] = float(sum);
        }
      }
  return result;
}
#endif

#ifdef INFINIOPS_TEST_MODERN_VARLEN
template <class T> void modern_varlen(Stream &stream, bool paged, bool local) {
  using C = contracts::FlashAttnVarlenFunc;
  constexpr int d = 32, heads = 2, page = 256;
  const std::vector<int32_t> cq{0, 2, 3}, ck{0, 3, 5}, table{1, 0};
  const auto qh = values(3 * heads * d, 2), kh = values(5 * d, 3), vh = values(5 * d, 4);
  const auto physical = [&](const std::vector<float> &logical,
                             const std::vector<int32_t> &offsets, const std::vector<int32_t> &pages) {
    if (!paged) return logical;
    std::vector<float> result(2 * page * d, -17);
    for (int b = 0; b < 2; ++b)
      for (int j = 0; j < offsets[b + 1] - offsets[b]; ++j)
        for (int axis = 0; axis < d; ++axis)
          result[(pages[b] * page + j) * d + axis] = logical[(offsets[b] + j) * d + axis];
    return result;
  };
  const auto pk = physical(kh, ck, table), pv = physical(vh, ck, table);
  Buffer<T> q(stream, qh), k(stream, pk), v(stream, pv), out(stream, std::vector<float>(qh.size(), -37));
  Buffer<int32_t> ql(stream, cq), kl(stream, ck), bt(stream, table);
  const Tensor::Shape kv_shape = paged ? Tensor::Shape{2, page, 1, d} : Tensor::Shape{5, 1, d};
  const C::Attrs attrs{2, 3, 0.75, local, local ? std::vector<int64_t>{1, 0} : std::vector<int64_t>{-1, -1}};
  const C::Args args{q.view({3, heads, d}), k.view(kv_shape), v.view(kv_shape),
      ql.view({3}), kl.view({3}), out.view({3, heads, d}), {},
      paged ? std::optional<Tensor>{bt.view({2, 1})} : std::nullopt, {}};
  const auto expected = grouped_attention(qh, kh, vh, cq, ck, heads, 1, d, 0.75, local, local ? 1 : -1);
  Context context(args.q.device());
  context.stream = stream.value;
  auto plan = functional::prepare_flash_attn_varlen_func(context, args.q, args.k, args.v,
      args.cu_seqlens_q, args.cu_seqlens_k, args.out, args.alibi_slopes, args.block_table,
      args.softmax_lse, attrs);
  require(plan.capture_safe() && plan.workspace_size_in_bytes() > 0,
          "modern varlen lost capture/workspace protocol");
  compare(out.download_floats(), std::vector<float>(qh.size(), -37), "varlen prepare must not write", 0, 0);
  bool rejected = false;
  try { plan.run(context, args); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "modern varlen accepted missing workspace");
  compare(out.download_floats(), std::vector<float>(qh.size(), -37), "varlen no workspace rejection before writes", 0, 0);
  Storage scratch(plan.workspace_size_in_bytes());
  context.workspace = scratch.data;
  context.workspace_size_in_bytes = scratch.bytes;
  plan.run(context, args);
  expect(out, expected, "modern varlen nonzero GQA scalar reference", 2e-3, 2e-3);
  const auto eager = out.download();
  Handle handle;
  handle.set_stream(stream.value);
  handle.set_workspace(scratch.data);
  handle.set_workspace_size_in_bytes(scratch.bytes);
  out.upload_floats(std::vector<float>(qh.size(), -37));
  FlashAttnVarlenFunc::Call(handle, configuration<FlashAttnVarlenFunc>(), args.q, args.k, args.v,
      args.cu_seqlens_q, args.cu_seqlens_k, args.alibi_slopes, args.block_table,
      attrs.max_seqlen_q, attrs.max_seqlen_k, 0.0, attrs.softmax_scale, attrs.causal,
      attrs.window_size, 0.0, false, false, args.out, std::optional<Tensor>{}, std::optional<Tensor>{});
  require(same_bits(out.download(), eager), "modern/legacy full varlen outputs differ bitwise");
  out.upload_floats(std::vector<float>(qh.size(), -37));
  capture_and_replay(stream, [&] { plan.run(context, args); }, [&] {
    compare(out.download_floats(), std::vector<float>(qh.size(), -37), "varlen capture must not execute", 0, 0);
  }, [&] { require(same_bits(out.download(), eager), "varlen graph replay differs bitwise from eager"); });
  const auto rq = values(qh.size(), 6), rk = values(kh.size(), 7), rv = values(vh.size(), 8);
  const std::vector<int32_t> rcq{0, 1, 3}, rck{0, 2, 5}, rt{0, 1};
  Buffer<T> nq(stream, rq), nk(stream, physical(rk, rck, rt)), nv(stream, physical(rv, rck, rt)), no(stream, qh.size());
  Buffer<int32_t> nql(stream, rcq), nkl(stream, rck), nbt(stream, rt);
  const C::Args rebound{nq.view({3, heads, d}), nk.view(kv_shape), nv.view(kv_shape),
      nql.view({3}), nkl.view({3}), no.view({3, heads, d}), {},
      paged ? std::optional<Tensor>{nbt.view({2, 1})} : std::nullopt, {}};
  plan.run(context, rebound);
  expect(no, grouped_attention(rq, rk, rv, rcq, rck, heads, 1, d, 0.75, local, local ? 1 : -1),
         "modern varlen rebinds addresses, lengths and page IDs", 2e-3, 2e-3);
  require(same_bits(out.download(), eager), "varlen rebind reused an old output address");
  compare(nq.download_floats(), rq, "modern varlen Q read-only", 0, 0);
  compare(nk.download_floats(), physical(rk, rck, rt), "modern varlen K read-only", 0, 0);
  compare(nv.download_floats(), physical(rv, rck, rt), "modern varlen V read-only", 0, 0);
  compare(nql.download(), rcq, "modern varlen cumulative Q read-only", 0, 0);
  compare(nkl.download(), rck, "modern varlen cumulative K read-only", 0, 0);
  if (paged) compare(nbt.download(), rt, "modern varlen page table read-only", 0, 0);
  const C::Args alias{args.q, args.k, args.v, args.cu_seqlens_q, args.cu_seqlens_k,
      args.q, args.alibi_slopes, args.block_table, args.softmax_lse};
  rejected = false;
  try { plan.run(context, alias); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "modern varlen accepted Q/output overlap");
  compare(q.download_floats(), qh, "varlen alias rejected before writes", 0, 0);
}
#endif

#ifdef INFINIOPS_TEST_MODERN_KV_ATTENTION
template <class T> void modern_kv_attention(Stream &stream, bool paged, bool local,
                                           int query_length, int64_t splits) {
  using C = contracts::FlashAttnWithKvcache;
  constexpr int dim = 32, heads = 2, batch = 2;
  const int page_size = paged ? 256 : 4, cache_rows = paged ? 4 : batch;
  const std::vector<int32_t> lengths = paged ? std::vector<int32_t>{255, 257} : std::vector<int32_t>{2, 3};
  const std::vector<int32_t> pages{2, 0, 3, 1}, cq{0, query_length, batch * query_length};
  const auto qh = values(batch * query_length * heads * dim, 1),
             kh = values(cache_rows * page_size * dim, 2), vh = values(cache_rows * page_size * dim, 3);
  const auto gather = [&](const std::vector<float> &cache, const std::vector<int32_t> &lens,
                           const std::vector<int32_t> &table) {
    std::vector<float> result;
    for (int b = 0; b < batch; ++b)
      for (int j = 0; j < lens[b]; ++j) {
        const int row = paged ? table[b * 2 + j / page_size] : b;
        for (int d = 0; d < dim; ++d)
          result.push_back(cache[(row * page_size + j % page_size) * dim + d]);
      }
    return result;
  };
  const auto oracle = [&](const std::vector<float> &queries, const std::vector<float> &keys,
                           const std::vector<float> &values, const std::vector<int32_t> &lens,
                           const std::vector<int32_t> &table) {
    const std::vector<int32_t> ck{0, lens[0], lens[0] + lens[1]};
    return grouped_attention(queries, gather(keys, lens, table), gather(values, lens, table),
        cq, ck, heads, 1, dim, 0.5, local, local ? 2 : -1);
  };
  Buffer<T> q(stream, qh), k(stream, kh), v(stream, vh), out(stream, std::vector<float>(qh.size(), -37));
  Buffer<int32_t> len(stream, lengths), table(stream, pages);
  const Tensor::Shape qshape{batch, std::size_t(query_length), heads, dim},
      cshape{std::size_t(cache_rows), std::size_t(page_size), 1, dim};
  const C::Args args{q.view(qshape), k.view(cshape), v.view(cshape), out.view(qshape),
      len.view({batch}), paged ? std::optional<Tensor>{table.view({batch, 2})} : std::nullopt};
  const C::Attrs attrs{paged ? 512 : 3, 0.5, local,
      local ? std::vector<int64_t>{2, 0} : std::vector<int64_t>{-1, -1}, 0.0, true, splits};
  Context context(args.q.device());
  context.stream = stream.value;
  auto plan = functional::prepare_attention_with_kv_cache_args(context, args, attrs);
  require(plan.capture_safe() && plan.workspace_size_in_bytes() > 0,
          "modern KV attention lost graph/workspace protocol");
  compare(out.download_floats(), std::vector<float>(qh.size(), -37), "KV preparation must not write", 0, 0);
  expect(k, kh, "KV preparation must not change cache", 0, 0);
  bool rejected = false;
  try { plan.run(context, args); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "modern KV attention accepted missing workspace");
  compare(out.download_floats(), std::vector<float>(qh.size(), -37), "KV workspace rejection before writes", 0, 0);
  Storage scratch(plan.workspace_size_in_bytes());
  context.workspace = scratch.data;
  context.workspace_size_in_bytes = scratch.bytes;
  plan.run(context, args);
  expect(out, oracle(qh, kh, vh, lengths, pages), "modern KV scalar GQA reference", 2e-3, 2e-3);
  const auto eager = out.download();
  Handle handle;
  handle.set_stream(stream.value);
  handle.set_workspace(scratch.data);
  handle.set_workspace_size_in_bytes(scratch.bytes);
  FlashAttnWithKvcacheConfig config(attrs.logical_kv_upper_bound);
  config.set_implementation_index(0);
  const std::optional<Tensor> none;
  out.upload_floats(std::vector<float>(qh.size(), -37));
  FlashAttnWithKvcache::Call(handle, config, args.q, args.k_cache, args.v_cache,
      none, none, none, none, args.cache_seqlens, none, none, args.block_table, none,
      attrs.softmax_scale, attrs.causal, attrs.window_size, 0.0, true, splits, false, args.out, none);
  require(same_bits(out.download(), eager), "modern/legacy KV attention differ bitwise");
  out.upload_floats(std::vector<float>(qh.size(), -37));
  capture_and_replay(stream, [&] { plan.run(context, args); }, [&] {
    compare(out.download_floats(), std::vector<float>(qh.size(), -37), "KV capture must not execute", 0, 0);
  }, [&] { require(same_bits(out.download(), eager), "KV graph replay differs bitwise from eager"); });
  // A handwritten provider and the vendored FlashAttention launcher must obey
  // one context/stream and graph lifetime, including the Copy -> Q dependency.
  const auto graph_q = values(qh.size(), 11);
  Buffer<T> copy_source(stream, graph_q);
  const contracts::Copy::Args copy_args{copy_source.view(qshape), args.q};
  auto copy_plan = functional::prepare_copy_args(context, copy_args, {true});
  require(copy_plan.capture_safe(), "Copy provider cannot join the KV device graph");
  out.upload_floats(std::vector<float>(qh.size(), -37));
  capture_and_replay(stream, [&] {
    copy_plan.run(context, copy_args);
    plan.run(context, args);
  }, [&] {
    expect(q, qh, "mixed provider graph capture must not execute Copy", 0, 0);
    compare(out.download_floats(), std::vector<float>(qh.size(), -37), "mixed graph capture must not execute attention", 0, 0);
  }, [&] {
    expect(q, graph_q, "mixed graph replays Copy before attention", 0, 0);
    expect(out, oracle(graph_q, kh, vh, lengths, pages), "one graph across Copy and FlashAttention providers", 2e-3, 2e-3);
  });
  expect(copy_source, graph_q, "mixed graph Copy source stays read-only", 0, 0);
  q.upload_floats(qh);
  out.upload(eager);
  const auto rq = values(qh.size(), 5), rk = values(kh.size(), 6), rv = values(vh.size(), 7);
  const std::vector<int32_t> rl = paged ? std::vector<int32_t>{256, 512} : std::vector<int32_t>{1, 3},
      rt{1, 3, 0, 2};
  Buffer<T> nq(stream, rq), nk(stream, rk), nv(stream, rv), no(stream, qh.size());
  Buffer<int32_t> nl(stream, rl), nt(stream, rt);
  const C::Args rebound{nq.view(qshape), nk.view(cshape), nv.view(cshape), no.view(qshape),
      nl.view({batch}), paged ? std::optional<Tensor>{nt.view({batch, 2})} : std::nullopt};
  plan.run(context, rebound);
  expect(no, oracle(rq, rk, rv, rl, rt), "KV address/length/page rebind", 2e-3, 2e-3);
  require(same_bits(out.download(), eager), "KV rebind used an old output address");
  if (paged) {
    const std::vector<int32_t> next{511, 256};
    nl.upload(next);
    plan.run(context, rebound);
    expect(no, oracle(rq, rk, rv, next, rt), "KV reads changed device lengths at the same address", 2e-3, 2e-3);
    compare(nl.download(), next, "KV lengths remain caller-owned", 0, 0);
  } else compare(nl.download(), rl, "KV lengths remain caller-owned", 0, 0);
  expect(nq, rq, "KV Q stays read-only", 0, 0);
  expect(nk, rk, "KV K stays read-only", 0, 0);
  expect(nv, rv, "KV V stays read-only", 0, 0);
  if (paged) compare(nt.download(), rt, "KV page table stays read-only", 0, 0);
  Buffer<T> appended_k(stream, values(batch * dim, 9)), appended_v(stream, values(batch * dim, 10));
  const C::Args append{args.q, args.k_cache, args.v_cache, args.out, args.cache_seqlens, args.block_table,
      appended_k.view({batch, 1, 1, dim}), appended_v.view({batch, 1, 1, dim})};
  auto append_options = attrs;
  append_options.logical_kv_upper_bound = paged ? 512 : 4;
  require(bool(C::validate(context, append, append_options, true)), "public KV append metadata was rejected");
  require(!sdk::global_registry().can_prepare<C>(context, append, append_options),
          "modern view widened the frozen read-only NVIDIA provider");
  expect(k, kh, "unsupported append query must not update cache", 0, 0);
  const C::Args alias{args.q, args.k_cache, args.v_cache, args.q, args.cache_seqlens, args.block_table};
  rejected = false;
  try { plan.run(context, alias); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "KV attention accepted query/output alias");
  expect(q, qh, "KV alias rejection precedes writes", 0, 0);
}
#endif

void varlen(Suite &suite) {
  suite.run("flash_attn_varlen_func", [&] {
    auto &stream = suite.stream;
    constexpr int d = 32;
    const auto q_host = values(3 * d, 1), k_host = values(4 * d, 2),
               v_host = values(4 * d, 3);
    Buffer<__half> q(stream, q_host), k(stream, k_host), v(stream, v_host),
        out(stream, 3 * d);
    Buffer<int32_t> q_lengths(stream, std::vector<int32_t>{0, 2, 3});
    Buffer<int32_t> k_lengths(stream, std::vector<int32_t>{0, 2, 4});
    const auto expected =
        attention(q_host, k_host, v_host, {0, 2, 3}, {0, 2, 4}, d);
    require(!FlashAttnVarlenFunc::CanMake(
                configuration<FlashAttnVarlenFunc>(), q.view({3, 1, d}),
                k.view({4, 1, d}), v.view({4, 1, d}), q_lengths.view({3}),
                k_lengths.view({3}), int64_t{2}, int64_t{2},
                out.view({3, 1, d})),
            "native varlen short overload unexpectedly enabled");
    const std::optional<Tensor> none;
    both<FlashAttnVarlenFunc>(
        stream, [&] { out.poison(); },
        [&] {
          expect(out, expected, "packed variable attention", 2e-3, 2e-3);
          compare(q.download_floats(), q_host, "attention Q read-only", 0, 0);
          compare(k.download_floats(), k_host, "attention K read-only", 0, 0);
          compare(v.download_floats(), v_host, "attention V read-only", 0, 0);
        },
        q.view({3, 1, d}), k.view({4, 1, d}), v.view({4, 1, d}),
        q_lengths.view({3}), k_lengths.view({3}), none, none, int64_t{2},
        int64_t{2}, 0.0, std::optional<double>{}, false,
        std::vector<int64_t>{-1, -1}, 0.0, false, false, out.view({3, 1, d}),
        none, none);
#ifdef INFINIOPS_TEST_MODERN_VARLEN
    modern_varlen<__half>(stream, false, false);
    modern_varlen<__half>(stream, true, true);
    modern_varlen<__nv_bfloat16>(stream, false, true);
    modern_varlen<__nv_bfloat16>(stream, true, false);
#endif
  });
}

void kv_cache(Suite &suite) {
  suite.run("flash_attn_with_kvcache", [&] {
    auto &stream = suite.stream;
    constexpr int d = 32, capacity = 4;
    const auto q_host = values(2 * d, 4), k_host = values(2 * capacity * d, 5),
               v_host = values(2 * capacity * d, 6);
    Buffer<__half> q(stream, q_host), k(stream, k_host), v(stream, v_host),
        out(stream, 2 * d);
    const std::vector<int32_t> initial_lengths{2, 3};
    Buffer<int32_t> lengths(stream, initial_lengths);
    auto expected_k = k_host, expected_v = v_host;
    std::vector<float> packed_k, packed_v;
    std::vector<int> offsets{0};
    for (int batch = 0; batch < 2; ++batch) {
      const int length = initial_lengths[batch];
      for (int token = 0; token < length; ++token)
        for (int axis = 0; axis < d; ++axis) {
          packed_k.push_back(expected_k[(batch * capacity + token) * d + axis]);
          packed_v.push_back(expected_v[(batch * capacity + token) * d + axis]);
        }
      offsets.push_back(offsets.back() + length);
    }
    const auto expected =
        attention(q_host, packed_k, packed_v, {0, 1, 2}, offsets, d);
    FlashAttnWithKvcacheConfig config(3);
    config.set_implementation_index(0);
    const std::optional<Tensor> none;
    require(!FlashAttnWithKvcache::CanMake(
                config, q.view({2, 1, 1, d}), k.view({2, capacity, 1, d}),
                v.view({2, capacity, 1, d}),
                std::optional<Tensor>{q.view({2, 1, 1, d})},
                std::optional<Tensor>{q.view({2, 1, 1, d})}, none, none,
                std::optional<Tensor>{lengths.view({2})}, none, none, none,
                none, std::optional<double>{}, false,
                std::vector<int64_t>{-1, -1}, 0.0, true, int64_t{0}, false,
                out.view({2, 1, 1, d}), none),
            "native KV append unexpectedly enabled");
    both_with_config<FlashAttnWithKvcache>(
        stream, config,
        [&] {
          k.upload_floats(k_host);
          v.upload_floats(v_host);
          lengths.upload(initial_lengths);
          out.poison();
        },
        [&] {
          expect(out, expected, "read-only KV attention", 2e-3, 2e-3);
          compare(k.download_floats(), expected_k, "KV K remains read-only", 0,
                  0);
          compare(v.download_floats(), expected_v, "KV V remains read-only", 0,
                  0);
          compare(lengths.download(), initial_lengths,
                  "KV lengths remain caller-owned", 0, 0);
        },
        q.view({2, 1, 1, d}), k.view({2, capacity, 1, d}),
        v.view({2, capacity, 1, d}), none, none, none, none,
        std::optional<Tensor>{lengths.view({2})}, none, none, none, none,
        std::optional<double>{}, false, std::vector<int64_t>{-1, -1}, 0.0, true,
        int64_t{0}, false, out.view({2, 1, 1, d}), none);
    // The original short overload uses full cache capacity and no typed bound.
    require(!FlashAttnWithKvcache::CanMake(config, q.view({2, 1, 1, d}),
        k.view({2, capacity, 1, d}), v.view({2, capacity, 1, d}), out.view({2, 1, 1, d})),
        "short KV overload ignored its typed logical bound");
    const auto full_expected = attention(q_host, k_host, v_host, {0, 1, 2}, {0, capacity, 2 * capacity}, d);
    both<FlashAttnWithKvcache>(stream, [&] { out.poison(); }, [&] {
      expect(out, full_expected, "short KV uses complete cache", 2e-3, 2e-3);
    }, q.view({2, 1, 1, d}), k.view({2, capacity, 1, d}),
        v.view({2, capacity, 1, d}), out.view({2, 1, 1, d}));
    require(!FlashAttnWithKvcache::CanMake(config, q.view({2, 1, 1, d}),
        k.view({2, capacity, 1, d}), v.view({2, capacity, 1, d}), none, none, none, none,
        int64_t{2}, none, none, none, none, std::optional<double>{}, false,
        std::vector<int64_t>{-1, -1}, 0.0, true, int64_t{0}, false, out.view({2, 1, 1, d}), none),
        "scalar KV lengths were unexpectedly enabled");
#ifdef INFINIOPS_TEST_MODERN_KV_ATTENTION
    modern_kv_attention<__half>(stream, false, false, 1, 1);
    modern_kv_attention<__half>(stream, true, true, 3, 2);
    modern_kv_attention<__nv_bfloat16>(stream, false, true, 3, 0);
    modern_kv_attention<__nv_bfloat16>(stream, true, false, 1, 2);
#endif
  });
}

void sampling(Suite &suite) {
  suite.run("top_k_top_p_sampling_from_logits", [&] {
    auto &stream = suite.stream;
    Buffer<float> logits(
        stream, std::vector<float>{1, 3, -2, 0, 5, 4, 2, 1, 0, 1, 7, -1});
    Buffer<int64_t> out(stream, 2);
    std::vector<int64_t> top_k{1, 1};
    std::vector<float> top_p{0.7f, 1.f};
    std::vector<int64_t> selected_rows{2, 0};
    const Device host(Device::Type::kCpu);
    const Tensor tk(top_k.data(), {2}, DataType::kInt64, host);
    const Tensor tp(top_p.data(), {2}, DataType::kFloat32, host);
    const std::optional<Tensor> indices{
        Tensor(selected_rows.data(), {2}, DataType::kInt64, host)};
    const auto config = configuration<TopKTopPSamplingFromLogits>();
    require(config.implementation_index() == 16,
            "sampling legacy slot changed");
    std::vector<int32_t> wrong_rows{2, 0};
    bool rejected = false;
    try {
      TopKTopPSamplingFromLogits::Make(
          config, logits.view({3, 4}), tk, tp,
          std::optional<Tensor>{
              Tensor(wrong_rows.data(), {2}, DataType::kInt32, host)},
          std::string{"joint"}, true, false, std::optional<int64_t>{123},
          std::optional<int64_t>{0}, out.view({2}));
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected,
            "mismatched sampling index/output dtype unexpectedly accepted");
    // With top-k=1, both filter orders have a unique mathematical result,
    // independent of seed/offset and random implementation details.
    for (const std::string order : {"top_k_first", "joint"}) {
      both<TopKTopPSamplingFromLogits>(
          stream, [&] { out.poison(); },
          [&] {
            expect(out, std::vector<int64_t>{2, 1},
                   "sampling selected-row argmax");
            require(top_k == std::vector<int64_t>({1, 1}) &&
                        top_p == std::vector<float>({0.7f, 1.f}),
                    "sampling modified host controls");
          },
          logits.view({3, 4}), tk, tp, indices, order, true, false,
          std::optional<int64_t>{123}, std::optional<int64_t>{0},
          out.view({2}));
      auto plan = TopKTopPSamplingFromLogits::Make(
          config, logits.view({3, 4}), tk, tp, indices, order, true, false,
          std::optional<int64_t>{123}, std::optional<int64_t>{0},
          out.view({2}));
      Storage workspace(plan->workspace_size_in_bytes());
      Handle handle;
      handle.set_stream(stream.value);
      handle.set_workspace(workspace.data);
      handle.set_workspace_size_in_bytes(workspace.bytes);
      out.poison();
      (*plan)(handle, logits.view({3, 4}), tk, tp, indices, order, true, false,
              std::optional<int64_t>{321}, std::optional<int64_t>{100},
              out.view({2}));
      stream.sync();
      expect(out, std::vector<int64_t>{2, 1}, "dynamic sampling seed/offset");
#ifdef INFINIOPS_TEST_MODERN_SAMPLING
      using C = contracts::TopKTopPSamplingFromLogits;
      Context ctx(logits.view({3, 4}).device());
      ctx.stream = stream.value;
      const C::Attrs attrs{order == "top_k_first", true};
      const C::Args args{logits.view({3, 4}), tk, tp, out.view({2}), indices};
      auto modern = functional::prepare_top_k_top_p_sampling_from_logits_args(ctx, args, attrs);
      require(!modern.capture_safe() && !plan->capture_safe(), "sampling must retain host replay");
      require(modern.workspace_size_in_bytes() == workspace.bytes, "sampling workspace size changed");
      bool missing_workspace = false;
      out.poison();
      try { modern.run(ctx, args); }
      catch (const std::invalid_argument &) { missing_workspace = true; }
      require(missing_workspace, "sampling accepted missing workspace");
      expect(out, std::vector<int64_t>{-1, -1}, "missing workspace preserves sampling output");
      ctx.workspace = workspace.data;
      ctx.workspace_size_in_bytes = workspace.bytes;
      Buffer<int64_t> rebound(stream, 2), gpu_rows(stream, std::vector<int64_t>{2, 0});
      std::vector<int64_t> ks{4, -12, 4}, ids{2, 0};
      std::vector<double> ps{1., -12., 1.};
      Buffer<__half> uniform(stream, std::vector<float>(12, 0.f));
      const Tensor live_k(ks.data(), {2}, DataType::kInt64, host, {2});
      // Match the prepared view dtype and stride before replacing addresses.
      const Tensor prototype_k(top_k.data(), {2}, DataType::kInt64, host);
      const Tensor live_p(ps.data(), {2}, DataType::kFloat64, host, {2});
      const Tensor live_indices(ids.data(), {2}, DataType::kInt64, host);
      const C::Args mixed{uniform.view({3, 4}), live_k, live_p, rebound.view({2}), live_indices};
      auto random = functional::prepare_top_k_top_p_sampling_from_logits_args(ctx, mixed, attrs);
      std::set<int64_t> draws;
      for (int64_t i = 0; i < 24; ++i) {
        const int64_t seed = (i / 12) ? -321 : 123;
        const int64_t offset = i % 12;
        const C::Args invocation{mixed.logits, mixed.top_k, mixed.top_p, mixed.out, mixed.indices, seed, offset};
        random.run(ctx, invocation);
        const auto sampled = rebound.download();
        if (seed >= 0) {
          TopKTopPSamplingFromLogits::Call(handle, config, mixed.logits, live_k, live_p,
                                          mixed.indices, order, true, false, seed, offset, out.view({2}));
          expect(rebound, out.download(), "modern stochastic sampling matches old RNG");
        } else {
          rebound.poison();
          random.run(ctx, invocation);
          expect(rebound, sampled, "signed seed replays the same RNG bits");
        }
        require(sampled[0] >= 0 && sampled[0] < 4 && sampled[1] >= 0 && sampled[1] < 4,
                "stochastic sampling emitted a token outside the vocabulary");
        draws.insert(sampled[1]);
      }
      require(draws.size() > 1, "RNG fixture failed to exercise distinct sampling outcomes");
      out.poison();
      bool legacy_overflow = false;
      try {
        TopKTopPSamplingFromLogits::Call(handle, config, mixed.logits, live_k, live_p,
                                        mixed.indices, order, true, false, -321, 0, out.view({2}));
      } catch (const std::exception &error) {
        legacy_overflow = std::string_view(error.what()).find("too large to fit in int64_t") !=
                          std::string_view::npos;
      }
      require(legacy_overflow, "legacy sampling no longer preserves signed-seed rejection");
      expect(out, std::vector<int64_t>{-1, -1}, "legacy RNG packing failure preserves output");
      std::vector<int64_t> changed_ids{0, 2}, changed_k{1, 1};
      const Tensor row_rebind(changed_ids.data(), {2}, DataType::kInt64, host);
      const Tensor k_rebind(changed_k.data(), {2}, DataType::kInt64, host);
      const C::Args host_rebind{args.logits, k_rebind, tp, rebound.view({2}), row_rebind, -7, 11};
      modern.run(ctx, host_rebind);
      expect(rebound, std::vector<int64_t>{1, 2}, "host controls and output rebind");
      changed_ids[0] = 99;
      bool rejected = false;
      const auto untouched = rebound.download();
      try { modern.run(ctx, host_rebind); }
      catch (const std::invalid_argument &) { rejected = true; }
      require(rejected, "invalid host row index accepted");
      expect(rebound, untouched, "invalid host row preserves output");
      rejected = false;
      try { modern.run(ctx, {args.logits, prototype_k, tp, rebound.view({2}), indices, 1, -1}); }
      catch (const std::invalid_argument &) { rejected = true; }
      require(rejected, "negative sampling offset accepted");
      const C::Args device_args{args.logits, tk, tp, rebound.view({2}), gpu_rows.view({2}), 4, 3};
      auto device_plan = functional::prepare_top_k_top_p_sampling_from_logits_args(ctx, device_args, attrs);
      device_plan.run(ctx, device_args);
      expect(rebound, std::vector<int64_t>{2, 1}, "device row indices");
      rejected = false;
      try { modern.run(ctx, device_args); }
      catch (const std::invalid_argument &) { rejected = true; }
      require(rejected, "prepared sampling accepted a changed index placement");
#endif
    }
  });
}
} // namespace

int main() {
  try {
    cuda_check(cudaSetDevice(0), "set device");
    Suite suite;
    varlen(suite);
    kv_cache(suite);
    sampling(suite);
    require(suite.passed.size() + suite.failed.size() == 3,
            "attention/sampling case inventory mismatch");
    std::cout << "SUMMARY executed_operators=3 passed_cases="
              << suite.passed.size() << " failed_cases=" << suite.failed.size()
              << " full_sdk_qualified=false\n";
    return suite.failed.empty() ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << "FATAL " << error.what() << '\n';
    return 2;
  }
}

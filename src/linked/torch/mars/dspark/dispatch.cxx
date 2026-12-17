#include <c10/cuda/CUDAGuard.h>
#include <infiniccl/comm.h>

#include "bridge.hpp"
#include "provider.hpp"
namespace infini::ops::mars::dspark::bridge {
std::shared_ptr<void> acquire(int);
struct Scope {
  c10::InferenceMode guard;
  c10::cuda::CUDAStreamGuard stream;
  std::shared_ptr<void> owner;
  void* handle;
  Scope(void* s, View v)
      : stream(c10::cuda::getStreamFromExternal((cudaStream_t)s, v.device)),
        owner(acquire(v.device)),
        handle(owner.get()) {}
  Scope(void* s, const List& l) : Scope(s, l.at(0)) {}
};
static T wrap(View v) {
  constexpr at::ScalarType types[] = {at::kFloat, at::kBFloat16, at::kChar,
                                      at::kInt,   at::kLong,     at::kHalf};
  TORCH_CHECK(v.device == c10::cuda::current_device());
  return at::from_blob(
      v.data, {v.shape, size_t(v.ndim)}, {v.stride, size_t(v.ndim)},
      at::TensorOptions().dtype(types[v.type]).device(at::kCUDA, v.device));
}
static V wrap(const List& l) {
  V tensors;
  tensors.reserve(l.size());
  for (auto v : l) tensors.emplace_back(wrap(v));
  return tensors;
}
}  // namespace infini::ops::mars::dspark::bridge

namespace infini::ops::mars::dspark::bridge {
void embed(void* stream, View v_ids, View v_weight, View v_hidden) {
  Scope scope(stream, v_ids);
  Provider op{scope.handle};
  auto ids = wrap(v_ids);
  auto weight = wrap(v_weight);
  auto hidden = wrap(v_hidden);
  hidden.copy_(op.embed(ids.flatten(), weight));
}
void pre(void* stream, View v_x, View v_fn, View v_scale, View v_base,
         View v_norm, View v_hidden, View v_alpha, View v_beta) {
  Scope scope(stream, v_x);
  Provider op{scope.handle};
  auto x = wrap(v_x);
  auto fn = wrap(v_fn);
  auto scale = wrap(v_scale);
  auto base = wrap(v_base);
  auto norm = wrap(v_norm);
  auto hidden = wrap(v_hidden);
  auto alpha = wrap(v_alpha);
  auto beta = wrap(v_beta);
  op.pre(x, {{"hc0", fn}, {"hc1", scale}, {"hc2", base}, {"hc3", norm}}, "hc",
         hidden, alpha, beta);
}
void post(void* stream, View v_x, View v_alpha, View v_beta, View v_residual,
          View v_hidden) {
  Scope scope(stream, v_x);
  Provider op{scope.handle};
  auto x = wrap(v_x);
  auto alpha = wrap(v_alpha);
  auto beta = wrap(v_beta);
  auto residual = wrap(v_residual);
  auto hidden = wrap(v_hidden);
  op.post(x, {{}, alpha, beta}, residual, hidden);
}
void feed_forward(void* stream, View v_x, View v_ids, View v_gate, View v_route,
                  View v_up, View v_up_scale, View v_down, View v_down_scale,
                  View v_shared_up, View v_shared_us, View v_shared_down,
                  View v_shared_ds, int64_t hashed, View v_routed,
                  View v_shared) {
  Scope scope(stream, v_x);
  Provider op{scope.handle};
  auto x = wrap(v_x);
  auto ids = wrap(v_ids);
  auto gate = wrap(v_gate);
  auto route = wrap(v_route);
  auto up = wrap(v_up);
  auto up_scale = wrap(v_up_scale);
  auto down = wrap(v_down);
  auto down_scale = wrap(v_down_scale);
  auto shared_up = wrap(v_shared_up);
  auto shared_us = wrap(v_shared_us);
  auto shared_down = wrap(v_shared_down);
  auto shared_ds = wrap(v_shared_ds);
  auto routed = wrap(v_routed);
  auto shared = wrap(v_shared);
  W w{{"gate", gate},
      {"route", route},
      {"up0", up},
      {"up1", up_scale},
      {"down0", down},
      {"down1", down_scale},
      {"shared0", shared_up},
      {"shared1", shared_us},
      {"shared_down0", shared_down},
      {"shared_down1", shared_ds}};
  shared.copy_(op.shared(x, w));
  op.moe(x, ids.flatten(), w, hashed, routed);
}
void head(void* stream, View v_x, View v_fn, View v_scale, View v_base,
          View v_norm, View v_weight, int64_t batch, int64_t length,
          int64_t prefill, View v_logits) {
  Scope scope(stream, v_x);
  Provider op{scope.handle};
  auto x = wrap(v_x);
  auto fn = wrap(v_fn);
  auto scale = wrap(v_scale);
  auto base = wrap(v_base);
  auto norm = wrap(v_norm);
  auto weight = wrap(v_weight);
  auto logits = wrap(v_logits);
  auto h = prefill ? x.slice(0, length - 1, batch * length, length) : x;
  logits.copy_(op.head(h,
                       {{"hc_head_fn", fn},
                        {"hc_head_base", base},
                        {"hc_head_scale", scale},
                        {"norm.weight", norm}},
                       weight));
}
void markov(void* stream, View v_logits, View v_id, View v_w1, View v_w2,
            int64_t step, View v_out) {
  Scope scope(stream, v_logits);
  Provider op{scope.handle};
  auto logits = wrap(v_logits);
  auto id = wrap(v_id);
  auto w1 = wrap(v_w1);
  auto w2 = wrap(v_w2);
  auto out = wrap(v_out);
  out.copy_(
      op.markov(logits.view({id.numel(), -1, logits.size(-1)}).select(1, step),
                id, {{"markov1", w1}, {"markov2", w2}}));
}
void accept(void* stream, View v_candidate, View v_verified, View v_count) {
  Scope scope(stream, v_candidate);
  Provider op{scope.handle};
  auto candidate = wrap(v_candidate);
  auto verified = wrap(v_verified);
  auto count = wrap(v_count);
  count.copy_(op.accept(candidate, verified));
}
void advance(void* stream, View v_anchor, View v_start, View v_positions,
             int64_t noise, View v_query, View v_pos, View v_draft_pos) {
  Scope scope(stream, v_anchor);
  Provider op{scope.handle};
  auto anchor = wrap(v_anchor);
  auto start = wrap(v_start);
  auto positions = wrap(v_positions);
  auto query = wrap(v_query);
  auto pos = wrap(v_pos);
  auto draft_pos = wrap(v_draft_pos);
  query.fill_(noise);
  query.slice(1, 0, 1).copy_(anchor);
  pos.copy_(op.advance(query, start, positions));
  draft_pos.copy_(pos.slice(1, 0, query.size(1)));
}
void commit(void* stream, View v_verified, View v_count, View v_token,
            View v_start) {
  Scope scope(stream, v_verified);
  Provider op{scope.handle};
  auto verified = wrap(v_verified);
  auto count = wrap(v_count);
  auto token = wrap(v_token);
  auto start = wrap(v_start);
  token.copy_(verified.gather(1, (count - 1).unsqueeze(1)));
  start.add_(count).clamp_max_(8191);
}
void tail(void* stream, View v_x, int64_t batch, int64_t length,
          View v_features) {
  Scope scope(stream, v_x);
  Provider op{scope.handle};
  auto x = wrap(v_x);
  auto features = wrap(v_features);
  features.copy_(op.tail(x, batch, length));
}
void rope_table(void* stream, View v_ref, int64_t compressed, View v_table) {
  Scope scope(stream, v_ref);
  Provider op{scope.handle};
  auto ref = wrap(v_ref);
  auto table = wrap(v_table);
  table.copy_(op.frequencies(compressed, ref));
}
void attention(void* stream, View v_x, View v_table, View v_pos, List v_weights,
               int64_t ratio, int64_t window, int64_t prefill, int64_t offset,
               int64_t batch, int64_t length, int64_t compact, View v_out,
               List v_cache) {
  Scope scope(stream, v_x);
  Provider op{scope.handle};
  auto x = wrap(v_x);
  auto table = wrap(v_table);
  auto pos = wrap(v_pos);
  auto weights = wrap(v_weights);
  auto out = wrap(v_out);
  auto cache = wrap(v_cache);
  Cache c;
  c.ratio = ratio;
  c.window = window;
  c.kv = cache.at(0);
  if (ratio > 0) c.raw = cache.at(1);
  if (ratio == 4) {
    c.keys = cache.at(2);
    c.index = cache.at(3);
  }
  W w;
  size_t j = 0;
  for (auto name :
       {"qkv0", "qkv1", "qn", "kn", "qb0", "qb1", "sink", "oa", "ob0", "ob1"})
    w.emplace(name, weights.at(j++));
  if (ratio > 0)
    for (auto name : {"compress0", "compress1", "compress2"})
      w.emplace(name, weights.at(j++));
  if (ratio == 4)
    for (auto name : {"index0", "index1", "index2", "iq0", "iq1", "iw"})
      w.emplace(name, weights.at(j++));
  out.copy_(op.attention(x, w, c, table, pos.flatten(), prefill, offset, batch,
                         length, compact));
}
void update(void* stream, View v_features, View v_pos, View v_table,
            List v_weights, List v_accepted, List v_windows) {
  Scope scope(stream, v_features);
  Provider op{scope.handle};
  auto features = wrap(v_features);
  auto pos = wrap(v_pos);
  auto table = wrap(v_table);
  auto weights = wrap(v_weights);
  auto accepted = wrap(v_accepted);
  auto windows = wrap(v_windows);
  std::vector<Cache> caches(3);
  std::vector<W> ws(3);
  ws[0] = {{"main_proj", weights.at(0)}, {"main_norm", weights.at(1)}};
  for (int i = 0; i < 3; i++) {
    caches[i].kv = windows.at(i);
    ws[i]["qkv0"] = weights.at(2 + 3 * i);
    ws[i]["qkv1"] = weights.at(3 + 3 * i);
    ws[i]["kn"] = weights.at(4 + 3 * i);
  }
  op.update(features,
            accepted.empty() ? pos.repeat({features.size(0)}) : pos.flatten(),
            accepted.empty() ? T{} : accepted[0], ws, caches, table);
}
void concat(void* stream, List v_parts, int64_t axis, View v_out) {
  Scope scope(stream, v_parts);
  Provider op{scope.handle};
  auto parts = wrap(v_parts);
  auto out = wrap(v_out);
  at::cat_out(out, parts, axis);
}
void increment(void* stream, View v_delta, View v_start) {
  Scope scope(stream, v_delta);
  Provider op{scope.handle};
  auto delta = wrap(v_delta);
  auto start = wrap(v_start);
  start.add_(delta);
}
void tp_greedy(void* stream, void* comm, View v_logits, int64_t rank,
               View v_out) {
  Scope scope(stream, v_logits);
  Provider op{scope.handle};
  auto logits = wrap(v_logits);
  auto out = wrap(v_out);
  auto [value, index] = logits.max(1);
  auto pairs =
      at::empty({16, logits.size(0)}, logits.options().dtype(at::kFloat));
  auto local = pairs.narrow(0, rank * 2, 2);
  local[0].copy_(value);
  local[1].copy_(index + rank * logits.size(1));
  TORCH_CHECK(
      infinicclAllGather(local.data_ptr(), pairs.data_ptr(), local.numel(),
                         infinicclFloat32, comm, stream) == infinicclSuccess,
      "TP gather");
  auto best = pairs.slice(0, 0, 16, 2).argmax(0, true);
  out.copy_(pairs.slice(0, 1, 16, 2).gather(0, best).reshape_as(out));
}
}  // namespace infini::ops::mars::dspark::bridge

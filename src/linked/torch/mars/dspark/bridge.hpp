#pragma once
#include <cstdint>
#include <vector>
namespace infini::ops::mars::dspark::bridge {
struct View {
  void* data;
  int device, type, ndim;
  int64_t shape[5], stride[5];
};
using List = std::vector<View>;
void embed(void* stream, View v_ids, View v_weight, View v_hidden);
void pre(void* stream, View v_x, View v_fn, View v_scale, View v_base,
         View v_norm, View v_hidden, View v_alpha, View v_beta);
void post(void* stream, View v_x, View v_alpha, View v_beta, View v_residual,
          View v_hidden);
void feed_forward(void* stream, View v_x, View v_ids, View v_gate, View v_route,
                  View v_up, View v_up_scale, View v_down, View v_down_scale,
                  View v_shared_up, View v_shared_us, View v_shared_down,
                  View v_shared_ds, int64_t hashed, View v_routed,
                  View v_shared);
void head(void* stream, View v_x, View v_fn, View v_scale, View v_base,
          View v_norm, View v_weight, int64_t batch, int64_t length,
          int64_t prefill, View v_logits);
void markov(void* stream, View v_logits, View v_id, View v_w1, View v_w2,
            int64_t step, View v_out);
void accept(void* stream, View v_candidate, View v_verified, View v_count);
void advance(void* stream, View v_anchor, View v_start, View v_positions,
             int64_t noise, View v_query, View v_pos, View v_draft_pos);
void commit(void* stream, View v_verified, View v_count, View v_token,
            View v_start);
void tail(void* stream, View v_x, int64_t batch, int64_t length,
          View v_features);
void rope_table(void* stream, View v_ref, int64_t compressed, View v_table);
void attention(void* stream, View v_x, View v_table, View v_pos, List v_weights,
               int64_t ratio, int64_t window, int64_t prefill, int64_t offset,
               int64_t batch, int64_t length, int64_t compact, View v_out,
               List v_cache);
void update(void* stream, View v_features, View v_pos, View v_table,
            List v_weights, List v_accepted, List v_windows);
void concat(void* stream, List v_parts, int64_t axis, View v_out);
void increment(void* stream, View v_delta, View v_start);
void tp_greedy(void* stream, void* comm, View v_logits, int64_t rank,
               View v_out);
}  // namespace infini::ops::mars::dspark::bridge

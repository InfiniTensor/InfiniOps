#pragma once
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/cuda/CUDAStream.h>

#include <unordered_map>
namespace infini::ops::mars::dspark {
using T = at::Tensor;
using C = const T&;
using O = std::optional<T>;
using W = std::unordered_map<std::string, T>;
using V = std::vector<T>;
using I = int64_t;
struct Cache {
  int ratio, window;
  T kv, keys, raw, index;
  Cache() = default;
};
struct Provider {
  // A provider lives for exactly one dispatch. The two expert branches
  // consume the same normalized activation, never cache across calls.
  T shared_input, shared_scale;
  void shared(C x, const W& w, T out);
  void project_into(C x, const W& w, const std::string& name, T out);
  T embed(C ids, C weight);
  T markov(C logits, C id, const W& w);
  T advance(C token, C start, C positions);
  T accept(C draft, C verified);
  T tail(C x, int b, int s);
  T norm(T x, O w = {});
  T linear(C x, C w, C scale);
  T verification_queries(C qkv, const W& w, T& index_q, bool indexed);
  T linear(C x, const W& w, std::string name) {
    return linear(x, w.at(name + "0"), w.at(name + "1"));
  }
  void pre(C x, const W& w, std::string name, T hidden, T a, T c);
  void post(C x, const V& h, C y, T z);
  void experts(C x, C ids, C prob, const W& w, T result);
  void moe(C x, C ids, const W& w, bool hashed, T result);
  T head(C x, const W& w, C proj);
  T frequencies(bool compressed, C ref);
  void attention(C x, const W& w, Cache& c, C table, C pos, bool prefill,
              int offset, int b, int s, bool short_seq, T result);
  void update(C features, C pos, C count, const std::vector<W>& weights,
              std::vector<Cache>& caches, C table);
};
inline unsigned long stream() {
  return (unsigned long)c10::cuda::getCurrentCUDAStream().stream();
}
}  // namespace infini::ops::mars::dspark

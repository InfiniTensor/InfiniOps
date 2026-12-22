#include "vendor.hpp"
using namespace infini::ops::mars::dspark;
void mhc_pre_big_fuse_out(T, T, T, T, T, T, T, T, double, double, double,
                          double, long, long, O, O, O, O, double, long, O);
namespace infini::ops::mars::dspark {
static void invoke(const char* name, std::initializer_list<c10::IValue> args) {
  thread_local std::unordered_map<std::string, c10::OperatorHandle> handlers;
  auto it = handlers.find(name);
  if (it == handlers.end())
    it = handlers
             .emplace(name,
                      c10::Dispatcher::singleton().findSchemaOrThrow(name, ""))
             .first;
  c10::Stack stack(args);
  it->second.callBoxed(&stack);
}
static std::pair<T, T> quant(T x) {
  x = x.contiguous();
  T a = at::empty_like(x, at::kChar),
    s = at::empty({x.size(0), 1}, x.options().dtype(at::kFloat));
  invoke("_C::dynamic_scaled_int8_quant", {a, x, s, {}});
  return {a, s};
}
T Provider::norm(T x, O w) {
  x = x.contiguous();
  T y = at::empty_like(x);
  invoke("_C::rms_norm", {y, x, w, 1e-6, false});
  return y;
}
T Provider::linear(C x, C w, C scale) {
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1) &&
              w.scalar_type() == at::kChar);
  auto [a, s] = quant(x);
  auto y = x.new_empty({x.size(0), w.size(0)});
  Gemm op(x.size(0), w.size(0), w.size(1));
  op.scales(s, scale);
  op.linear(a, w, y);
  return y;
}
extern "C" void mx_norm_query(const void*, const void*, void*, int,
                              unsigned long);

T Provider::verification_queries(C qkv, const W& w, T& index_q, bool indexed) {
  const auto& gamma = w.at("qn");
  TORCH_CHECK(qkv.is_contiguous() && qkv.size(1) == 1536 &&
              qkv.scalar_type() == at::kBFloat16 && gamma.is_contiguous() &&
              gamma.numel() == 1024 && gamma.scalar_type() == at::kBFloat16);
  auto qr = qkv.new_empty({qkv.size(0), 1024});
  mx_norm_query(qkv.data_ptr(), gamma.data_ptr(), qr.data_ptr(), qr.size(0),
                stream());
  // Both projections consume exactly the same per-token INT8 values.
  auto [input, scale] = quant(qr);
  auto project = [&](const std::string& name) {
    const auto& weight = w.at(name + "0");
    TORCH_CHECK(weight.size(1) == input.size(1));
    auto y = qr.new_empty({input.size(0), weight.size(0)});
    Gemm op(input.size(0), weight.size(0), weight.size(1));
    op.scales(scale, w.at(name + "1"));
    op.linear(input, weight, y);
    return y;
  };
  auto q = project("qb");
  if (indexed) index_q = project("iq");
  return q;
}

static T activate(C x) {
  auto y = x.new_empty({x.size(0), x.size(1) / 2});
  invoke("_C::silu_and_mul_with_clamp", {y, x, 10., 1., 0., false});
  return y;
}
void Provider::pre(C x, const W& w, std::string name, T hidden, T a, T c) {
  auto n = x.size(0);
  std::optional<int> k = n <= 256 ? 64 : 16;
  auto& fn = w.at(name + "0");
  T parts = fn.new_empty({*k, n, 24}), sq = fn.new_empty({*k, n});
  Gemm(n, 24, 16384, 1, 1, false, true).prenorm(x, fn, parts, sq, *k);
  T y = x.new_empty({n, 4096});
  mhc_pre_big_fuse_out(parts, sq, w.at(name + "1"), w.at(name + "2"), x, a, c,
                       y, 1e-6, 1e-6, 1e-6, 2., 20, *k, {}, {}, {}, {}, 1e-6, 0,
                       {});
  invoke("_C::rms_norm", {hidden, y, w.at(name + "3"), 1e-6, false});
}
void Provider::experts(C x, C indices, C prob, const W& w, T result) {
  auto ids = indices.to(at::kInt).contiguous();
  I m = ids.size(0), k = ids.size(1);

  std::unordered_map<int, V> layouts;
  auto project = [&](C t, std::string name, bool last) {
    auto [a, s] = last || !shared_input.defined() ? quant(t)
                   : std::make_pair(shared_input, shared_scale);
    auto& raw = w.at(name + "0");
    bool packed = raw.scalar_type() == at::kInt;

    I e = raw.size(0), n = raw.size(1), d = raw.size(2) * (packed ? 8 : 1),
      top = last ? 1 : k;
    TORCH_CHECK(a.size(1) == d && a.size(0) * top == m * k && e == 256);
    auto y = x.new_empty({m * k, n});
    Gemm op(a.size(0), n, d, e, top, packed);
    int tile = op.tile(top);
    TORCH_CHECK(tile > 0, "No native fused MoE kernel");
    if (!layouts.count(tile)) {
      I size = std::min(m * k * tile, m * k + e * (tile - 1));
      T order = ids.new_empty({size}),
        groups = ids.new_empty({(size + tile - 1) / tile}),
        count = ids.new_empty({1});
      invoke("_moe_C::moe_align_block_size",
             {ids, e, tile, order, groups, count, {}});
      layouts.emplace(tile, V{order, groups, count});
    }
    auto& l = layouts.at(tile);
    op.scales(s, w.at(name + "1"));
    op.experts(a, raw, y, prob, l, top, last);
    return y;
  };
  auto up = activate(project(x, "up", false));
  auto down = project(up, "down", true).view({m, k, -1});

  invoke("_moe_C::moe_sum", {down, result, {}, {}});
}
void Provider::moe(C x, C ids, const W& w, bool hashed, T result) {
  T logits = at::mm(x, w.at("gate").t(), at::kFloat), chosen, prob;
  if (hashed) {
    chosen = w.at("route").index_select(0, ids);
    T raw = at::softplus(logits.gather(1, chosen)).sqrt_();
    prob = raw * (1.5 / raw.sum(1, true));
  } else {
    prob = logits.new_empty({x.size(0), 6});
    chosen = at::empty_like(prob, at::kInt);
    invoke("_moe_C::topk_softplus_sqrt", {prob,
                                          chosen,
                                          at::empty_like(chosen),
                                          logits,
                                          true,
                                          1.5,
                                          w.at("route"),
                                          {},
                                          {},
                                          {},
                                          {},
                                          0});
  }
  experts(x, chosen, prob, w, result);
}
T Provider::head(C hidden, const W& w, C proj) {
  T x = hidden.to(at::kFloat), flat = x.flatten(1);
  T a = at::linear(flat, w.at("hc_head_fn")) *
        at::rsqrt(flat.square().mean(1, true) + 1e-6);
  T mix = at::sigmoid(a * w.at("hc_head_scale") + w.at("hc_head_base")) + 1e-6;
  return at::linear(norm((x * mix.unsqueeze(2)).sum(1).to(at::kBFloat16),
                         w.at("norm.weight")),
                    proj);
}
}  // namespace infini::ops::mars::dspark
extern "C" void mx_post(const void*, const void*, const void*, const void*,
                        void*, int, unsigned long);
namespace infini::ops::mars::dspark {
void Provider::project_into(C x, const W& w, const std::string& name, T out) {
  auto& weight = w.at(name + "0");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == x.scalar_type() &&
              out.numel() == x.size(0) * weight.size(0));
  auto [input, scale] = quant(x);
  Gemm op(x.size(0), weight.size(0), weight.size(1));
  op.scales(scale, w.at(name + "1"));
  op.linear(input, weight, out);
}
void Provider::shared(C x, const W& w, T out) {
  std::tie(shared_input, shared_scale) = quant(x);
  const auto& weight = w.at("shared0");
  T up = x.new_empty({x.size(0), weight.size(0)});
  Gemm op(x.size(0), weight.size(0), weight.size(1));
  op.scales(shared_scale, w.at("shared1"));
  op.linear(shared_input, weight, up);
  project_into(activate(up), w, "shared_down", out);
}
T Provider::embed(C ids, C weight) {
  return at::embedding(weight, ids)
      .unsqueeze(1)
      .expand({-1, 4, -1})
      .contiguous();
}
T Provider::markov(C logits, C id, const W& w) {
  return logits.to(at::kFloat) +
         at::linear(at::embedding(w.at("markov1"), id.flatten()),
                    w.at("markov2"))
             .to(at::kFloat);
}
T Provider::accept(C candidate, C verified) {
  auto match =
      candidate.slice(1, 1).eq(verified.slice(1, 0, candidate.size(1) - 1));
  return match.to(at::kInt).cumprod(1).sum(1) + 1;
}
T Provider::tail(C x, int b, int s) {
  return x.view({b, s, 4, 4096}).slice(1, std::max(0, s - 128)).mean(2);
}
T Provider::advance(C token, C start, C positions) {
  return start.unsqueeze(1) + positions.slice(0, 0, token.size(1) + 1);
}
void Provider::post(C x, const V& h, C y, T z) {
  TORCH_CHECK(x.is_contiguous() && y.is_contiguous() &&
              h[1].scalar_type() == at::kFloat);
  mx_post(x.data_ptr(), h[1].data_ptr(), h[2].data_ptr(), y.data_ptr(),
          z.data_ptr(), x.size(0), stream());
}
}  // namespace infini::ops::mars::dspark

#include <cmath>

#include "provider.hpp"
extern "C" {
void mx_aggregate(const void*, const void*, const void*, void*, void*, int, int,
                  int, int, int, bool, unsigned long);
void mx_norm_rope_store(void*, const void*, const void*, const void*,
                        const void*, void*, int, int, int, int, unsigned long);
void mx_save(const void*, const void*, const void*, void*, int, int, int, int,
             unsigned long);
void mx_rope(void*, const void*, int, int, int, int, unsigned long);
void mx_compact(const void*, void*, const void*, const void*, const void*,
                const void*, void*, void*, int, int, int, int, int, int,
                unsigned long);
void mx_gather_bank(const void*, const void*, const void*, void*, int, int,
                    int, unsigned long);
void mx_mask(const void*, const void*, const void*, const void*, void*, int,
             int, int, int, int, unsigned long);
}
void top_k_per_row_decode(const at::Tensor&, long, const at::Tensor&,
                          at::Tensor&, long, long, long, long);
void top_k_per_row_prefill(const at::Tensor&, const at::Tensor&,
                           const at::Tensor&, at::Tensor&, long, long, long,
                           long);
void rms_norm(at::Tensor&, at::Tensor&, std::optional<at::Tensor>, double,
              bool);
namespace infini::ops::mars::dspark {
T Provider::frequencies(bool comp, C ref) {
  double base = comp ? 160000. : 10000.;
  auto i = at::arange(32, ref.options().dtype(at::kFloat));
  auto freq = at::pow(base, -i / 32.);
  if (comp) {
    auto cutoff = [&](int r) {
      return 32 * std::log(65536 / (2 * M_PI * r)) / std::log(base);
    };
    auto lo = std::floor(cutoff(32)), hi = std::ceil(cutoff(1));
    freq *= 1. - (15. / 16.) * ((i - lo) / (hi - lo)).clamp(0, 1);
  }
  auto a = at::outer(at::arange(8200, ref.options().dtype(at::kLong)), freq);
  return at::stack({a.cos(), a.sin()}, -1);
}
static T rotate(T x, C cs, int sign = 1) {
  x = x.contiguous();
  int d = x.size(-1), rows = x.numel() / d;
  TORCH_CHECK(cs.is_contiguous() && rows % cs.size(0) == 0 &&
              x.scalar_type() == at::kBFloat16);
  mx_rope(x.data_ptr(), cs.data_ptr(), rows, d, rows / cs.size(0), sign,
          stream());
  return x;
}
static void save(C x, C pos, C count, C kv, int win, int s) {
  TORCH_CHECK(x.is_contiguous() && x.numel() == pos.numel() * 512 &&
              pos.numel() % s == 0 && pos.numel() <= kv.size(0) * s);
  mx_save(x.data_ptr(), pos.data_ptr(),
          count.defined() ? count.data_ptr() : nullptr, kv.data_ptr(),
          kv.stride(0), win, s, x.numel() / 512, stream());
}
void Provider::update(C features, C pos, C count, const std::vector<W>& weights,
                      std::vector<Cache>& caches, C table) {
  auto& w = weights[0];
  T x = norm(at::linear(features.flatten(0, 1), w.at("main_proj")),
             w.at("main_norm"));
  auto cs = table.index_select(0, pos);
  for (int i = 0; i < 3; i++) {
    auto& a = weights[i];
    T kv = linear(x, a.at("qkv0").slice(0, 1024), a.at("qkv1").slice(0, 1024));
    save(rotate(norm(kv, a.at("kn")), cs), pos, count, caches[i].kv, 136,
         features.size(1));
  }
}
static T compact(C x, const W& w, Cache& c, C table, C pos, bool pre, int off,
                 int b, int s, int d) {
  int r = c.ratio;
  std::string name = d == 128 ? "index" : "compress";
  auto state = (d == 128 ? c.index : c.raw).narrow(0, off, b);
  auto buf = (d == 128 ? c.keys : c.kv.slice(1, c.window)).narrow(0, off, b);
  int span = state.size(1);
  T raw = at::linear(x, w.at(name + "0"));
  auto& ape = w.at(name + "1");
  auto& gamma = w.at(name + "2");
  if (!pre) {
    T tmp = x.new_empty({b * s, d});
    mx_compact(raw.data_ptr(), state.data_ptr(), ape.data_ptr(),
               gamma.data_ptr(), table.data_ptr(), pos.data_ptr(),
               buf.data_ptr(), tmp.data_ptr(), buf.stride(0), d, r, span, s,
               b * s, stream());
    return buf;
  }
  raw = raw.to(at::kFloat).view({b, s, -1});
  state.zero_();
  I n = std::min(span, s), length = s / r;
  state.index_copy_(1, pos.slice(0, s - n).remainder(span),
                    raw.slice(1, s - n));
  if (!length) return buf.slice(1, 0, 0);
  auto parts =
      raw.slice(1, 0, length * r).reshape({b, length, r, -1}).chunk(2, -1);
  T v = parts[0], g = parts[1] + ape;
  if (r == 4) {
    auto overlap = [&](C t, float pad) {
      return at::cat(
          {at::constant_pad_nd(t.narrow(1, 0, length - 1).slice(3, 0, d),
                               {0, 0, 0, 0, 1, 0}, pad),
           t.slice(3, d)},
          2);
    };
    v = overlap(v, 0);
    g = overlap(g, -INFINITY);
  }
  T u = (v * g.softmax(2)).sum(2).to(at::kBFloat16).view({-1, d});
  T packed;
  auto y = at::empty_like(u);
  rms_norm(y, u, gamma, 1e-6, false);
  auto cs =
      table.index_select(0, pos.slice(0, 0, length * r, r)).repeat({b, 1, 1});
  packed = rotate(y, cs).view({b, length, d});
  buf.slice(1, 0, length).copy_(packed);
  return packed;
}
static T choose(Provider& p, C x, C qr, const W& w, C cs, C pos, C keys, int b,
                int s, bool pre, T projected = {}) {
  int n = keys.size(1);
  if (!projected.defined()) projected = p.linear(qr, w, "iq");
  T q = rotate(projected.view({-1, 64, 128}), cs)
            .view({b, s, 64, 128});
  T weights = at::linear(x, w.at("iw")).view({b, s, 64, 1});
  V parts;
  for (int start = 0; start < s; start += 128) {
    int len = std::min(128, s - start);
    T scores =
        at::bmm(q.narrow(1, start, len).flatten(1, 2), keys.transpose(1, 2))
            .view({b, len, 64, n});
    TORCH_CHECK(weights.is_contiguous() &&
                weights.scalar_type() == at::kBFloat16 &&
                scores.is_contiguous());
    T z = at::empty({b * len, n}, scores.options().dtype(at::kFloat));
    auto lens = at::empty({b * len}, pos.options().dtype(at::kInt));
    mx_aggregate(scores.data_ptr(), weights.data_ptr(), pos.data_ptr(),
                 z.data_ptr(), lens.data_ptr(), start, len, s, n, b, pre,
                 stream());
    T picks = at::empty({b * len, 512}, lens.options());
    if (pre)
      top_k_per_row_prefill(z, at::zeros_like(lens), lens, picks, b * len, n, 1,
                            512);
    else
      top_k_per_row_decode(z, 1, lens, picks, b * len, n, 1, 512);
    parts.push_back(picks.view({b, len, 512}));
  }
  return parts.size() == 1 ? parts[0] : at::cat(parts, 1);
}
extern "C" void mx_prefill_mask(const void*, const void*, const void*, void*,
                                int, int, int, int, int, unsigned long);
static T tiled_prefill(C q, C mem, C idx, C sink, int b, int s) {
  const int tiles = s / 128, limit = mem.size(1) - s;
  T local = at::constant_pad_nd(mem.narrow(1, 0, s), {0, 0, 128, 0}, 0)
                .unfold(1, 256, 128)
                .transpose(2, 3);
  T banks = limit ? at::cat({local, mem.slice(1, s).unsqueeze(1).expand(
                                        {b, tiles, limit, 512})},
                            2)
                  : local.contiguous();
  auto keys = banks.view({b * tiles, 256 + limit, 512});
  auto scores =
      at::bmm(q.view({b * tiles, 128 * 8, 512}), keys.transpose(1, 2));
  auto probs = at::empty_like(scores);
  TORCH_CHECK(idx.is_contiguous() && idx.scalar_type() == at::kLong &&
              idx.size(1) <= 640);
  mx_prefill_mask(scores.data_ptr(), sink.data_ptr(), idx.data_ptr(),
                  probs.data_ptr(), s, mem.size(1), 256 + limit, idx.size(1),
                  b * s * 8, stream());
  return at::bmm(probs, keys).view({b * s, 8, 512});
}
static T sparse(C q, C memory, C idx, C sink) {
  V blocks;
  for (I i = 0; i < q.size(0); i += 512) {
    I n = std::min<I>(512, q.size(0) - i);
    T ids = idx.narrow(0, i, n);
    T keys =
        memory.index_select(0, ids.clamp_min(0).reshape(-1)).view({n, -1, 512});
    T logits = at::bmm(q.narrow(0, i, n), keys.transpose(1, 2)).to(at::kFloat) *
               0.04419417382415922;
    logits.masked_fill_(ids.unsqueeze(1) < 0, -INFINITY);
    auto probs =
        at::cat({logits, sink.view({1, -1, 1}).expand({n, q.size(1), 1})}, 2)
            .softmax(2)
            .slice(2, 0, ids.size(1))
            .to(at::kBFloat16);
    blocks.push_back(at::bmm(probs, keys));
  }
  return at::cat(blocks, 0);
}
void Provider::attention(C x, const W& w, Cache& c, C table, C pos, bool pre,
                      int off, int b, int s, bool short_seq, T result) {
  int r = c.ratio, win = c.window;
  T kv = c.kv.narrow(0, off, b), cs = table.index_select(0, pos);
  if (pre) cs = cs.repeat({b, 1, 1});
  T qkv = linear(x, w, "qkv"), qr, q, k, index_q;
  bool fused = !pre && r >= 0 && s > 1 && s <= win;
  if (fused) {
    q = verification_queries(qkv, w, index_q, r == 4 && !short_seq)
            .view({-1, 8, 512});
    auto& gamma = w.at("kn");
    TORCH_CHECK(qkv.is_contiguous() && qkv.size(1) == 1536 &&
                gamma.is_contiguous() && gamma.numel() == 512 &&
                gamma.scalar_type() == at::kBFloat16 && pos.is_contiguous() &&
                pos.scalar_type() == at::kLong && cs.is_contiguous() &&
                cs.scalar_type() == at::kFloat && kv.stride(1) == 512);
    mx_norm_rope_store(q.data_ptr(), qkv.data_ptr(), gamma.data_ptr(),
                       cs.data_ptr(), pos.data_ptr(), kv.data_ptr(),
                       kv.stride(0), win, s, b * s, stream());
  } else {
    qr = norm(qkv.slice(1, 0, 1024), w.at("qn"));
    q = linear(qr, w, "qb");
    q = rotate(norm(q.view({-1, 512})).view({-1, 8, 512}), cs);
    k = rotate(norm(qkv.slice(1, 1024), w.at("kn")), cs).view({b, s, 512});
  }
  T y;
  if (pre) {
    int n = std::min(128, s);
    kv.index_copy_(1, pos.slice(0, s - n).remainder(win), k.slice(1, s - n));
    T idx = pos.unsqueeze(1) - at::arange(128, pos.options());
    idx = idx.expand({b, s, 128});
    T mem = k;
    if (r > 0) {
      T packed = compact(x, w, c, table, pos, true, off, b, s, 512);
      int limit = s / r;
      mem = at::cat({k, packed}, 1);
      if (r == 4 && !short_seq)
        compact(x, w, c, table, pos, true, off, b, s, 128);
      if (limit) {
        auto picks =
            at::arange(std::min(limit, 512), pos.options()).expand({b, s, -1});
        if (limit > 512) {
          auto local = [&](C a) {
            return a.view({b, s, -1})
                .slice(1, 2048)
                .reshape({b * (s - 2048), -1})
                .contiguous();
          };
          T tail = choose(*this, local(x), local(qr), w,
                          local(cs).view({-1, 32, 2}), pos.slice(0, 2048),
                          c.keys.narrow(0, off, b).slice(1, 0, limit), b,
                          s - 2048, true);
          picks = at::cat({picks.slice(1, 0, 2048), tail}, 1);
        }
        idx = at::cat(
            {idx,
             at::where((picks >= 0) &
                           (picks < at::floor_divide(pos.unsqueeze(1) + 1, r)),
                       picks + s, -1)},
            2);
      }
    }
    idx = at::where(
              idx >= 0,
              idx + at::arange(b, pos.options()).view({b, 1, 1}) * mem.size(1),
              -1)
              .reshape({b * s, -1});
    // Keep per-query reduction order for multi-window prompts whose compressed
    // keys all fit in the exact attention budget. Use tiled BMM for long
    // prompts.
    const bool tiled = s % 128 == 0 && (s <= 128 || s > 4 * 512);
    y = tiled ? tiled_prefill(q, mem, idx, w.at("sink"), b, s)
              : sparse(q, mem.view({-1, 512}), idx, w.at("sink"));
  } else {
    T picks, values;
    if (r < 0)
      values = at::cat({kv, k}, 1);
    else {
      if (!fused) save(k, pos, {}, kv, win, s);
      if (r) compact(x, w, c, table, pos, false, 0, b, s, 512);
      if (r == 4 && !short_seq) {
        compact(x, w, c, table, pos, false, 0, b, s, 128);
        picks = choose(*this, x, qr, w, cs, pos,
                       c.keys.slice(0, 0, b).slice(1, 0, 2048), b, s, false, index_q);
      }
      values = kv.slice(1, 0, win + (picks.defined() ? 2048 : 512));
    }
    if (picks.defined() && s == 1) {
      TORCH_CHECK(picks.scalar_type() == at::kInt && picks.is_contiguous());
      values = kv.new_empty({b, win + 512, 512});
      mx_gather_bank(kv.data_ptr(), picks.data_ptr(), pos.data_ptr(),
                     values.data_ptr(), kv.stride(0), win, b, stream());
      picks = T{};
    }
    int n = values.size(1);
    T scores = at::bmm(q.view({b, s * 8, 512}), values.transpose(1, 2)),
      prob = at::empty_like(scores);
    mx_mask(scores.data_ptr(), w.at("sink").data_ptr(), pos.data_ptr(),
            picks.defined() ? picks.data_ptr() : nullptr, prob.data_ptr(), n, s,
            win, r, b * s * 8, stream());
    y = at::bmm(prob, values).view({-1, 8, 512});
  }
  auto out = at::linear(rotate(y, cs, -1).view({-1, 4096}), w.at("oa"));
  project_into(out, w, "ob", result);
}
}  // namespace infini::ops::mars::dspark

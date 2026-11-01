// Identical public-SDK tests for the fixed original and candidate libraries.
// Oracles below use host equations, never another GPU operator's output.
#include "lm_nvidia_fixture.h"

using namespace infini::ops;
using namespace lm_nvidia_test;
namespace {

std::vector<float> pattern(std::size_t n, int phase = 0, float scale = .125f) {
  std::vector<float> result(n);
  for (std::size_t i = 0; i < n; ++i)
    result[i] = scale * (static_cast<int>((i * 3 + phase) % 11) - 5);
  return result;
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }

void causal_conv(Suite &suite) {
  suite.run("causal_conv1d", [&] {
    auto &s = suite.stream;
    // K4 is the fixed NVIDIA provider's real domain. Packed requests have
    // unequal lengths; the second also exercises history shorter than K-1.
    for (bool packed : {false, true}) {
      const std::size_t tokens = packed ? 5 : 4,
                        physical_batch = packed ? 1 : 2;
      const std::size_t channels = 2, pool = 3, requests = 2;
      const auto x = pattern(physical_batch * tokens * channels, 1);
      const auto w = pattern(channels * 4, 2, .25f);
      const auto initial = pattern(pool * channels * 3, 3);
      const std::vector<float> bias{.125f, -.25f};
      const std::vector<int64_t> read{1, 0}, cu{0, 2, 5};
      auto final_pool = initial;
      std::vector<float> expected(x.size()), final(requests * channels * 3);
      for (std::size_t b = 0; b < requests; ++b) {
        const auto begin = packed ? static_cast<std::size_t>(cu[b]) : 0;
        const auto length =
            packed ? static_cast<std::size_t>(cu[b + 1] - cu[b]) : tokens;
        for (std::size_t c = 0; c < channels; ++c) {
          std::vector<double> history;
          for (std::size_t i = 0; i < 3; ++i)
            history.push_back(initial[(read[b] * channels + c) * 3 + i]);
          for (std::size_t t = 0; t < length; ++t) {
            const auto offset =
                ((packed ? 0 : b) * tokens + begin + t) * channels + c;
            history.push_back(x[offset]);
            double sum = bias[c];
            for (std::size_t j = 0; j < 4; ++j)
              sum += history[t + j] * w[c * 4 + j];
            expected[offset] = static_cast<float>(sum);
          }
          for (std::size_t i = 0; i < 3; ++i) {
            final[(b * channels + c) * 3 + i] =
                static_cast<float>(history[length + i]);
            final_pool[(read[b] * channels + c) * 3 + i] =
                static_cast<float>(history[length + i]);
          }
        }
      }
      Buffer<float> input(s, x), weight(s, w), state(s, initial), b(s, bias),
          out(s, x.size()), final_state(s, final.size());
      Buffer<int64_t> indices(s, read), boundaries(s, cu);
      const std::optional<Tensor> maybe_cu =
          packed ? std::optional<Tensor>{boundaries.view({3})} : std::nullopt;
      for (bool indexed_destination : {false, true}) {
        const std::optional<Tensor> destination =
            indexed_destination ? std::optional<Tensor>{indices.view({2})}
                                : std::nullopt;
        const std::optional<Tensor> separate =
            indexed_destination
                ? std::nullopt
                : std::optional<Tensor>{final_state.view({2, 2, 3})};
        both<CausalConv1d>(
            s,
            [&] {
              state.upload(initial);
              out.poison();
              final_state.poison();
            },
            [&] {
              expect(out, expected, "causal output");
              expect(state, indexed_destination ? final_pool : initial,
                     "causal state pool");
              if (!indexed_destination)
                expect(final_state, final, "causal separate final state");
              expect(input, x, "causal readonly input");
              expect(weight, w, "causal readonly weight");
            },
            input.view({physical_batch, tokens, channels}),
            weight.view({channels, 1, 4}), state.view({pool, channels, 3}),
            std::optional<Tensor>{b.view({channels})}, maybe_cu,
            std::optional<Tensor>{indices.view({2})}, destination,
            out.view({physical_batch, tokens, channels}), separate);
      }
    }
  });
}

// Public delta-rule equations, in host double precision:
// S <- exp(g) S; delta <- beta (v - S k); S <- S + delta k^T;
// o <- S q / sqrt(Dk). State layout is [pool, Hv, Dv, Dk].
struct DeltaReference {
  std::vector<float> output, final;
};
DeltaReference delta_reference(const std::vector<float> &q,
                               const std::vector<float> &k,
                               const std::vector<float> &v,
                               const std::vector<float> &g,
                               const std::vector<float> &beta,
                               const std::vector<float> &initial,
                               std::size_t tokens, bool normalize) {
  constexpr std::size_t D = 64, Hv = 2;
  DeltaReference result{std::vector<float>(tokens * Hv * D),
                        std::vector<float>(Hv * D * D)};
  for (std::size_t h = 0; h < Hv; ++h) {
    std::vector<double> state(D * D);
    for (std::size_t i = 0; i < state.size(); ++i)
      state[i] = initial[(Hv + h) * D * D + i]; // slot 1
    for (std::size_t t = 0; t < tokens; ++t) {
      double qnorm = 1, knorm = 1;
      if (normalize) {
        double qs = 1e-6, ks = 1e-6;
        for (std::size_t j = 0; j < D; ++j) {
          qs += double(q[t * D + j]) * q[t * D + j];
          ks += double(k[t * D + j]) * k[t * D + j];
        }
        qnorm = std::sqrt(qs);
        knorm = std::sqrt(ks);
      }
      const auto decay = std::exp(double(g[t * Hv + h]));
      for (std::size_t i = 0; i < D; ++i) {
        double projection = 0;
        for (std::size_t j = 0; j < D; ++j) {
          state[i * D + j] *= decay;
          projection += state[i * D + j] * k[t * D + j] / knorm;
        }
        const auto delta =
            beta[t * Hv + h] * (v[(t * Hv + h) * D + i] - projection);
        double output = 0;
        for (std::size_t j = 0; j < D; ++j) {
          state[i * D + j] += delta * k[t * D + j] / knorm;
          output +=
              state[i * D + j] * q[t * D + j] / (qnorm * std::sqrt(double(D)));
        }
        result.output[(t * Hv + h) * D + i] = static_cast<float>(output);
      }
    }
    for (std::size_t i = 0; i < state.size(); ++i)
      result.final[h * D * D + i] = static_cast<float>(state[i]);
  }
  return result;
}

template <bool Chunk> void delta_case(Suite &suite) {
  suite.run(
      Chunk ? "chunk_gated_delta_rule" : "recurrent_gated_delta_rule", [&] {
        auto &s = suite.stream;
        constexpr std::size_t D = 64, Hv = 2, pool = 3, tokens = Chunk ? 3 : 1;
        const auto q = pattern(tokens * D, 1, .03125f),
                   k = pattern(tokens * D, 5, .03125f);
        const auto v = pattern(tokens * Hv * D, 7, .125f),
                   initial = pattern(pool * Hv * D * D, 3, .015625f);
        std::vector<float> gates(tokens * Hv), betas(tokens * Hv);
        for (std::size_t i = 0; i < gates.size(); ++i) {
          gates[i] = -.125f * float(i + 1);
          betas[i] = .25f + .0625f * float(i);
        }
        Buffer<float> qd(s, q), kd(s, k), vd(s, v), gd(s, gates), bd(s, betas),
            state(s, initial);
        Buffer<float> out(s, v.size()), final(s, Hv * D * D);
        Buffer<int64_t> indices(s, std::vector<int64_t>{1});
        for (bool normalize : {false, true})
          for (bool indexed_destination : {false, true}) {
            const auto reference = delta_reference(q, k, v, gates, betas,
                                                   initial, tokens, normalize);
            auto expected_pool = initial;
            if (indexed_destination)
              std::copy(reference.final.begin(), reference.final.end(),
                        expected_pool.begin() + Hv * D * D);
            auto reset = [&] {
              state.upload(initial);
              out.poison();
              final.poison();
            };
            auto verify = [&] {
              expect(out, reference.output, "delta output", 4e-5, 4e-5);
              expect(state, expected_pool,
                     "delta pool including untouched slots", 4e-5, 4e-5);
              if (!indexed_destination)
                expect(final, reference.final, "delta final", 4e-5, 4e-5);
              expect(qd, q, "delta readonly q");
              expect(kd, k, "delta readonly k");
              expect(vd, v, "delta readonly v");
            };
            const std::optional<Tensor> write =
                indexed_destination ? std::optional<Tensor>{indices.view({1})}
                                    : std::nullopt;
            const std::optional<Tensor> separate =
                indexed_destination
                    ? std::nullopt
                    : std::optional<Tensor>{final.view({1, Hv, D, D})};
            if constexpr (Chunk) {
              both<ChunkGatedDeltaRule>(
                  s, reset, verify, qd.view({1, tokens, 1, D}),
                  kd.view({1, tokens, 1, D}), vd.view({1, tokens, Hv, D}),
                  gd.view({1, tokens, Hv}), bd.view({1, tokens, Hv}),
                  state.view({pool, Hv, D, D}), std::optional<Tensor>{},
                  std::optional<Tensor>{indices.view({1})}, write,
                  out.view({1, tokens, Hv, D}), separate, normalize,
                  std::size_t{2});
            } else {
              both<RecurrentGatedDeltaRule>(
                  s, reset, verify, qd.view({1, tokens, 1, D}),
                  kd.view({1, tokens, 1, D}), vd.view({1, tokens, Hv, D}),
                  gd.view({1, tokens, Hv}), bd.view({1, tokens, Hv}),
                  state.view({pool, Hv, D, D}),
                  std::optional<Tensor>{indices.view({1})}, write,
                  out.view({1, tokens, Hv, D}), separate, normalize);
            }
          }
      });
}

void gating_and_scan(Suite &suite) {
  auto &s = suite.stream;
  suite.run("fused_gated_delta_net_gating", [&] {
    const std::vector<float> a_log{-.5f, .25f, .75f}, bias{.125f, -.5f, 1};
    const std::vector<float> a{-2, -.5f, 1, 2, .25f, -1},
        b{3, -2, .25f, -.5f, 1, -3};
    const float beta = 2, threshold = 1;
    std::vector<float> g(a.size()), bo(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      const double x = a[i] + bias[i % 3];
      const double softplus =
          beta * x > threshold ? x : std::log1p(std::exp(beta * x)) / beta;
      g[i] = static_cast<float>(-std::exp(double(a_log[i % 3])) * softplus);
      bo[i] = static_cast<float>(sigmoid(b[i]));
    }
    Buffer<float> al(s, a_log), ad(s, a), bd(s, b), db(s, bias),
        gout(s, a.size()), bout(s, a.size());
    both<FusedGatedDeltaNetGating>(
        s,
        [&] {
          gout.poison();
          bout.poison();
        },
        [&] {
          expect(gout, g, "gating decay");
          expect(bout, bo, "gating beta");
          expect(ad, a, "gating readonly a");
          expect(bd, b, "gating readonly b");
        },
        al.view({3}), ad.view({1, 2, 3}), bd.view({1, 2, 3}), db.view({3}),
        beta, threshold, gout.view({1, 2, 3}), bout.view({1, 2, 3}));
  });
  suite.run("mamba_selective_scan", [&] {
    constexpr std::size_t B = 2, T = 3, C = 3, S = 2, pool = 3;
    const auto x = pattern(B * T * C, 1), dt = pattern(B * T * C, 2, .25f),
               gate = pattern(B * T * C, 3, .25f);
    const auto b = pattern(B * T * S, 4), c = pattern(B * T * S, 7),
               a = pattern(C * S, 8, .125f);
    const auto initial = pattern(pool * C * S, 5), d = pattern(C, 2, .25f),
               bias = pattern(C, 3, .125f);
    std::vector<float> expected(x.size());
    std::vector<double> final(initial.begin(), initial.end());
    for (std::size_t batch = 0; batch < B; ++batch)
      for (std::size_t t = 0; t < T; ++t)
        for (std::size_t ch = 0; ch < C; ++ch) {
          const auto i = (batch * T + t) * C + ch;
          const double step = std::log1p(std::exp(double(dt[i]) + bias[ch]));
          double y = d[ch] * x[i];
          for (std::size_t j = 0; j < S; ++j) {
            const auto si = (batch * C + ch) * S + j;
            final[si] =
                std::exp(-std::exp(double(a[ch * S + j])) * step) * final[si] +
                step * b[(batch * T + t) * S + j] * x[i];
            y += final[si] * c[(batch * T + t) * S + j];
          }
          expected[i] = static_cast<float>(y * silu(gate[i]));
        }
    Buffer<float> xd(s, x), dtd(s, dt), bd(s, b), cd(s, c), ad(s, a), dd(s, d),
        gd(s, gate), biasd(s, bias), state(s, initial), out(s, x.size());
    both<MambaSelectiveScan>(
        s,
        [&] {
          state.upload(initial);
          out.poison();
        },
        [&] {
          expect(out, expected, "mamba output");
          expect(state, final, "mamba state and unused pool slot");
          expect(xd, x, "mamba readonly input");
          expect(dtd, dt, "mamba readonly dt");
        },
        out.view({B, T, C}), xd.view({B, T, C}), dtd.view({B, T, C}),
        bd.view({B, T, S}), cd.view({B, T, S}), ad.view({C, S}), dd.view({C}),
        gd.view({B, T, C}), biasd.view({C}), state.view({pool, C, S}));
  });
}

void convolution(Suite &suite) {
  suite.run("convolution", [&] {
    auto &s = suite.stream;
    // NCHW, grouped cross-correlation; asymmetric stride and nonzero padding.
    constexpr int C = 4, H = 3, W = 4, O = 4, OH = 4, OW = 2;
    const auto input = pattern(C * H * W, 2),
               weight = pattern(O * 2 * 2 * 2, 5, .25f), bias = pattern(O, 1);
    std::vector<float> expected(O * OH * OW);
    for (int oc = 0; oc < O; ++oc)
      for (int y = 0; y < OH; ++y)
        for (int x = 0; x < OW; ++x) {
          double value = bias[oc];
          for (int ic = 0; ic < 2; ++ic)
            for (int ky = 0; ky < 2; ++ky)
              for (int kx = 0; kx < 2; ++kx) {
                const int iy = y - 1 + ky, ix = 2 * x + kx;
                if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                  value += input[((oc / 2 * 2 + ic) * H + iy) * W + ix] *
                           weight[((oc * 2 + ic) * 2 + ky) * 2 + kx];
              }
          expected[(oc * OH + y) * OW + x] = static_cast<float>(value);
        }
    Buffer<float> in(s, input), w(s, weight), b(s, bias),
        out(s, expected.size());
    both<Convolution>(
        s, [&] { out.poison(); },
        [&] {
          expect(out, expected, "grouped convolution");
          expect(in, input, "conv readonly input");
          expect(w, weight, "conv readonly weights");
        },
        in.view({1, C, H, W}), w.view({O, 2, 2, 2}),
        std::optional<Tensor>{b.view({O})}, std::vector<int64_t>{1, 2},
        std::vector<int64_t>{1, 0}, std::vector<int64_t>{1, 1}, false,
        std::vector<int64_t>{0, 0}, int64_t{2}, out.view({1, O, OH, OW}));
  });
}

struct Alignment {
  std::vector<int32_t> sorted, experts, total;
};
Alignment
align_reference(const std::vector<int32_t> &ids, std::size_t experts,
                std::size_t block,
                const std::optional<std::vector<int32_t>> &map = std::nullopt) {
  const auto capacity = ids.size() < experts
                            ? ids.size() * block
                            : ids.size() + experts * (block - 1);
  Alignment result{
      std::vector<int32_t>(capacity, static_cast<int32_t>(ids.size())),
      std::vector<int32_t>((capacity + block - 1) / block, -1),
      {0}};
  std::size_t cursor = 0;
  for (std::size_t expert = 0; expert < experts; ++expert) {
    std::vector<int32_t> routed;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const auto selected = map ? map->at(ids[i]) : ids[i];
      if (selected == static_cast<int32_t>(expert))
        routed.push_back(static_cast<int32_t>(i));
    }
    const auto padded = (routed.size() + block - 1) / block * block;
    std::copy(routed.begin(), routed.end(), result.sorted.begin() + cursor);
    for (std::size_t i = 0; i < padded; i += block)
      result.experts[(cursor + i) / block] = static_cast<int32_t>(expert);
    cursor += padded;
  }
  result.total[0] = static_cast<int32_t>(cursor);
  return result;
}

void moe_alignment_and_gate(Suite &suite) {
  auto &s = suite.stream;
  suite.run("moe_align_block_size", [&] {
    const std::vector<int32_t> ids{3, 0, 1, 2, 0, 3}, map{2, 0, -1, 1};
    Buffer<int32_t> id(s, ids), mapping(s, map);
    for (bool mapped : {false, true}) {
      const auto experts = mapped ? 3u : 4u;
      const auto reference = align_reference(
          ids, experts, 4,
          mapped ? std::optional<std::vector<int32_t>>{map} : std::nullopt);
      Buffer<int32_t> sorted(s, reference.sorted.size()),
          blocks(s, reference.experts.size()), count(s, 1);
      both<MoeAlignBlockSize>(
          s,
          [&] {
            sorted.poison();
            blocks.poison();
            count.poison();
          },
          [&] {
            expect(sorted, reference.sorted, "aligned tokens and padding");
            expect(blocks, reference.experts, "aligned expert blocks");
            expect(count, reference.total, "aligned padded count");
            expect(id, ids, "align readonly ids");
          },
          id.view({3, 2}),
          mapped ? std::optional<Tensor>{mapping.view({4})} : std::nullopt,
          int64_t{experts}, int64_t{4}, sorted.view({reference.sorted.size()}),
          blocks.view({reference.experts.size()}), count.view({1}));
    }
  });
  suite.run("moe_fused_gate", [&] {
    constexpr std::size_t N = 2, E = 8, groups = 2, per_group = 4, routed = 2,
                          shared = 1, K = routed + shared;
    const std::vector<float> input{-1, .5f,  2,  -.5f, 1,   -2,   .25f, 3,
                                   2,  -.5f, -1, 1,    .5f, 2.5f, -2,   1.5f};
    const std::vector<float> bias{.02f,  -.04f, .08f, .01f,
                                  -.03f, .06f,  .04f, -.02f};
    const float scale = 1.7f;
    Buffer<float> x(s, input), b(s, bias), weights(s, N * K);
    Buffer<int32_t> ids(s, N * K);
    for (bool apply_scale : {false, true}) {
      std::vector<float> expected(N * K);
      std::vector<int32_t> indices(N * K);
      for (std::size_t row = 0; row < N; ++row) {
        std::vector<double> scores(E), corrected(E);
        std::vector<std::pair<double, std::size_t>> group_scores;
        for (std::size_t e = 0; e < E; ++e) {
          scores[e] = sigmoid(input[row * E + e]);
          corrected[e] = scores[e] + bias[e];
        }
        for (std::size_t group = 0; group < groups; ++group) {
          std::vector<double> values(corrected.begin() + group * per_group,
                                     corrected.begin() +
                                         (group + 1) * per_group);
          std::sort(values.begin(), values.end(), std::greater<double>());
          group_scores.emplace_back(values[0] + values[1], group);
        }
        std::sort(group_scores.begin(), group_scores.end(),
                  [](auto a, auto b) { return a.first > b.first; });
        std::vector<std::size_t> selected;
        for (std::size_t e = group_scores[0].second * per_group;
             e < (group_scores[0].second + 1) * per_group; ++e)
          selected.push_back(e);
        std::sort(selected.begin(), selected.end(), [&](auto a, auto b) {
          return corrected[a] == corrected[b] ? a < b
                                              : corrected[a] > corrected[b];
        });
        const double sum = scores[selected[0]] + scores[selected[1]];
        for (std::size_t j = 0; j < routed; ++j) {
          indices[row * K + j] = static_cast<int32_t>(selected[j]);
          expected[row * K + j] = static_cast<float>(
              scores[selected[j]] / sum * (apply_scale ? scale : 1.f));
        }
        indices[row * K + routed] = E;
        expected[row * K + routed] = apply_scale ? 1.f : 1.f / scale;
      }
      both<MoeFusedGate>(
          s,
          [&] {
            weights.poison();
            ids.poison();
          },
          [&] {
            expect(weights, expected, "moe gate normalized weights");
            expect(ids, indices, "moe gate grouped topk and shared expert");
            expect(x, input, "gate readonly input");
          },
          weights.view({N, K}), ids.view({N, K}), x.view({N, E}), b.view({E}),
          groups, std::size_t{1}, shared, scale, apply_scale);
    }
  });
}

// Host dense expert equation. All generated values are exactly representable
// FP16 dyadics; only intermediate SwiGLU/GEMM output rounding needs tolerance.
std::vector<float>
moe_reference(const std::vector<float> &hidden, const std::vector<int32_t> &ids,
              const std::vector<float> &weights, const std::vector<float> &gate,
              const std::vector<float> &up, const std::vector<float> &down,
              std::size_t N, std::size_t H, std::size_t M, std::size_t K,
              const std::vector<float> &bias1 = {},
              const std::vector<float> &bias2 = {}) {
  std::vector<float> result(N * H);
  for (std::size_t t = 0; t < N; ++t) {
    std::vector<double> sum(H, 0);
    for (std::size_t route = 0; route < K; ++route) {
      const auto expert = static_cast<std::size_t>(ids[t * K + route]);
      std::vector<double> activated(M);
      for (std::size_t m = 0; m < M; ++m) {
        double g = bias1.empty() ? 0 : bias1[expert * 2 * M + m];
        double u = bias1.empty() ? 0 : bias1[expert * 2 * M + M + m];
        for (std::size_t h = 0; h < H; ++h) {
          g += hidden[t * H + h] * gate[(expert * M + m) * H + h];
          u += hidden[t * H + h] * up[(expert * M + m) * H + h];
        }
        activated[m] = silu(g) * u;
      }
      for (std::size_t h = 0; h < H; ++h) {
        double y = bias2.empty() ? 0 : bias2[expert * H + h];
        for (std::size_t m = 0; m < M; ++m)
          y += activated[m] * down[(expert * H + h) * M + m];
        sum[h] += y * weights[t * K + route];
      }
    }
    for (std::size_t h = 0; h < H; ++h)
      result[t * H + h] = static_cast<float>(sum[h]);
  }
  return result;
}

void moe_dense(Suite &suite) {
  auto &s = suite.stream;
  constexpr std::size_t N = 2, H = 8, M = 8, E = 2, K = 2;
  const auto hidden = pattern(N * H, 1), gate = pattern(E * M * H, 2),
             up = pattern(E * M * H, 5), down = pattern(E * H * M, 7);
  const std::vector<int32_t> ids{1, 0, 0, 1};
  const std::vector<float> weights{.25f, .75f, .625f, .375f};
  suite.run("deepseek_moe", [&] {
    Buffer<__half> x(s, hidden), out(s, N * H);
    Buffer<float> route_weights(s, weights);
    Buffer<int32_t> routes(s, ids);
    // A vector<Tensor> points at separately owned expert matrices, as LM does.
    Buffer<__half> g0(s,
                      std::vector<float>(gate.begin(), gate.begin() + M * H)),
        g1(s, std::vector<float>(gate.begin() + M * H, gate.end()));
    Buffer<__half> u0(s, std::vector<float>(up.begin(), up.begin() + M * H)),
        u1(s, std::vector<float>(up.begin() + M * H, up.end()));
    Buffer<__half> d0(s,
                      std::vector<float>(down.begin(), down.begin() + H * M)),
        d1(s, std::vector<float>(down.begin() + H * M, down.end()));
    const auto expected =
        moe_reference(hidden, ids, weights, gate, up, down, N, H, M, K);
    both<DeepseekMoe>(
        s, [&] { out.poison(); },
        [&] {
          expect(out, expected, "deepseek weighted SwiGLU", 2e-3, 3e-3);
          expect(x, hidden, "deepseek readonly input", 0, 0);
          expect(routes, ids, "deepseek readonly routes");
          expect(route_weights, weights, "deepseek readonly route weights");
        },
        out.view({N, H}), x.view({N, H}), routes.view({N, K}),
        route_weights.view({N, K}),
        std::vector<Tensor>{g0.view({M, H}), g1.view({M, H})},
        std::vector<Tensor>{u0.view({M, H}), u1.view({M, H})},
        std::vector<Tensor>{d0.view({H, M}), d1.view({H, M})}, M, E);
  });
  suite.run("moe_fused_dense", [&] {
    std::vector<float> w13(E * 2 * M * H);
    for (std::size_t e = 0; e < E; ++e) {
      std::copy_n(gate.begin() + e * M * H, M * H, w13.begin() + e * 2 * M * H);
      std::copy_n(up.begin() + e * M * H, M * H,
                  w13.begin() + (e * 2 + 1) * M * H);
    }
    const auto b1 = pattern(E * 2 * M, 6, .0625f),
               b2 = pattern(E * H, 4, .0625f);
    const auto alignment = align_reference(ids, E, 4);
    // Alignment input comes from the independent host oracle, not the tested
    // MoeAlign operator: an alignment error cannot cancel a dense error.
    Buffer<__half> x(s, hidden), w(s, w13), d(s, down), bias1(s, b1),
        bias2(s, b2), out(s, N * H);
    Buffer<float> route_weights(s, weights);
    Buffer<int32_t> routes(s, ids), sorted(s, alignment.sorted),
        blocks(s, alignment.experts), total(s, alignment.total);
    for (bool bias : {false, true}) {
      const auto expected = moe_reference(
          hidden, ids, weights, gate, up, down, N, H, M, K,
          bias ? b1 : std::vector<float>{}, bias ? b2 : std::vector<float>{});
      both<MoeFusedDense>(
          s, [&] { out.poison(); },
          [&] {
            expect(out, expected, "fused dense weighted SwiGLU", 2e-3, 3e-3);
            expect(x, hidden, "dense readonly input", 0, 0);
            expect(sorted, alignment.sorted, "dense readonly alignment");
            expect(routes, ids, "dense readonly routes");
          },
          out.view({N, H}), x.view({N, H}), w.view({E, 2 * M, H}),
          d.view({E, H, M}), route_weights.view({N, K}), routes.view({N, K}),
          sorted.view({alignment.sorted.size()}),
          blocks.view({alignment.experts.size()}), total.view({1}),
          std::size_t{4},
          bias ? std::optional<Tensor>{bias1.view({E, 2 * M})} : std::nullopt,
          bias ? std::optional<Tensor>{bias2.view({E, H})} : std::nullopt);
    }
  });
}

void reshape_cache(Suite &suite) {
  suite.run("reshape_and_cache_flash", [&] {
    auto &s = suite.stream;
    constexpr std::size_t tokens = 4, heads = 2, dim = 3, blocks = 3,
                          block_size = 2;
    const auto key = pattern(tokens * heads * dim, 1),
               value = pattern(tokens * heads * dim, 4);
    const auto initial_k = pattern(blocks * block_size * heads * dim, 3, .5f),
               initial_v = pattern(blocks * block_size * heads * dim, 7, .25f);
    const std::vector<int64_t> slots{4, -1, 1, 3};
    auto expected_k = initial_k, expected_v = initial_v;
    for (std::size_t t = 0; t < tokens; ++t)
      if (slots[t] >= 0)
        for (std::size_t i = 0; i < heads * dim; ++i) {
          expected_k[slots[t] * heads * dim + i] = key[t * heads * dim + i];
          expected_v[slots[t] * heads * dim + i] = value[t * heads * dim + i];
        }
    Buffer<float> k(s, key), v(s, value), kc(s, initial_k), vc(s, initial_v);
    Buffer<int64_t> mapping(s, slots);
    // mode=auto never reads scales: match LM's metadata-only nullptr scales.
    const Tensor scale(nullptr, {1}, DataType::kFloat32,
                       Device(Device::Type::kNvidia, 0));
    both<ReshapeAndCacheFlash>(
        s,
        [&] {
          kc.upload(initial_k);
          vc.upload(initial_v);
        },
        [&] {
          expect(kc, expected_k, "reshape key cache and untouched slots", 0, 0);
          expect(vc, expected_v, "reshape value cache and untouched slots", 0,
                 0);
          expect(k, key, "reshape readonly key", 0, 0);
          expect(v, value, "reshape readonly value", 0, 0);
          expect(mapping, slots, "reshape readonly slots");
        },
        k.view({tokens, heads, dim}), v.view({tokens, heads, dim}),
        mapping.view({tokens}), scale, scale, std::string("auto"),
        kc.view({blocks, block_size, heads, dim}),
        vc.view({blocks, block_size, heads, dim}));
  });
}
} // namespace

int main() {
  try {
    int devices = 0;
    cuda_check(cudaGetDeviceCount(&devices), "device count");
    require(devices > 0,
            "No NVIDIA device; this test cannot pass without execution");
    cuda_check(cudaSetDevice(0), "set device");
    cudaDeviceProp property{};
    cuda_check(cudaGetDeviceProperties(&property, 0), "device properties");
    require(property.major >= 8, "SM80 or newer required");
    std::cout << "DEVICE " << property.name << " sm=" << property.major
              << property.minor << '\n';
    std::cout << "SCOPE independent host oracles; CanMake + Call + Make; state "
                 "reset; no timing/full-model qualification\n";
    Suite suite;
    causal_conv(suite);
    delta_case<true>(suite);
    convolution(suite);
    gating_and_scan(suite);
    moe_alignment_and_gate(suite);
    moe_dense(suite);
    delta_case<false>(suite);
    reshape_cache(suite);
    require(suite.passed.size() + suite.failed.size() == 11,
            "state case inventory mismatch");
    std::cout
        << "SUMMARY executed_operators=11 passed_cases=" << suite.passed.size()
        << " failed_cases=" << suite.failed.size()
        << " untested_operators_in_assigned_scope=0 full_sdk_qualified=false\n";
    return suite.failed.empty() ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << "FATAL " << error.what() << '\n';
    return 2;
  }
}

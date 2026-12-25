// Identical public-SDK tests for the fixed original and candidate libraries.
// Oracles below use host equations, never another GPU operator's output.
#include "lm_nvidia_fixture.h"
#include <cstring>
#if __has_include(<infini/ops/contracts/causal_conv1d.h>)
#include <infini/ops/contracts/causal_conv1d.h>
#include <infini/ops/contracts/chunk_gated_delta_rule.h>
#include <infini/ops/contracts/recurrent_gated_delta_rule.h>
#define INFINIOPS_TEST_MODERN_STATE_POOL 1
#endif
#if __has_include(<infini/ops/contracts/reshape_and_cache_flash.h>)
#include <infini/ops/contracts/reshape_and_cache_flash.h>
#define INFINIOPS_TEST_MODERN_KV_WRITE 1
#endif
#if __has_include(<infini/ops/contracts/routed_swiglu_moe.h>)
#include <infini/ops/contracts/routed_swiglu_moe.h>
#define INFINIOPS_TEST_MODERN_DEEPSEEK 1
#endif
#if __has_include(<infini/ops/contracts/fused_gated_delta_net_gating.h>)
#include <infini/ops/contracts/fused_gated_delta_net_gating.h>
#include <infini/ops/contracts/selective_scan.h>
#define INFINIOPS_TEST_MODERN_SEQUENCE_STATE 1
#endif
#if __has_include(<infini/ops/contracts/moe_fused_gate.h>)
#include <infini/ops/contracts/moe_fused_gate.h>
#include <infini/ops/contracts/moe_fused_dense.h>
#define INFINIOPS_TEST_MODERN_MOE_COMPUTE 1
#endif
#if __has_include(<infini/ops/contracts/moe_align_block_size.h>)
#include <infini/ops/contracts/moe_align_block_size.h>
#define INFINIOPS_TEST_MODERN_MOE_ALIGN 1
#endif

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
template <class T> bool same_state_bits(const std::vector<T> &a, const std::vector<T> &b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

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
#ifdef INFINIOPS_TEST_MODERN_STATE_POOL
        using C = contracts::CausalConv1d;
        Context context(input.view({physical_batch, tokens, channels}).device());
        context.stream = s.value;
        const C::Args args{input.view({physical_batch, tokens, channels}), weight.view({channels, 1, 4}),
            state.view({pool, channels, 3}), b.view({channels}), maybe_cu, indices.view({2}), destination,
            out.view({physical_batch, tokens, channels}), separate};
        const auto old_output = out.download(), old_state = state.download();
        const auto old_final = indexed_destination ? std::vector<float>{} : final_state.download();
        state.upload(initial); out.poison(); final_state.poison();
        auto plan = functional::prepare_causal_conv1d_args(context, args);
        require(!plan.capture_safe(), "causal convolution changed original host-replay capability");
        const Device wrong_device(Device::Type::kNvidia, 9999);
        const Context wrong_context(wrong_device);
        const C::Args foreign{
            Tensor(nullptr, {physical_batch, tokens, channels}, DataType::kFloat32, wrong_device),
            Tensor(nullptr, {channels, 1, 4}, DataType::kFloat32, wrong_device),
            Tensor(nullptr, {pool, channels, 3}, DataType::kFloat32, wrong_device),
            Tensor(nullptr, {channels}, DataType::kFloat32, wrong_device),
            packed ? std::optional<Tensor>{Tensor(nullptr, {3}, DataType::kInt64, wrong_device)} : std::nullopt,
            Tensor(nullptr, {2}, DataType::kInt64, wrong_device),
            indexed_destination ? std::optional<Tensor>{Tensor(nullptr, {2}, DataType::kInt64, wrong_device)} : std::nullopt,
            Tensor(nullptr, {physical_batch, tokens, channels}, DataType::kFloat32, wrong_device),
            indexed_destination ? std::nullopt : std::optional<Tensor>{Tensor(nullptr, {2, channels, 3}, DataType::kFloat32, wrong_device)}};
        require(bool(C::validate(wrong_context, foreign, {}, false)) &&
            !sdk::global_registry().can_prepare<C>(wrong_context, foreign, {}),
            "causal support query accepted a different owner without a constructor");
        expect(state, initial, "causal preparation must not change state", 0, 0);
        plan.run(context, args);
        require(same_state_bits(out.download(), old_output) && same_state_bits(state.download(), old_state),
                "modern/legacy causal results differ bitwise");
        if (!indexed_destination) require(same_state_bits(final_state.download(), old_final), "causal separate state differs bitwise");
        // Linearity gives an independent rebind oracle: double history/input,
        // halve weights and add 0.5 bias -> output+0.5, final history*2.
        auto twice = [](std::vector<float> values) { for (auto &x : values) x *= 2; return values; };
        auto half_weight = w; for (auto &value : half_weight) value *= .5f;
        auto new_bias = bias; for (auto &value : new_bias) value += .5f;
        auto rebound_output = expected; for (auto &value : rebound_output) value += .5f;
        const auto rebound_pool = twice(indexed_destination ? final_pool : initial), rebound_final = twice(final);
        Buffer<float> ri(s, twice(x)), rw(s, half_weight), rs(s, twice(initial)), rb(s, new_bias),
            ro(s, x.size()), rf(s, final.size());
        Buffer<int64_t> rid(s, read), rcu(s, cu);
        const auto make_rebound = [&] {
          return C::Args{ri.view({physical_batch, tokens, channels}), rw.view({channels, 1, 4}),
              rs.view({pool, channels, 3}), rb.view({channels}),
              packed ? std::optional<Tensor>{rcu.view({3})} : std::nullopt, rid.view({2}),
              indexed_destination ? std::optional<Tensor>{rid.view({2})} : std::nullopt,
              ro.view({physical_batch, tokens, channels}),
              indexed_destination ? std::nullopt : std::optional<Tensor>{rf.view({2, channels, 3})}};
        };
        const auto rebound = make_rebound();
        plan.run(context, rebound);
        expect(ro, rebound_output, "causal rebind uses new input, weight and bias", 0, 0);
        expect(rs, rebound_pool, "causal rebind uses new state address", 0, 0);
        if (!indexed_destination) expect(rf, rebound_final, "causal rebound final", 0, 0);
        require(same_state_bits(state.download(), old_state), "causal rebind changed old state address");
        auto skipped_output = rebound_output, skipped_final = rebound_final, skipped_pool = twice(initial);
        for (std::size_t i = (packed ? std::size_t(cu[1]) : tokens) * channels; i < skipped_output.size(); ++i)
          skipped_output[i] = -37;
        std::fill(skipped_final.begin() + channels * 3, skipped_final.end(), -37);
        if (indexed_destination)
          std::copy(rebound_final.begin(), rebound_final.begin() + channels * 3,
                    skipped_pool.begin() + std::size_t(read[0]) * channels * 3);
        const auto skip_run = [&] {
          rs.upload(twice(initial)); ro.upload(std::vector<float>(x.size(), -37));
          rf.upload(std::vector<float>(final.size(), -37));
          plan.run(context, rebound);
          expect(ro, skipped_output, "causal invalid device request keeps output", 0, 0);
          expect(rs, skipped_pool, "causal invalid device request keeps pool", 0, 0);
          if (!indexed_destination) expect(rf, skipped_final, "causal invalid device request keeps final history", 0, 0);
        };
        rid.upload(std::vector<int64_t>{read[0], -1}); skip_run();
        if (packed) {
          rid.upload(read); rcu.upload(std::vector<int64_t>{0, cu[1], cu[1] - 1}); skip_run();
        }
        if (!packed && !indexed_destination) {
          // One-token history commit aliases its own source exactly. The two
          // requests use independent identity slots, so there is no pool race.
          const std::vector<float> start(initial.begin(), initial.begin() + 2 * channels * 3);
          auto tail = start;
          std::vector<float> one_output(2 * channels);
          for (std::size_t request = 0; request < 2; ++request)
            for (std::size_t channel = 0; channel < channels; ++channel) {
              const auto off = (request * channels + channel) * 3;
              const auto value = x[request * tokens * channels + channel];
              one_output[request * channels + channel] = bias[channel] +
                  w[channel * 4] * start[off] + w[channel * 4 + 1] * start[off + 1] +
                  w[channel * 4 + 2] * start[off + 2] + w[channel * 4 + 3] * value;
              tail[off] = start[off + 1]; tail[off + 1] = start[off + 2]; tail[off + 2] = value;
            }
          Buffer<float> alias_state(s, start), alias_out(s, 2 * channels);
          const C::Args alias{input.strided({2, 1, channels}, {std::ptrdiff_t(tokens * channels), std::ptrdiff_t(channels), 1}),
              args.weight, alias_state.view({2, channels, 3}), args.bias, {}, {}, {},
              alias_out.view({2, 1, channels}), alias_state.view({2, channels, 3})};
          auto alias_plan = functional::prepare_causal_conv1d_args(context, alias);
          alias_plan.run(context, alias);
          expect(alias_state, tail, "causal exact initial/final alias with short history", 0, 0);
          expect(alias_out, one_output, "causal short history output", 0, 0);
        }
#endif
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
                               std::size_t tokens, bool normalize, std::size_t read_slot = 1) {
  constexpr std::size_t D = 64, Hv = 2;
  DeltaReference result{std::vector<float>(tokens * Hv * D),
                        std::vector<float>(Hv * D * D)};
  for (std::size_t h = 0; h < Hv; ++h) {
    std::vector<double> state(D * D);
    for (std::size_t i = 0; i < state.size(); ++i)
      state[i] = initial[(read_slot * Hv + h) * D * D + i];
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
#ifdef INFINIOPS_TEST_MODERN_STATE_POOL
            using C = std::conditional_t<Chunk, contracts::ChunkGatedDeltaRule, contracts::RecurrentGatedDeltaRule>;
            Context context(qd.view({1, tokens, 1, D}).device());
            context.stream = s.value;
            typename C::Attrs attrs;
            attrs.use_qk_l2norm = normalize;
            if constexpr (Chunk) attrs.chunk_size = 2;
            const auto make_args = [&](const auto &qq, const auto &kk, const auto &vv, const auto &gg,
                                       const auto &bb, const auto &ss, const auto &ii, const auto &oo,
                                       const auto &ff) {
              const std::optional<Tensor> dst = indexed_destination ? std::optional<Tensor>{ii.view({1})} : std::nullopt;
              const std::optional<Tensor> end = indexed_destination ? std::nullopt : std::optional<Tensor>{ff.view({1, Hv, D, D})};
              if constexpr (Chunk)
                return typename C::Args{qq.view({1, tokens, 1, D}), kk.view({1, tokens, 1, D}),
                    vv.view({1, tokens, Hv, D}), gg.view({1, tokens, Hv}), bb.view({1, tokens, Hv}),
                    ss.view({pool, Hv, D, D}), {}, ii.view({1}), dst, oo.view({1, tokens, Hv, D}), end};
              else
                return typename C::Args{qq.view({1, tokens, 1, D}), kk.view({1, tokens, 1, D}),
                    vv.view({1, tokens, Hv, D}), gg.view({1, tokens, Hv}), bb.view({1, tokens, Hv}),
                    ss.view({pool, Hv, D, D}), ii.view({1}), dst, oo.view({1, tokens, Hv, D}), end};
            };
            const auto prepare = [&](const typename C::Args &arguments) {
              if constexpr (Chunk) return functional::prepare_chunk_gated_delta_rule_args(context, arguments, attrs);
              else return functional::prepare_recurrent_gated_delta_rule_args(context, arguments, attrs);
            };
            const auto args = make_args(qd, kd, vd, gd, bd, state, indices, out, final);
            const auto old_output = out.download(), old_pool = state.download();
            const auto old_final = indexed_destination ? std::vector<float>{} : final.download();
            reset();
            auto plan = prepare(args);
            require(!plan.capture_safe(), "gated delta changed original host replay capability");
            const Device wrong_device(Device::Type::kNvidia, 9999);
            const Context wrong_context(wrong_device);
            const auto foreign = [&] {
              const Tensor qq(nullptr, {1, tokens, 1, D}, DataType::kFloat32, wrong_device),
                  kk(nullptr, {1, tokens, 1, D}, DataType::kFloat32, wrong_device),
                  vv(nullptr, {1, tokens, Hv, D}, DataType::kFloat32, wrong_device),
                  gg(nullptr, {1, tokens, Hv}, DataType::kFloat32, wrong_device),
                  bb(nullptr, {1, tokens, Hv}, DataType::kFloat32, wrong_device),
                  ss(nullptr, {pool, Hv, D, D}, DataType::kFloat32, wrong_device),
                  ii(nullptr, {1}, DataType::kInt64, wrong_device),
                  oo(nullptr, {1, tokens, Hv, D}, DataType::kFloat32, wrong_device);
              const auto dst = indexed_destination ? std::optional<Tensor>{ii} : std::nullopt;
              const auto end = indexed_destination ? std::nullopt :
                  std::optional<Tensor>{Tensor(nullptr, {1, Hv, D, D}, DataType::kFloat32, wrong_device)};
              if constexpr (Chunk) return typename C::Args{qq, kk, vv, gg, bb, ss, {}, ii, dst, oo, end};
              else return typename C::Args{qq, kk, vv, gg, bb, ss, ii, dst, oo, end};
            }();
            require(bool(C::validate(wrong_context, foreign, attrs, false)) &&
                !sdk::global_registry().can_prepare<C>(wrong_context, foreign, attrs),
                "delta support query accepted a different owner without a constructor");
            expect(state, initial, "delta prepare must not change state", 0, 0);
            if constexpr (Chunk) {
              bool rejected = false;
              try { plan.run(context, args); } catch (const std::invalid_argument &) { rejected = true; }
              require(rejected, "modern chunk delta accepted missing workspace");
              expect(state, initial, "chunk workspace rejection must not update state", 0, 0);
              for (auto value : out.download()) require(std::isnan(value), "chunk workspace rejection wrote output");
            }
            Storage scratch(plan.workspace_size_in_bytes());
            context.workspace = scratch.data;
            context.workspace_size_in_bytes = scratch.bytes;
            plan.run(context, args);
            verify();
            require(same_state_bits(out.download(), old_output) && same_state_bits(state.download(), old_pool),
                    "modern/legacy gated delta differs bitwise");
            if (!indexed_destination) require(same_state_bits(final.download(), old_final), "delta separate final differs bitwise");
            if (indexed_destination) {
              const auto first = state.download();
              const auto next = delta_reference(q, k, v, gates, betas, first, tokens, normalize);
              auto next_pool = first;
              std::copy(next.final.begin(), next.final.end(), next_pool.begin() + Hv * D * D);
              plan.run(context, args);
              expect(out, next.output, "delta continuing output", 4e-5, 4e-5);
              expect(state, next_pool, "delta continuing pool", 4e-5, 4e-5);
              const auto second_output = out.download(), second_pool = state.download();
              state.upload(first);
              Handle handle;
              handle.set_stream(s.value); handle.set_workspace(scratch.data); handle.set_workspace_size_in_bytes(scratch.bytes);
              if constexpr (Chunk)
                ChunkGatedDeltaRule::Call(handle, configuration<ChunkGatedDeltaRule>(), args.q, args.k, args.v,
                    args.g, args.beta, args.initial_state, args.cu_seqlens, args.initial_state_indices,
                    args.final_state_indices, args.out, args.final_state, normalize, std::size_t{2});
              else
                RecurrentGatedDeltaRule::Call(handle, configuration<RecurrentGatedDeltaRule>(), args.q, args.k, args.v,
                    args.g, args.beta, args.initial_state, args.initial_state_indices,
                    args.final_state_indices, args.out, args.final_state, normalize);
              require(same_state_bits(out.download(), second_output) && same_state_bits(state.download(), second_pool),
                      "modern/legacy continuing state differs bitwise");
            }
            const auto before_rebind = state.download();
            const auto rq = pattern(q.size(), 3, .03125f), rk = pattern(k.size(), 6, .03125f),
                       rv = pattern(v.size(), 9, .125f), start = pattern(initial.size(), 8, .015625f);
            std::vector<float> rg(gates.size()), rbeta(betas.size(), .375f);
            for (std::size_t i = 0; i < rg.size(); ++i) rg[i] = -.0625f * float(i + 1);
            const auto rebound_ref = delta_reference(rq, rk, rv, rg, rbeta, start, tokens, normalize, 0);
            auto rebound_pool = start;
            if (indexed_destination) std::copy(rebound_ref.final.begin(), rebound_ref.final.end(), rebound_pool.begin());
            Buffer<float> rqd(s, rq), rkd(s, rk), rvd(s, rv), rgd(s, rg), rbd(s, rbeta),
                rs(s, start), ro(s, rv.size()), rf(s, Hv * D * D);
            Buffer<int64_t> ri(s, std::vector<int64_t>{0});
            const auto rebound = make_args(rqd, rkd, rvd, rgd, rbd, rs, ri, ro, rf);
            plan.run(context, rebound);
            expect(ro, rebound_ref.output, "delta all-data and read-slot rebind", 4e-5, 4e-5);
            expect(rs, rebound_pool, "delta rebound pool", 4e-5, 4e-5);
            if (!indexed_destination) expect(rf, rebound_ref.final, "delta rebound final", 4e-5, 4e-5);
            require(same_state_bits(state.download(), before_rebind), "delta rebind retained old pool pointer");
            expect(rqd, rq, "delta rebound Q read-only", 0, 0);
            expect(rkd, rk, "delta rebound K read-only", 0, 0);
            expect(rvd, rv, "delta rebound V read-only", 0, 0);
            expect(rgd, rg, "delta rebound gates read-only", 0, 0);
            expect(rbd, rbeta, "delta rebound beta read-only", 0, 0);
            if constexpr (!Chunk) {
              const std::vector<float> untouched_output(rv.size(), -37.f);
              const std::vector<float> untouched_final(Hv * D * D, -37.f);
              const std::vector<float> legacy_zero(rv.size(), 0.f);
              const auto reset_invalid = [&] {
                ro.upload(untouched_output);
                rs.upload(start);
                rf.upload(untouched_final);
              };
              const auto check_state = [&] {
                expect(rs, start, "invalid recurrent slot preserves the state pool", 0, 0);
                expect(rf, untouched_final, "invalid recurrent slot preserves separate state", 0, 0);
              };
              for (const auto invalid : {int64_t{-1}, int64_t{pool}}) {
                ri.upload(std::vector<int64_t>{invalid});
                reset_invalid();
                plan.run(context, rebound);
                expect(ro, untouched_output, "modern invalid recurrent slot preserves output", 0, 0);
                check_state();
                both<RecurrentGatedDeltaRule>(
                    s, reset_invalid, [&] {
                      expect(ro, legacy_zero, "legacy invalid recurrent slot clears output", 0, 0);
                      check_state();
                    },
                    rebound.q, rebound.k, rebound.v, rebound.g, rebound.beta,
                    rebound.initial_state, rebound.initial_state_indices, rebound.final_state_indices,
                    rebound.out, rebound.final_state, normalize);
              }
              ri.upload(std::vector<int64_t>{0});
            }
            rs.upload(start);
            const auto alias_v = make_args(rqd, rkd, rvd, rgd, rbd, rs, ri, rvd, rf);
            plan.run(context, alias_v);
            expect(rvd, rebound_ref.output, "delta exact V/output alias", 4e-5, 4e-5);
            expect(rs, rebound_pool, "delta V alias preserves state transition", 4e-5, 4e-5);
            auto bad_attrs = attrs;
            bad_attrs.use_qk_l2norm = !normalize;
            const auto saved = rs.download();
            bool rejected = false;
            try { plan.run(context, rebound, bad_attrs); } catch (const std::invalid_argument &) { rejected = true; }
            require(rejected && same_state_bits(rs.download(), saved), "delta attribute change was not rejected before writes");
            if (!indexed_destination) {
              const std::vector<float> own(initial.begin() + Hv * D * D, initial.begin() + 2 * Hv * D * D);
              Buffer<float> alias_state(s, own);
              const auto alias = [&] {
                if constexpr (Chunk)
                  return typename C::Args{args.q, args.k, args.v, args.g, args.beta, alias_state.view({1, Hv, D, D}),
                      {}, {}, {}, args.out, alias_state.view({1, Hv, D, D})};
                else
                  return typename C::Args{args.q, args.k, args.v, args.g, args.beta, alias_state.view({1, Hv, D, D}),
                      {}, {}, args.out, alias_state.view({1, Hv, D, D})};
              }();
              auto alias_plan = prepare(alias);
              alias_plan.run(context, alias);
              const auto expected_alias = delta_reference(q, k, v, gates, betas, own, tokens, normalize, 0);
              expect(alias_state, expected_alias.final, "delta exact initial/final alias", 4e-5, 4e-5);
              expect(out, expected_alias.output, "delta state alias output", 4e-5, 4e-5);
            }
#endif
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
#ifdef INFINIOPS_TEST_MODERN_SEQUENCE_STATE
    Context context(ad.view({1, 2, 3}).device());
    context.stream = s.value;
    auto plan = functional::prepare_fused_gated_delta_net_gating(context, al.view({3}),
        ad.view({1, 2, 3}), bd.view({1, 2, 3}), db.view({3}), gout.view({1, 2, 3}),
        bout.view({1, 2, 3}), {beta, threshold});
    require(plan.capture_safe(), "delta gating lost native capture capability");
    const contracts::FusedGatedDeltaNetGating::Args args{al.view({3}), ad.view({1, 2, 3}),
        bd.view({1, 2, 3}), db.view({3}), gout.view({1, 2, 3}), bout.view({1, 2, 3})};
    const auto verify = [&] {
      expect(gout, g, "modern delta gating decay");
      expect(bout, bo, "modern delta gating beta");
      expect(ad, a, "modern delta gating readonly input");
    };
    plan.run(context, args);
    verify();
    gout.poison();
    bout.poison();
    capture_and_replay(s, [&] { plan.run(context, args); }, [&] {
      for (float value : gout.download()) require(std::isnan(value), "capture executed delta gating");
      for (float value : bout.download()) require(std::isnan(value), "capture executed delta beta");
    }, verify);
#endif
  });
  suite.run("mamba_selective_scan", [&] {
    constexpr std::size_t B = 2, T = 3, C = 3, S = 2, pool = 3;
    const auto x = pattern(B * T * C, 1), dt = pattern(B * T * C, 2, .25f),
               gate = pattern(B * T * C, 3, .25f);
    const auto b = pattern(B * T * S, 4), c = pattern(B * T * S, 7),
               a = pattern(C * S, 8, .125f);
    const auto initial = pattern(pool * C * S, 5), d = pattern(C, 2, .25f),
               bias = pattern(C, 3, .125f);
    const auto advance_reference = [&](std::vector<double> &final) {
      std::vector<float> expected(x.size());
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
      return expected;
    };
    std::vector<double> final(initial.begin(), initial.end());
    const auto expected = advance_reference(final);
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
#ifdef INFINIOPS_TEST_MODERN_SEQUENCE_STATE
    Context context(xd.view({B, T, C}).device());
    context.stream = s.value;
    state.upload(initial);
    out.poison();
    auto plan = functional::prepare_selective_scan(context, out.view({B, T, C}),
        xd.view({B, T, C}), dtd.view({B, T, C}), bd.view({B, T, S}), cd.view({B, T, S}),
        ad.view({C, S}), dd.view({C}), gd.view({B, T, C}), biasd.view({C}), state.view({pool, C, S}));
    require(!plan.capture_safe(), "Mamba scan changed original host-replay capability");
    expect(state, initial, "Mamba preparation must not update state");
    const contracts::SelectiveScan::Args args{out.view({B, T, C}), xd.view({B, T, C}),
        dtd.view({B, T, C}), bd.view({B, T, S}), cd.view({B, T, S}), ad.view({C, S}),
        dd.view({C}), gd.view({B, T, C}), biasd.view({C}), state.view({pool, C, S})};
    plan.run(context, args);
    expect(out, expected, "modern Mamba first output");
    expect(state, final, "modern Mamba first state and unused rows");
    auto second_final = final;
    const auto second_output = advance_reference(second_final);
    plan.run(context, args);
    expect(out, second_output, "modern Mamba continuing output");
    expect(state, second_final, "modern Mamba continuing state");
    Buffer<float> rebound_state(s, initial), rebound_output(s, x.size());
    plan.run(context, {rebound_output.view({B, T, C}), args.x, args.dt, args.b, args.c,
        args.a_log, args.d, args.gate, args.dt_bias, rebound_state.view({pool, C, S})});
    expect(rebound_output, expected, "modern Mamba rebound output");
    expect(rebound_state, final, "modern Mamba rebound independent state");
    rebound_state.upload(initial);
    plan.run(context, {args.x, args.x, args.dt, args.b, args.c, args.a_log, args.d,
        args.gate, args.dt_bias, rebound_state.view({pool, C, S})});
    expect(xd, expected, "modern Mamba exact x/output alias");
    expect(rebound_state, final, "modern Mamba aliased output state");
    xd.upload(x);
#endif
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
#ifdef INFINIOPS_TEST_MODERN_MOE_ALIGN
      Context context(id.view({3, 2}).device());
      context.stream = s.value;
      const auto maybe_map = mapped ? std::optional<Tensor>{mapping.view({4})} : std::nullopt;
      auto plan = functional::prepare_moe_align_block_size(context, id.view({3, 2}), maybe_map,
          sorted.view({reference.sorted.size()}), blocks.view({reference.experts.size()}),
          count.view({1}), {int64_t{experts}, 4});
      require(plan.capture_safe(), "modern MoE alignment lost capture capability");
      Buffer<int32_t> rebound_sorted(s, reference.sorted.size()),
          rebound_blocks(s, reference.experts.size()), rebound_count(s, 1);
      const contracts::MoeAlignBlockSize::Args rebound_args{id.view({3, 2}), maybe_map,
          rebound_sorted.view({reference.sorted.size()}), rebound_blocks.view({reference.experts.size()}),
          rebound_count.view({1})};
      const auto check_rebound = [&] {
        expect(rebound_sorted, reference.sorted, "modern aligned tokens and padding");
        expect(rebound_blocks, reference.experts, "modern aligned expert blocks");
        expect(rebound_count, reference.total, "modern aligned padded count");
        expect(id, ids, "modern align readonly ids");
        expect(mapping, map, "modern align readonly expert map");
      };
      plan.run(context, rebound_args);
      check_rebound();
      rebound_sorted.poison();
      rebound_blocks.poison();
      rebound_count.poison();
      s.sync();
      cudaGraph_t graph{};
      cudaGraphExec_t executable{};
      cuda_check(cudaStreamBeginCapture(s.value, cudaStreamCaptureModeThreadLocal), "capture alignment");
      try {
        plan.run(context, rebound_args);
        cuda_check(cudaStreamEndCapture(s.value, &graph), "finish alignment capture");
      } catch (...) {
        cudaGraph_t abandoned{};
        cudaStreamEndCapture(s.value, &abandoned);
        if (abandoned) cudaGraphDestroy(abandoned);
        throw;
      }
      try {
        cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate alignment graph");
        cuda_check(cudaGraphLaunch(executable, s.value), "replay alignment graph");
        check_rebound();
      } catch (...) {
        if (executable) cudaGraphExecDestroy(executable);
        cudaGraphDestroy(graph);
        throw;
      }
      cuda_check(cudaGraphExecDestroy(executable), "destroy alignment executable");
      cuda_check(cudaGraphDestroy(graph), "destroy alignment graph");
#endif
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
#ifdef INFINIOPS_TEST_MODERN_MOE_COMPUTE
      Context context(x.view({N, E}).device());
      context.stream = s.value;
      weights.poison();
      ids.poison();
      auto modern = functional::prepare_moe_fused_gate(context, weights.view({N, K}),
          ids.view({N, K}), x.view({N, E}), b.view({E}),
          {int64_t{groups}, 1, int64_t{shared}, scale, apply_scale});
      require(!modern.capture_safe(), "grouped gate changed its host-replay requirement");
      modern.run(context, {weights.view({N, K}), ids.view({N, K}), x.view({N, E}), b.view({E})});
      expect(weights, expected, "modern grouped gate normalized weights");
      expect(ids, indices, "modern grouped gate expert indices");
      expect(x, input, "modern gate readonly input");
      expect(b, bias, "modern gate readonly bias");
#endif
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
#ifdef INFINIOPS_TEST_MODERN_DEEPSEEK
    Context context(x.view({N, H}).device());
    context.stream = s.value;
    const std::vector<Tensor> gs{g0.view({M, H}), g1.view({M, H})},
        us{u0.view({M, H}), u1.view({M, H})}, ds{d0.view({H, M}), d1.view({H, M})};
    auto plan = functional::prepare_routed_swiglu_moe(context, out.view({N, H}), x.view({N, H}),
        routes.view({N, K}), route_weights.view({N, K}), gs, us, ds);
    require(!plan.capture_safe(), "routed MoE changed its host-replay requirement");
    const contracts::RoutedSwigluMoe::Args args{out.view({N, H}), x.view({N, H}),
        routes.view({N, K}), route_weights.view({N, K}), gs, us, ds};
    out.poison();
    bool rejected = false;
    try { plan.run(context, args); } catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "routed MoE accepted missing workspace");
    for (auto value : out.download()) require(std::isnan(numeric_value(value)), "MoE wrote before workspace rejection");
    Storage workspace(plan.workspace_size_in_bytes() + 256);
    context.workspace = workspace.data;
    context.workspace_size_in_bytes = plan.workspace_size_in_bytes();
    plan.run(context, args);
    expect(out, expected, "modern routed MoE inferred counts", 2e-3, 3e-3);
    auto changed_gate = gate;
    for (std::size_t i = 0; i < M * H; ++i) changed_gate[i] = -changed_gate[i];
    Buffer<__half> changed_g0(s, std::vector<float>(changed_gate.begin(), changed_gate.begin() + M * H)),
        rebound_out(s, N * H);
    const auto changed_reference = moe_reference(hidden, ids, weights, changed_gate, up, down, N, H, M, K);
    plan.run(context, {rebound_out.view({N, H}), args.hidden, args.ids, args.weights,
        {changed_g0.view({M, H}), gs[1]}, us, ds});
    expect(rebound_out, changed_reference, "modern MoE rebinds live expert addresses and data", 2e-3, 3e-3);
    plan.run(context, {args.hidden, args.hidden, args.ids, args.weights, gs, us, ds});
    expect(x, expected, "modern MoE exact hidden/output alias", 2e-3, 3e-3);
    x.upload_floats(hidden);

    // Exercise original algorithm thresholds with independently generated
    // math references. No timing claim is made by this functional matrix.
    for (std::size_t tokens : {std::size_t{33}, std::size_t{2048}, std::size_t{16385}}) {
      const auto large_hidden = pattern(tokens * H, 1);
      std::vector<int32_t> large_ids(tokens * K);
      std::vector<float> large_weights(tokens * K);
      for (std::size_t row = 0; row < tokens; ++row) {
        large_ids[row * K] = 1;
        large_ids[row * K + 1] = 0;
        large_weights[row * K] = .25f;
        large_weights[row * K + 1] = .75f;
      }
      const auto reference = moe_reference(large_hidden, large_ids, large_weights, gate, up, down,
          tokens, H, M, K);
      Buffer<__half> lx(s, large_hidden), ly(s, tokens * H);
      Buffer<int32_t> li(s, large_ids);
      Buffer<float> lw(s, large_weights);
      both<DeepseekMoe>(s, [&] { ly.poison(); }, [&] {
        expect(ly, reference, "legacy routed MoE algorithm-threshold oracle", 2e-3, 3e-3);
      }, ly.view({tokens, H}), lx.view({tokens, H}), li.view({tokens, K}), lw.view({tokens, K}),
          gs, us, ds, M, E);
      const auto legacy_result = ly.download();
      auto modern = functional::prepare_routed_swiglu_moe(context, ly.view({tokens, H}), lx.view({tokens, H}),
          li.view({tokens, K}), lw.view({tokens, K}), gs, us, ds);
      Storage scratch(modern.workspace_size_in_bytes());
      Context execution(context.device);
      execution.stream = s.value;
      execution.workspace = scratch.data;
      execution.workspace_size_in_bytes = scratch.bytes;
      ly.poison();
      modern.run(execution, {ly.view({tokens, H}), lx.view({tokens, H}), li.view({tokens, K}),
          lw.view({tokens, K}), gs, us, ds});
      const auto actual = ly.download();
      require(actual.size() == legacy_result.size() &&
          std::memcmp(actual.data(), legacy_result.data(), actual.size() * sizeof(__half)) == 0,
          "modern routed MoE changed original precision at an algorithm threshold");
      expect(ly, reference, "modern routed MoE algorithm-threshold oracle", 2e-3, 3e-3);
    }
#endif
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
#ifdef INFINIOPS_TEST_MODERN_MOE_COMPUTE
      Context context(x.view({N, H}).device());
      context.stream = s.value;
      const auto maybe_bias1 = bias ? std::optional<Tensor>{bias1.view({E, 2 * M})} : std::nullopt;
      const auto maybe_bias2 = bias ? std::optional<Tensor>{bias2.view({E, H})} : std::nullopt;
      auto modern = functional::prepare_moe_fused_dense(context, out.view({N, H}), x.view({N, H}),
          w.view({E, 2 * M, H}), d.view({E, H, M}), route_weights.view({N, K}), routes.view({N, K}),
          sorted.view({alignment.sorted.size()}), blocks.view({alignment.experts.size()}),
          total.view({1}), maybe_bias1, maybe_bias2, {4});
      require(!modern.capture_safe(), "fused dense changed its host-replay requirement");
      const contracts::MoeFusedDense::Args args{out.view({N, H}), x.view({N, H}),
          w.view({E, 2 * M, H}), d.view({E, H, M}), route_weights.view({N, K}), routes.view({N, K}),
          sorted.view({alignment.sorted.size()}), blocks.view({alignment.experts.size()}),
          total.view({1}), maybe_bias1, maybe_bias2};
      out.poison();
      bool rejected = false;
      try { modern.run(context, args); }
      catch (const std::invalid_argument &) { rejected = true; }
      require(rejected, "modern fused dense accepted missing workspace");
      for (auto value : out.download())
        require(std::isnan(numeric_value(value)), "fused dense wrote before rejecting workspace");
      Storage workspace(modern.workspace_size_in_bytes());
      context.workspace = workspace.data;
      context.workspace_size_in_bytes = workspace.bytes;
      modern.run(context, args);
      expect(out, expected, "modern fused dense weighted SwiGLU", 2e-3, 3e-3);
      expect(x, hidden, "modern dense readonly input", 0, 0);
      // This alias is explicitly part of the modern contract.
      modern.run(context, {x.view({N, H}), x.view({N, H}), args.w13, args.w2,
          args.weights, args.ids, args.sorted, args.experts, args.total, maybe_bias1, maybe_bias2});
      expect(x, expected, "modern dense exact hidden/output alias", 2e-3, 3e-3);
      x.upload_floats(hidden);
#endif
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
#ifdef INFINIOPS_TEST_MODERN_KV_WRITE
    Context context(k.view({tokens, heads, dim}).device());
    context.stream = s.value;
    const contracts::ReshapeAndCacheFlash::Args args{
        k.view({tokens, heads, dim}), v.view({tokens, heads, dim}), mapping.view({tokens}),
        kc.view({blocks, block_size, heads, dim}), vc.view({blocks, block_size, heads, dim})};
    kc.upload(initial_k);
    vc.upload(initial_v);
    auto plan = functional::prepare_reshape_and_cache_flash(context, args.key, args.value,
        args.slot_mapping, args.key_cache, args.value_cache);
    require(plan.capture_safe(), "KV write changed the original capture-safe capability");
    expect(kc, initial_k, "modern KV preparation preserves key cache", 0, 0);
    expect(vc, initial_v, "modern KV preparation preserves value cache", 0, 0);
    capture_and_replay(s, [&] { plan.run(context, args); }, [&] {
      expect(kc, initial_k, "modern KV capture must not execute key writes", 0, 0);
      expect(vc, initial_v, "modern KV capture must not execute value writes", 0, 0);
    }, [&] {
      expect(kc, expected_k, "modern graph KV key cache and untouched slots", 0, 0);
      expect(vc, expected_v, "modern graph KV value cache and untouched slots", 0, 0);
    });
    // Prepared metadata must not retain addresses or the contents of slots.
    const std::vector<int64_t> new_slots{0, 5, -2, 2};
    const auto new_key = pattern(key.size(), 6, .25f),
               new_value = pattern(value.size(), 2, .5f);
    Buffer<float> rk(s, new_key), rv(s, new_value), rkc(s, initial_k), rvc(s, initial_v);
    Buffer<int64_t> rm(s, new_slots);
    auto rebound_k = initial_k, rebound_v = initial_v;
    for (std::size_t t = 0; t < tokens; ++t)
      if (new_slots[t] >= 0)
        for (std::size_t i = 0; i < heads * dim; ++i) {
          rebound_k[new_slots[t] * heads * dim + i] = new_key[t * heads * dim + i];
          rebound_v[new_slots[t] * heads * dim + i] = new_value[t * heads * dim + i];
        }
    plan.run(context, {rk.view({tokens, heads, dim}), rv.view({tokens, heads, dim}),
        rm.view({tokens}), rkc.view({blocks, block_size, heads, dim}),
        rvc.view({blocks, block_size, heads, dim})});
    expect(rkc, rebound_k, "modern KV live pointer and slot-data rebind", 0, 0);
    expect(rvc, rebound_v, "modern KV rebound value cache", 0, 0);
    expect(kc, expected_k, "modern KV rebound must not reuse old cache address", 0, 0);
    bool rejected = false;
    try {
      plan.run(context, {args.key, args.value, args.slot_mapping, args.key_cache, args.key_cache});
    } catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "modern KV overlapping caches were not rejected");
    expect(kc, expected_k, "modern KV rejection occurs before writes", 0, 0);
#endif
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

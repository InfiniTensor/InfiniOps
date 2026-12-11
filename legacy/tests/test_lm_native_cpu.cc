// The same public-API program can be compiled against the frozen old SDK.
// Numerical references are independent of the imported provider classes.
#include <infini/ops.h>
#if __has_include(<infini/ops/functional.h>)
#include <infini/ops/functional.h>
#define INFINIOPS_TEST_FUNCTIONAL 1
#endif
#if __has_include(<infini/ops/compat/generated_dispatch.h>)
#include <infini/ops/compat/generated_dispatch.h>
#define INFINIOPS_TEST_GENERATED_DISPATCH 1
#endif
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>
#if __has_include(<infini/ops/testing/tensor_case_values.h>)
#include <infini/ops/testing/tensor_case_values.h>
#define INFINIOPS_TEST_COMPACT_DATA 1
#endif

using namespace infini::ops;
namespace {
const Device cpu{Device::Type::kCpu};
Tensor view(void *data, Tensor::Shape shape,
            DataType dtype = DataType::kFloat32) {
  return Tensor(data, std::move(shape), dtype, cpu);
}
template <class T>
void equal(const std::vector<T> &actual, std::initializer_list<double> expected,
           const char *name) {
  if (actual.size() != expected.size())
    throw std::runtime_error(name);
  std::size_t i = 0;
  for (double value : expected) {
    if (!std::isfinite(double(actual[i])) ||
        std::abs(double(actual[i++]) - value) > 2e-5)
      throw std::runtime_error(std::string(name) + " numerical mismatch");
  }
  std::cout << "PASS " << name << '\n';
}
template <class Key> Config config() {
  return Key::DefaultConfig(Device::Type::kCpu);
}
} // namespace

int main() {
  try {
#if __has_include(<infini/ops/contracts/gelu.h>)
    using GeluArguments = decltype(compat::GeluCanonicalMapping::arguments(
        std::declval<const contracts::Gelu::Args&>(),
        std::declval<const contracts::Gelu::Attrs&>()));
    static_assert(std::is_same_v<std::tuple_element_t<1, GeluArguments>, std::string>,
                  "converted mode must be owned by the adaptation tuple");
    static_assert(std::is_same_v<std::tuple_element_t<0, GeluArguments>, const Tensor&>,
                  "input Tensor metadata remains borrowed");
#endif
    Handle handle;
    std::vector<float> a{1, 2, 3, 4}, b{5, 6, 7, 8}, out(4, -99);
    auto x = view(a.data(), {2, 2}), y = view(b.data(), {2, 2});
    auto z = view(out.data(), {2, 2});
#ifdef INFINIOPS_TEST_COMPACT_DATA
    if (testing::integer_values(3, std::numeric_limits<int64_t>::min(), {{2, std::numeric_limits<int64_t>::max()}}) !=
        std::vector<int64_t>{std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()})
      throw std::runtime_error("compact integer fixture did not preserve bits");
    if (testing::filled_values(4, 0, {{1, 2}, {3, -1}}) != std::vector<float>{0, 2, 0, -1})
      throw std::runtime_error("compact test data expansion mismatch");
    for (bool duplicate : {false, true}) {
      bool rejected = false;
      try { testing::filled_values(4, 0, {{1, 2}, {duplicate ? 1u : 4u, 3}}); }
      catch (const std::invalid_argument &) { rejected = true; }
      if (!rejected) throw std::runtime_error("invalid compact test data was accepted");
    }
#endif
#if __has_include(<infini/ops/contracts/top_k_top_p_sampling_from_logits.h>)
    {
      using C = contracts::TopKTopPSamplingFromLogits;
      const Device device(Device::Type::kNvidia, 0);
      const Context ctx(device);
      const Tensor logits(nullptr, {2, 8}, DataType::kFloat32, device);
      const Tensor out(nullptr, {2}, DataType::kInt32, device);
      const Tensor k(nullptr, {2}, DataType::kInt64, cpu, {2});
      const Tensor p(nullptr, {2}, DataType::kFloat64, cpu);
      const Tensor host_indices(nullptr, {2}, DataType::kInt32, cpu);
      const Tensor device_indices(nullptr, {2}, DataType::kInt32, device);
      const C::Args first{logits, k, p, out, host_indices, -5, 7};
      const C::Args next{logits, k, p, out, host_indices, {}, 9};
      if (!C::validate(ctx, first, {}, false) || !C::validate(ctx, next, {}, false) ||
          C::validate(ctx, first, {}, true) ||
          !C::matches_metadata(next, C::metadata(first)) ||
          C::matches_metadata({logits, k, p, out, device_indices}, C::metadata(first)) ||
          C::validate(ctx, {logits, k, p, out, {}, {}, -1}, {}, false) ||
          C::validate(ctx, {logits, device_indices, p, out, {}}, {}, false))
        throw std::runtime_error("sampling host placement, metadata or invocation validation failed");
      const C::Attrs attrs{true, false};
      const auto raw = compat::TopKTopPSamplingFromLogitsCanonicalMapping::arguments(first, attrs);
      if (std::get<4>(raw) != "top_k_first" || std::get<5>(raw) || std::get<6>(raw) ||
          std::get<7>(raw) != -5 || std::get<8>(raw) != 7)
        throw std::runtime_error("sampling RNG/filter legacy projection differs");
    }
#endif
#if __has_include(<infini/ops/contracts/convolution.h>)
    {
      using C = contracts::Convolution;
      float input[12]{}, weight[4]{}, result[8]{};
      const C::Args args{view(input, {1, 1, 3, 4}), view(weight, {1, 1, 2, 2}), {}, view(result, {1, 1, 4, 2})};
      const C::Attrs options{{1, 2}, {1, 0}, {1, 1}, 1};
      const Context context(cpu);
      if (!C::validate(context, args, options, true) || C::validate(context, args, {}, true) ||
          C::validate(context, args, {{1, 2}, {1, 0}, {1, 1}, 0}, true) ||
          sdk::global_registry().can_prepare<C>(context, args, options))
        throw std::runtime_error("convolution axis/group or public/private device contract failed");
      const auto raw = compat::ConvolutionCanonicalMapping::arguments(args, options);
      static_assert(std::is_same_v<std::tuple_element_t<6, std::decay_t<decltype(raw)>>, bool>);
      static_assert(std::is_same_v<std::tuple_element_t<7, std::decay_t<decltype(raw)>>, std::vector<int64_t>>);
      if (std::get<6>(raw) || std::get<7>(raw) != std::vector<int64_t>{0, 0})
        throw std::runtime_error("convolution non-transposed projection differs");
      const C::Args overflow{view(nullptr, {0, 0, 1, 1}), view(nullptr, {0, 0, std::size_t(1) << 32, std::size_t(1) << 32}),
          {}, view(nullptr, {0, 0, 2, 2})};
      if (C::validate(context, overflow, {{1, 1}, {int64_t(1) << 31, int64_t(1) << 31}, {1, 1}, 1}, false))
        throw std::runtime_error("convolution empty-channel kernel metadata overflow was accepted");
    }
    {
      using P = contracts::PadConstant;
      float input[6]{}, result[24]{};
      const P::Args args{view(input, {2, 3}), view(result, {4, 6})};
      const P::Attrs attrs{{1, 2, 1, 1}, -0.0};
      const Context context(cpu);
      const P::Args alias{args.input, args.input};
      if (!P::validate(context, args, attrs, true) || !P::validate(context, alias, {{0, 0}, 0}, true) ||
          P::validate(context, args, {{-1, 4, 1, 1}, 0}, true) ||
          P::Attrs{{1, 2, 1, 1}, 0.0} == attrs || sdk::global_registry().can_prepare<P>(context, args, attrs))
        throw std::runtime_error("constant padding geometry, exact alias or signed fill contract failed");
      const auto raw = compat::PadToPadConstantCanonicalMapping::arguments(args, attrs);
      static_assert(std::is_same_v<std::tuple_element_t<2, std::decay_t<decltype(raw)>>, std::string>);
      static_assert(std::is_same_v<std::tuple_element_t<3, std::decay_t<decltype(raw)>>, std::optional<double>>);
      if (std::get<2>(raw) != "constant" || !std::signbit(std::get<3>(raw).value()))
        throw std::runtime_error("constant padding mode/fill projection differs");
    }
    {
      using R = contracts::ResizeBilinear2d;
      float input[6]{}, result[15]{};
      const R::Args args{view(input, {1, 1, 2, 3}), view(result, {1, 1, 3, 5})};
      const R::Attrs options{};
      const Context context(cpu);
      if (!R::validate(context, args, {}, true) || R::validate(context, args, {false, 0.0, {}}, true) ||
          R::validate(context, {args.input, args.input}, {}, true) || sdk::global_registry().can_prepare<R>(context, args, {}))
        throw std::runtime_error("bilinear coordinate, overlap or public/private device contract failed");
      const auto raw = compat::UpsampleBilinear2dToResizeBilinear2dCanonicalMapping::arguments(args, options);
      static_assert(std::is_same_v<std::tuple_element_t<1, std::decay_t<decltype(raw)>>, std::vector<int64_t>>);
      if (std::get<1>(raw) != std::vector<int64_t>{3, 5})
        throw std::runtime_error("bilinear inferred output size differs");
    }
#endif
#if __has_include(<infini/ops/contracts/w4_marlin_gemm.h>)
    {
      using P = contracts::W4MarlinParameters;
      using R = contracts::W4MarlinRepack;
      using G = contracts::W4MarlinGemm;
      alignas(16) uint16_t scales[4 * 64]{}, prepared[4 * 64]{}, a16[128]{}, out16[64]{};
      alignas(16) int32_t packed[128 * 64 / 8]{}, source[128 * 64 / 8]{}, indices[128]{};
      const auto half = [&](void *p, Tensor::Shape shape) { return view(p, shape, DataType::kFloat16); };
      const auto i32 = [&](void *p, Tensor::Shape shape) { return view(p, shape, DataType::kInt32); };
      const Context ctx(cpu);
      const P::Args p{half(scales, {4, 64}), half(prepared, {4, 64}), {}, {}};
      const P::Attrs pa{1, 128, 32};
      if (!P::validate(ctx, p, pa, true) || P::validate(ctx, p, {0, 128, 32}, true) ||
          P::validate(ctx, p, {1, 0, 32}, true) || sdk::global_registry().can_prepare<P>(ctx, p, pa))
        throw std::runtime_error("W4 parameter optional-zero or pure metadata contract failed");
      const auto projection = compat::W4MarlinParametersCanonicalMapping::arguments(p, pa);
      static_assert(std::is_same_v<std::tuple_element_t<1, std::decay_t<decltype(projection)>>, Tensor>, "empty zero view must be owned");
      if (std::get<1>(projection).numel() || std::get<1>(projection).shape() != Tensor::Shape{0} ||
          std::get<1>(projection).dtype() != DataType::kInt32 || std::get<1>(projection).device() != cpu ||
          std::get<4>(projection) != 64)
        throw std::runtime_error("W4 legacy empty zero projection differs");
      const R::Args r{i32(source, {16, 64}), i32(packed, {8, 128}), {}};
      const R::Args wrong_perm{r.qweight, r.out, i32(indices, {127})};
      if (!R::validate(ctx, r, {1}, true) || R::validate(ctx, wrong_perm, {1}, true))
        throw std::runtime_error("W4 repack inferred dimensions or permutation contract failed");
      const G::Args g{half(a16, {1, 128}), r.out, half(prepared, {4, 64}), half(out16, {1, 64}), {}, {}, {}, {}};
      const G::Attrs ga{1, 32, true, 1};
      const G::Args mixed{g.a, g.packed_weight, g.scales, g.out, {}, i32(indices, {128}), {}, {}};
      const G::Args empty_bias{g.a, g.packed_weight, g.scales, g.out, {}, {}, {}, half(nullptr, {0})};
      const G::Args alias{g.a, g.packed_weight, g.scales, half(a16, {1, 64}), {}, {}, {}, {}};
      if (!G::validate(ctx, g, ga, true) || G::validate(ctx, mixed, ga, true) ||
          G::validate(ctx, empty_bias, ga, true) || G::validate(ctx, alias, ga, true) ||
          sdk::global_registry().can_prepare<G>(ctx, g, ga))
        throw std::runtime_error("W4 GEMM optional pairing, alias or public/provider boundary failed");
      const auto gp = compat::W4MarlinGemmCanonicalMapping::arguments(g, ga);
      static_assert(std::is_same_v<std::tuple_element_t<6, std::decay_t<decltype(gp)>>, Tensor>, "bias placeholder must be owned");
      if (std::get<6>(gp).numel() || std::get<6>(gp).dtype() != DataType::kFloat16)
        throw std::runtime_error("W4 absent bias dtype projection failed");
    }
#endif
#if __has_include(<infini/ops/contracts/causal_conv1d.h>)
    {
      using C = contracts::CausalConv1d;
      float input[8]{}, weight[8]{}, pool[18]{}, result[8]{}, final[12]{};
      int64_t slots[2]{1, 0};
      const C::Args args{view(input, {2, 2, 2}), view(weight, {2, 1, 4}), view(pool, {3, 2, 3}),
          {}, {}, view(slots, {2}, DataType::kInt64), {}, view(result, {2, 2, 2}), view(final, {2, 2, 3})};
      const Context context(cpu);
      const auto valid = [&](const C::Args &a) { return bool(C::validate(context, a, {}, true)); };
      const C::Args indexed{args.input, args.weight, args.conv_state, {}, {}, args.initial_state_indices,
          args.initial_state_indices, args.out, {}};
      const C::Args alias{args.input, args.weight, args.conv_state, {}, {}, args.initial_state_indices,
          {}, args.input, args.final_conv_state};
      const C::Args both_modes{args.input, args.weight, args.conv_state, {}, {}, args.initial_state_indices,
          args.initial_state_indices, args.out, args.final_conv_state};
      const C::Args exact_final{args.input, args.weight, view(pool, {2, 2, 3}), {}, {}, {}, {},
          args.out, view(pool, {2, 2, 3})};
      const C::Args width_one{args.input, view(weight, {2, 1, 1}), view(nullptr, {3, 2, 0}), {}, {}, {}, {},
          args.out, view(nullptr, {2, 2, 0})};
      if (!valid(args) || !valid(indexed) || !valid(exact_final) || !valid(width_one) ||
          valid(alias) || valid(both_modes) || sdk::global_registry().can_prepare<C>(context, args, {}))
        throw std::runtime_error("causal state-pool destination, general width or alias contract failed");
    }
#endif
#if __has_include(<infini/ops/contracts/chunk_gated_delta_rule.h>)
    {
      using C = contracts::ChunkGatedDeltaRule;
      using R = contracts::RecurrentGatedDeltaRule;
      float q[4]{}, k[4]{}, v[12]{}, gates[4]{}, beta[4]{}, pool[36]{}, result[12]{}, final[12]{};
      const C::Args args{view(q, {1, 2, 1, 2}), view(k, {1, 2, 1, 2}), view(v, {1, 2, 2, 3}),
          view(gates, {1, 2, 2}), view(beta, {1, 2, 2}), view(pool, {3, 2, 3, 2}), {}, {}, {},
          view(result, {1, 2, 2, 3}), view(final, {1, 2, 3, 2})};
      const C::Attrs attrs{true, 2};
      const Context context(cpu);
      const auto valid = [&](const C::Args &a, C::Attrs at) { return bool(C::validate(context, a, at, true)); };
      const C::Args alias_v{args.q, args.k, args.v, args.g, args.beta, args.initial_state, {}, {}, {},
          args.v, args.final_state};
      const C::Args alias_q{args.q, args.k, args.v, args.g, args.beta, args.initial_state, {}, {}, {},
          view(q, {1, 2, 2, 3}), args.final_state};
      const C::Args transposed_final{args.q, args.k, args.v, args.g, args.beta, args.initial_state, {}, {}, {},
          args.out, view(final, {1, 2, 2, 3})};
      const auto native = compat::ChunkGatedDeltaRuleCanonicalMapping::arguments(args, attrs);
      static_assert(std::is_same_v<std::tuple_element_t<12, std::remove_cv_t<decltype(native)>>, size_t>);
      const R::Args recurrent{args.q, args.k, args.v, args.g, args.beta, args.initial_state, {}, {}, args.out, args.final_state};
      if (!valid(args, attrs) || !valid(alias_v, attrs) || valid(alias_q, attrs) ||
          valid(transposed_final, attrs) || valid(args, {false, 0}) || valid(args, {false, -1}) ||
          !R::validate(context, recurrent, {true}, true) || std::get<12>(native) != 2 ||
          sdk::global_registry().can_prepare<C>(context, args, attrs) ||
          sdk::global_registry().can_prepare<R>(context, recurrent, {}))
        throw std::runtime_error("gated delta state layout, grouped dimensions, chunk ownership or alias contract failed");
    }
#endif
#if __has_include(<infini/ops/contracts/attention_with_kv_cache.h>)
    {
      using C = contracts::FlashAttnWithKvcache;
      float q[128]{}, kc[256]{}, vc[256]{}, result[128]{}, k[64]{}, v[64]{}, lse[4]{},
          cosine[128]{}, sine[128]{};
      int32_t lengths[2]{2, 3}, blocks[2]{0, 1}, rows[2]{0, 1};
      const C::Args args{view(q, {2, 1, 2, 32}), view(kc, {2, 4, 1, 32}),
          view(vc, {2, 4, 1, 32}), view(result, {2, 1, 2, 32}), view(lengths, {2}, DataType::kInt32)};
      const C::Attrs attrs{3};
      const Context context(cpu);
      const auto valid = [&](const C::Args &a, const C::Attrs &at) {
        return static_cast<bool>(C::validate(context, a, at, true));
      };
      const C::Args implicit{args.q, args.k_cache, args.v_cache, args.out};
      const C::Args shared_read{args.q, args.k_cache, args.k_cache, args.out, args.cache_seqlens};
      const C::Args append{args.q, args.k_cache, args.v_cache, args.out, args.cache_seqlens, {},
          view(k, {2, 1, 1, 32}), view(v, {2, 1, 1, 32})};
      const C::Args append_alias{args.q, args.k_cache, args.k_cache, args.out, args.cache_seqlens, {},
          append.k, append.v};
      const C::Args rotated{args.q, args.k_cache, args.v_cache, args.out, args.cache_seqlens, {},
          append.k, append.v, view(cosine, {8, 16}), view(sine, {8, 16})};
      const C::Args empty_rotary{args.q, args.k_cache, args.v_cache, args.out, args.cache_seqlens, {},
          append.k, append.v, view(nullptr, {0, 16}), view(nullptr, {0, 16})};
      const C::Args alias{args.q, args.k_cache, args.v_cache, args.q, args.cache_seqlens};
      const C::Args lse_alias{args.q, args.k_cache, args.v_cache, args.out, args.cache_seqlens,
          {}, {}, {}, {}, {}, {}, {}, {}, view(result, {2, 2, 1})};
      const C::Args auxiliary{args.q, args.k_cache, args.v_cache, args.out, args.cache_seqlens,
          {}, {}, {}, {}, {}, {}, {}, {}, view(lse, {2, 2, 1})};
      const C::Args paged{args.q, args.k_cache, args.v_cache, args.out, args.cache_seqlens,
          view(blocks, {2, 1}, DataType::kInt32)};
      const C::Args ambiguous{args.q, args.k_cache, args.v_cache, args.out, args.cache_seqlens,
          paged.block_table, {}, {}, {}, {}, view(rows, {2}, DataType::kInt32)};
      const auto native = compat::FlashAttnWithKvcacheCanonicalMapping::arguments(auxiliary, attrs);
      static_assert(std::is_same_v<std::tuple_element_t<18, std::remove_cv_t<decltype(native)>>, bool>);
      if (!valid(args, attrs) || !valid(implicit, {}) || valid(implicit, attrs) ||
          !valid(implicit, {4}) || !valid(shared_read, attrs) || !valid(append, {4}) ||
          !valid(rotated, {4}) || valid(empty_rotary, {4}) ||
          valid(append_alias, {4}) || valid(alias, attrs) || valid(lse_alias, attrs) ||
          !valid(auxiliary, attrs) || !valid(paged, attrs) || valid(ambiguous, attrs) ||
          valid(args, {-1}) || valid(args, {5}) || !std::get<18>(native) ||
          compat::FlashAttnWithKvcacheCanonicalMapping::config(attrs).logical_kv_upper_bound() != 3 ||
          sdk::global_registry().can_prepare<C>(context, args, attrs))
        throw std::runtime_error("KV attention bound, append, read-only alias, optional projection or device qualification failed");
    }
#endif
#if __has_include(<infini/ops/contracts/flash_attn_varlen_func.h>)
    {
      using C = contracts::FlashAttnVarlenFunc;
      float q[192]{}, k[160]{}, v[160]{}, result[192]{}, lse[6]{}, slopes[2]{};
      int32_t cuq[3]{0, 2, 3}, cuk[3]{0, 3, 5};
      const C::Args args{view(q, {3, 2, 32}), view(k, {5, 1, 32}), view(v, {5, 1, 32}),
          view(cuq, {3}, DataType::kInt32), view(cuk, {3}, DataType::kInt32),
          view(result, {3, 2, 32}), {}, {}, {}};
      const C::Attrs attrs{2, 3, 0.5, true, {1, 0}};
      const Context context(cpu);
      const auto valid = [&](const C::Args &a, const C::Attrs &at) {
        return static_cast<bool>(C::validate(context, a, at, true));
      };
      const C::Args auxiliary{args.q, args.k, args.v, args.cu_seqlens_q, args.cu_seqlens_k,
          args.out, view(slopes, {2}), {}, view(lse, {2, 3})};
      const auto native = compat::FlashAttnVarlenFuncCanonicalMapping::arguments(auxiliary, attrs);
      using Native = std::remove_cv_t<decltype(native)>;
      static_assert(std::is_same_v<std::tuple_element_t<9, Native>, double>);
      static_assert(std::is_same_v<std::tuple_element_t<14, Native>, bool>);
      static_assert(std::is_same_v<std::tuple_element_t<18, Native>, std::optional<Tensor>>);
      const C::Args alias{args.q, args.k, args.v, args.cu_seqlens_q, args.cu_seqlens_k,
          args.q, {}, {}, {}};
      const C::Args bad_lse{args.q, args.k, args.v, args.cu_seqlens_q, args.cu_seqlens_k,
          args.out, {}, {}, view(result, {2, 3})};
      const C::Args bad_group{args.q, view(k, {5, 3, 32}), view(v, {5, 3, 32}),
          args.cu_seqlens_q, args.cu_seqlens_k, args.out, {}, {}, {}};
      const C::Args bad_lengths{args.q, args.k, args.v, args.cu_seqlens_q,
          view(cuk, {3}), args.out, {}, {}, {}};
      if (!valid(args, attrs) || !valid(auxiliary, attrs) || valid(alias, attrs) ||
          valid(bad_lse, attrs) || valid(bad_group, attrs) || valid(bad_lengths, attrs) ||
          valid(args, {}) || valid(args, {2, 3, std::numeric_limits<double>::infinity(), false, {-1, -1}}) ||
          valid(args, {2, 3, {}, false, {-2, 0}}) || valid(args, {2, 6, {}, false, {-1, -1}}) ||
          std::get<9>(native) != 0 || std::get<13>(native) != 0 || std::get<14>(native) ||
          !std::get<15>(native) || !std::get<18>(native) || std::get<18>(native)->data() ||
          std::get<18>(native)->shape() != Tensor::Shape{0} ||
          std::get<18>(native)->device() != cpu ||
          sdk::global_registry().can_prepare<C>(context, args, attrs))
        throw std::runtime_error("varlen attention grouped heads, metadata, inference projection or alias validation failed");
    }
#endif
#if __has_include(<infini/ops/contracts/reshape_and_cache_flash.h>)
    {
      using C = contracts::ReshapeAndCacheFlash;
      static_assert(std::is_empty_v<C::Attrs>, "auto-mode placeholders leaked into the public contract");
      float key[24]{}, value[24]{}, kc[36]{}, vc[36]{};
      int64_t slots[4]{4, -1, 1, 3};
      const C::Args args{view(key, {4, 2, 3}), view(value, {4, 2, 3}),
          view(slots, {4}, DataType::kInt64), view(kc, {3, 2, 2, 3}), view(vc, {3, 2, 2, 3})};
      const Context context(cpu);
      const auto valid = [&](const C::Args &a, bool storage = true) {
        return static_cast<bool>(C::validate(context, a, {}, storage));
      };
      const auto native = compat::ReshapeAndCacheFlashCanonicalMapping::arguments(args, {});
      using Native = std::remove_cv_t<decltype(native)>;
      static_assert(std::is_same_v<std::tuple_element_t<3, Native>, Tensor>);
      static_assert(std::is_same_v<std::tuple_element_t<4, Native>, Tensor>);
      static_assert(std::is_same_v<std::tuple_element_t<5, Native>, std::string>);
      if (!valid(args) || std::get<3>(native).data() ||
          std::get<3>(native).shape() != Tensor::Shape{1} ||
          std::get<3>(native).dtype() != DataType::kFloat32 ||
          std::get<3>(native).device() != cpu || std::get<5>(native) != "auto" ||
          !valid({args.key, args.value, view(nullptr, {0}, DataType::kInt64), args.key_cache, args.value_cache}) ||
          !valid({view(nullptr, {4, 2, 3}), view(nullptr, {4, 2, 3}),
              view(nullptr, {4}, DataType::kInt64), view(nullptr, {3, 2, 2, 3}),
              view(nullptr, {3, 2, 2, 3})}, false) ||
          valid({args.key, args.value, view(slots, {5}, DataType::kInt64), args.key_cache, args.value_cache}) ||
          valid({args.key, args.value, args.slot_mapping, args.key_cache, args.key_cache}) ||
          valid({args.key, args.value, args.slot_mapping, view(key, {3, 2, 2, 3}), args.value_cache}) ||
          valid({args.key, args.value, args.slot_mapping,
              Tensor(kc, {3, 2, 2, 3}, DataType::kFloat32, cpu, {0, 6, 3, 1}), args.value_cache}) ||
          sdk::global_registry().can_prepare<C>(context, args, {}))
        throw std::runtime_error("KV write metadata ownership, storage, alias or device qualification failed");
    }
#endif
#if __has_include(<infini/ops/contracts/deepseek_moe.h>)
    {
      using C = contracts::DeepseekMoe;
      static_assert(std::is_empty_v<C::Attrs>, "redundant expert counts leaked into modern attributes");
      uint16_t hidden[32]{}, output[16]{}, matrices[64]{};
      int32_t ids[4]{};
      float weights[4]{};
      const auto matrix = view(matrices, {8, 8}, DataType::kFloat16);
      const C::Args args{view(output, {2, 8}, DataType::kFloat16),
          view(hidden, {2, 8}, DataType::kFloat16), view(ids, {2, 2}, DataType::kInt32),
          view(weights, {2, 2}), {matrix, matrix}, {matrix, matrix}, {matrix, matrix}};
      const Context context(cpu);
      const auto valid = [&](const C::Args &a) { return static_cast<bool>(C::validate(context, a, {}, true)); };
      const auto native = compat::DeepseekMoeCanonicalMapping::arguments(args, {});
      static_assert(std::is_same_v<std::tuple_element_t<7, std::remove_cv_t<decltype(native)>>, std::size_t>);
      if (std::get<7>(native) != 8 || std::get<8>(native) != 2 || !valid(args) ||
          !valid({args.hidden, args.hidden, args.ids, args.weights, args.gate, args.up, args.down}) ||
          valid({args.output, args.hidden, args.ids, args.weights, {}, args.up, args.down}) ||
          valid({args.output, args.hidden, args.ids, args.weights, args.gate, {matrix}, args.down}) ||
          valid({view(hidden + 1, {2, 8}, DataType::kFloat16), args.hidden, args.ids,
              args.weights, args.gate, args.up, args.down}) ||
          sdk::global_registry().can_prepare<C>(context, args, {}))
        throw std::runtime_error("routed MoE inferred counts, expert lists or alias validation failed");
    }
#endif
#if __has_include(<infini/ops/contracts/cat.h>)
    {
      using C = contracts::Cat;
      const Context context(cpu);
      float first[2]{1, 2}, second[4]{3, 4, 5, 6}, joined[6]{}, merged[6]{};
      const C::Args args{{view(first, {1, 2}), view(second, {2, 2})}, view(joined, {3, 2})};
      using Adapted = decltype(compat::CatCanonicalMapping::arguments(args, {}));
      static_assert(std::is_same_v<std::tuple_element_t<0, Adapted>, const std::vector<Tensor> &>);
      auto plan = functional::prepare_cat(context, args.inputs, args.out, {0});
      plan.run(context, args);
      for (std::size_t i = 0; i < 6; ++i)
        if (joined[i] != i + 1) throw std::runtime_error("modern CPU Cat output mismatch");
      const auto rejects = [&](const C::Args &bad) {
        std::fill(std::begin(joined), std::end(joined), -37);
        bool rejected = false;
        try { plan.run(context, bad); } catch (const std::invalid_argument &) { rejected = true; }
        if (!rejected || std::any_of(std::begin(joined), std::end(joined), [](float v) { return v != -37; }))
          throw std::runtime_error("Cat list mutation was not rejected before writing");
      };
      rejects({{args.inputs[1], args.inputs[0]}, args.out}); // Valid math, changed list metadata order.
      rejects({{view(merged, {3, 2})}, args.out}); // Valid math, changed list arity.
      rejects({{view(joined, {1, 2}), args.inputs[1]}, args.out});
      if (C::validate(context, {{}, args.out}, {}, true) ||
          C::validate(context, args, {2}, true))
        throw std::runtime_error("Cat accepted an empty list or invalid axis");
      // Destroy both the source list and overflow RT metadata before execution.
      auto owned_plan = [&] {
        Tensor::Shape shape(10, 1), output_shape(10, 1);
        shape.back() = output_shape.back() = 2;
        output_shape[0] = 2;
        return functional::prepare_cat(context,
            std::vector<Tensor>{view(nullptr, shape), view(nullptr, shape)},
            view(nullptr, output_shape));
      }();
      Tensor::Shape shape(10, 1), output_shape(10, 1);
      shape.back() = output_shape.back() = 2;
      output_shape[0] = 2;
      owned_plan.run(context, {{view(first, shape), view(second, shape)}, view(joined, output_shape)});
      if (joined[0] != 1 || joined[1] != 2 || joined[2] != 3 || joined[3] != 4)
        throw std::runtime_error("Cat plan retained temporary list/metadata or data pointers");
    }
#endif
#if __has_include(<infini/ops/contracts/fused_gated_delta_net_gating.h>)
    {
      using Gate = contracts::FusedGatedDeltaNetGating;
      float al[2]{}, bias[2]{}, logits[4]{}, second[4]{}, g[4]{}, bo[4]{};
      const Gate::Args args{view(al, {2}), view(logits, {1, 2, 2}),
          view(second, {1, 2, 2}), view(bias, {2}), view(g, {1, 2, 2}), view(bo, {1, 2, 2})};
      const Context context(cpu);
      if (!Gate::validate(context, args, {2, 1}, true) ||
          !Gate::validate(context, {args.a_log, view(nullptr, {0, 2, 2}),
              view(nullptr, {0, 2, 2}), args.dt_bias, view(nullptr, {0, 2, 2}),
              view(nullptr, {0, 2, 2})}, {}, true) ||
          Gate::validate(context, args, {0, 1}, true) ||
          Gate::validate(context, args, {1, std::numeric_limits<float>::infinity()}, true) ||
          Gate::validate(context, {args.a_log, args.a, args.b, args.dt_bias, args.g, args.g}, {}, true) ||
          Gate::validate(context, {args.a_log, args.a, args.b, args.dt_bias, args.a, args.beta_output}, {}, true) ||
          sdk::global_registry().can_prepare<Gate>(context, args, {}))
        throw std::runtime_error("delta gate attributes, multi-output alias or device validation failed");
    }
#endif
#if __has_include(<infini/ops/contracts/mamba_selective_scan.h>)
    {
      using Scan = contracts::MambaSelectiveScan;
      float x[4]{}, dt[4]{}, b[4]{}, c[4]{}, a[4]{}, d[2]{}, gate[4]{}, bias[2]{},
          out_scan[4]{}, state[8]{};
      const Scan::Args args{view(out_scan, {1, 2, 2}), view(x, {1, 2, 2}),
          view(dt, {1, 2, 2}), view(b, {1, 2, 2}), view(c, {1, 2, 2}), view(a, {2, 2}),
          view(d, {2}), view(gate, {1, 2, 2}), view(bias, {2}), view(state, {2, 2, 2})};
      const Context context(cpu);
      const auto valid = [&](const Scan::Args &a) {
        return static_cast<bool>(Scan::validate(context, a, {}, true));
      };
      const Tensor broadcast(x, {1, 2, 2}, DataType::kFloat32, cpu, {4, 0, 1});
      if (!valid(args) || !valid({view(nullptr, {1, 0, 2}), view(nullptr, {1, 0, 2}),
              view(nullptr, {1, 0, 2}), view(nullptr, {1, 0, 2}), view(nullptr, {1, 0, 2}),
              args.a_log, args.d, view(nullptr, {1, 0, 2}), args.dt_bias, args.state}) ||
          !valid({args.x, args.x, args.dt, args.b, args.c, args.a_log,
              args.d, args.gate, args.dt_bias, args.state}) ||
          !valid({args.output, broadcast, args.dt, args.b, args.c, args.a_log,
              args.d, args.gate, args.dt_bias, args.state}) ||
          valid({view(state, {1, 2, 2}), args.x, args.dt, args.b, args.c, args.a_log,
              args.d, args.gate, args.dt_bias, args.state}) ||
          valid({args.output, args.x, args.dt, args.b, args.c, args.a_log,
              args.d, args.gate, args.dt_bias, view(state, {0, 2, 2})}) ||
          valid({args.output, args.x, args.dt, args.b, args.c, args.a_log,
              args.d, args.gate, args.dt_bias, view(state, {2, 2, 2}, DataType::kFloat16)}) ||
          sdk::global_registry().can_prepare<Scan>(context, args, {}))
        throw std::runtime_error("Mamba state-pool, read broadcasting, alias or device validation failed");
    }
#endif
#if __has_include(<infini/ops/contracts/moe_fused_gate.h>)
    {
      float logits[8]{}, bias[8]{}, weights[3]{};
      int32_t indices[3]{};
      using Gate = contracts::MoeFusedGate;
      const Gate::Args args{view(weights, {1, 3}), view(indices, {1, 3}, DataType::kInt32),
          view(logits, {1, 8}), view(bias, {8})};
      const Context context(cpu);
      using Adapted = decltype(compat::MoeFusedGateCanonicalMapping::arguments(args, {}));
      static_assert(std::is_same_v<std::tuple_element_t<4, Adapted>, std::size_t>,
                    "converted native counts must be owned in the argument tuple");
      if (!Gate::validate(context, args, {2, 1, 1, 2, true}, true) ||
          Gate::validate(context, args, {-1, 1, 1, 2, true}, true) ||
          Gate::validate(context, args, {2, 3, 1, 2, true}, true) ||
          Gate::validate(context, args, {2, 1, 3, 2, true}, true) ||
          Gate::validate(context, args, {2, 1, 1, 0, true}, true) ||
          Gate::validate(context, {args.weights, view(weights, {1, 3}, DataType::kInt32),
              args.input, args.bias}, {2, 1, 1, 2, true}, true) ||
          sdk::global_registry().can_prepare<Gate>(context, args, {2, 1, 1, 2, true}))
        throw std::runtime_error("grouped MoE gate counts, aliasing or device qualification failed");
    }
#endif
#if __has_include(<infini/ops/contracts/moe_fused_dense.h>)
    {
      uint16_t hidden[16]{}, output[8]{}, w13[256]{}, w2[128]{}, bias1[32]{};
      float weights[2]{};
      int32_t ids[2]{}, sorted[8]{}, experts[2]{}, total[1]{};
      const auto half_view = [](uint16_t *data, Tensor::Shape shape) {
        return view(data, std::move(shape), DataType::kFloat16);
      };
      using Dense = contracts::MoeFusedDense;
      const Dense::Args args{half_view(output, {1, 8}), half_view(hidden, {1, 8}),
          half_view(w13, {2, 16, 8}), half_view(w2, {2, 8, 8}), view(weights, {1, 2}),
          view(ids, {1, 2}, DataType::kInt32), view(sorted, {8}, DataType::kInt32),
          view(experts, {2}, DataType::kInt32), view(total, {1}, DataType::kInt32),
          half_view(bias1, {2, 16}), std::nullopt};
      const Context context(cpu);
      const auto valid = [&](const Dense::Args &a) {
        return static_cast<bool>(Dense::validate(context, a, {4}, true));
      };
      if (!valid(args) || !valid({args.hidden, args.hidden, args.w13, args.w2,
              args.weights, args.ids, args.sorted, args.experts, args.total, args.bias1, args.bias2}) ||
          valid({half_view(hidden + 1, {1, 8}), args.hidden, args.w13, args.w2,
              args.weights, args.ids, args.sorted, args.experts, args.total, args.bias1, args.bias2}) ||
          valid({args.output, args.hidden, args.w13, args.w2, args.weights, args.ids,
              view(sorted, {7}, DataType::kInt32), args.experts, args.total, args.bias1, args.bias2}) ||
          Dense::validate(context, args, {-1}, true) ||
          sdk::global_registry().can_prepare<Dense>(context, args, {4}))
        throw std::runtime_error("fused MoE dense shapes, exact hidden alias or capacity validation failed");
    }
#endif
#if __has_include(<infini/ops/contracts/moe_align_block_size.h>)
    using Align = contracts::MoeAlignBlockSize;
    int32_t align_ids[2]{}, align_sorted[6]{}, align_blocks[2]{}, align_count[1]{};
    const Align::Args align_args{view(align_ids, {1, 2}, DataType::kInt32), std::nullopt,
        view(align_sorted, {6}, DataType::kInt32), view(align_blocks, {2}, DataType::kInt32),
        view(align_count, {1}, DataType::kInt32)};
    const Context align_context(cpu);
    if (!Align::validate(align_context, align_args, {4, 3}, true) ||
        Align::validate(align_context, align_args, {4, 0}, true) ||
        Align::validate(align_context, align_args, {0, 3}, true) ||
        Align::validate(align_context, align_args, {4, 4}, true) ||
        Align::validate(align_context, {align_args.topk_ids, std::nullopt,
            align_args.sorted_token_ids, align_args.experts_ids, align_args.experts_ids}, {4, 3}, true) ||
        !Align::validate(align_context, {view(nullptr, {0, 2}, DataType::kInt32), std::nullopt,
            view(nullptr, {0}, DataType::kInt32), view(nullptr, {0}, DataType::kInt32),
            align_args.num_tokens_post_pad}, {4, 3}, true) ||
        sdk::global_registry().can_prepare<Align>(align_context, align_args, {4, 3}))
      throw std::runtime_error("MoE alignment capacity, zero input or device validation failed");
#endif
#if __has_include(<infini/ops/contracts/topk_softmax.h>)
    float route_logits[8]{}, route_weights[4]{}, route_bias[4]{};
    int32_t route_ids[4]{}, route_tokens[4]{};
    uint32_t route_unsigned_ids[4]{};
    bool route_padding[2]{};
    const Context route_context(cpu);
    using RouteSoftmax = contracts::TopkSoftmax;
    const RouteSoftmax::Args route_args{
        view(route_logits, {2, 4}), view(route_bias, {4}),
        view(route_padding, {2}, DataType::kBool), view(route_weights, {2, 2}),
        view(route_ids, {2, 2}, DataType::kInt32), view(route_tokens, {2, 2}, DataType::kInt32)};
    const auto route_valid = [&](const RouteSoftmax::Args &args) {
      return static_cast<bool>(RouteSoftmax::validate(route_context, args, {}, true));
    };
    if (!route_valid(route_args) ||
        !contracts::TopkSigmoid::validate(route_context,
            {route_args.input, route_args.bias, route_args.padding, route_args.weights,
             route_args.indices, route_args.token_indices}, {true, -0.5}, true) ||
        !route_valid({route_args.input, std::nullopt, std::nullopt, route_args.weights,
            view(route_unsigned_ids, {2, 2}, DataType::kUInt32), route_args.token_indices}) ||
        route_valid({route_args.input, std::nullopt, std::nullopt, route_args.weights,
            route_args.token_indices, route_args.token_indices}) ||
        route_valid({route_args.input, std::nullopt, view(route_ids, {2}, DataType::kInt32),
            route_args.weights, route_args.indices, route_args.token_indices}) ||
        route_valid({route_args.input, view(route_bias, {2}), std::nullopt, route_args.weights,
            route_args.indices, route_args.token_indices}) ||
        route_valid({route_args.input, std::nullopt, std::nullopt, route_args.input,
            route_args.indices, route_args.token_indices}) ||
        RouteSoftmax::validate(route_context, route_args, {true, -1, 0}, true) ||
        RouteSoftmax::validate(route_context, route_args,
            {true, 0, std::numeric_limits<float>::infinity()}, true) ||
        contracts::TopkSigmoid::validate(route_context,
            {route_args.input, route_args.bias, route_args.padding, route_args.weights,
             route_args.indices, route_args.token_indices},
            {true, std::numeric_limits<double>::quiet_NaN()}, true) ||
        sdk::global_registry().can_prepare<RouteSoftmax>(route_context, route_args, {}))
      throw std::runtime_error("MoE routing validation or NVIDIA-only qualification failed");
#endif
#if __has_include(<infini/ops/contracts/i8_gemm.h>)
    int8_t left_i8[4]{}, right_i8[4]{};
    float left_scale[2]{1, 1}, right_scale[2]{1, 1};
    const auto ia = view(left_i8, {2, 2}, DataType::kInt8);
    const auto ib = view(right_i8, {2, 2}, DataType::kInt8);
    const auto ias = view(left_scale, {2, 1}), ibs = view(right_scale, {2, 1});
    const Context i8_context(cpu);
    if (!contracts::I8Gemm::validate(i8_context, {z, ia, ias, ib, ibs, std::nullopt}, {}, true) ||
        contracts::I8Gemm::validate(i8_context, {z, x, ias, ib, ibs, std::nullopt}, {}, true) ||
        contracts::I8Gemm::validate(i8_context, {z, ia, ias, ib, ibs, z}, {}, true) ||
        contracts::I8Gemm::validate(i8_context, {z, ia, view(left_scale, {2}), ib, ibs, std::nullopt}, {}, true))
      throw std::runtime_error("I8 GEMM dtype, scale shape or output alias validation failed");
#endif
#if __has_include(<infini/ops/contracts/per_tensor_quant_i8.h>)
    const Context quant_context(cpu);
    int8_t quant_codes[4]{};
    float quant_scale[2]{1, 2};
    const auto packed_i8 = view(quant_codes, {2, 2}, DataType::kInt8);
    const auto scalar_i8_scale = view(quant_scale, {1});
    using TensorQuant = contracts::PerTensorQuantI8;
    if (!TensorQuant::validate(quant_context, {x, packed_i8, scalar_i8_scale}, {}, true) ||
        !TensorQuant::validate(quant_context, {x, packed_i8, view(a.data(), {1})}, {}, true) ||
        TensorQuant::validate(quant_context, {x, packed_i8, view(a.data(), {1})}, {false}, true) ||
        TensorQuant::validate(quant_context, {x, z, scalar_i8_scale}, {}, true) ||
        !contracts::PerChannelQuantI8::validate(quant_context,
            {x, packed_i8, view(quant_scale, {2, 1})}, {}, true) ||
        !contracts::PerTensorDequantI8::validate(quant_context,
            {z, packed_i8, scalar_i8_scale}, {}, true))
      throw std::runtime_error("I8 conversion dtype, scale, or mutation domain validation failed");
#endif
#if __has_include(<infini/ops/contracts/mrope.h>)
    const Context mrope_context(cpu);
    float mrope_cos[1]{1}, mrope_sin[1]{0}, mrope_key_out[4]{};
    int32_t mrope_positions[6]{};
    const auto mc = view(mrope_cos, {1, 1}), ms = view(mrope_sin, {1, 1});
    const auto mp = view(mrope_positions, {3, 2}, DataType::kInt32);
    const auto mkout = view(mrope_key_out, {2, 2});
    const contracts::Mrope::Attrs mrope_options{2, 2, 1, 0, 0, false};
    if (!contracts::Mrope::validate(mrope_context, {x, y, mc, ms, mp, z, mkout}, mrope_options, true) ||
        !contracts::Mrope::validate(mrope_context, {x, y, mc, ms, mp, x, y}, mrope_options, true) ||
        contracts::Mrope::validate(mrope_context, {x, y, mc, ms, mp, z, z}, mrope_options, true) ||
        contracts::Mrope::validate(mrope_context, {x, y, mc, ms, mp, y, mkout}, mrope_options, true) ||
        contracts::Mrope::validate(mrope_context, {x, y, mc, ms, mp, z, mkout}, {2, 2, 0, 0, 0, false}, true))
      throw std::runtime_error("MRoPE section or dual-output alias validation failed");
#endif
#if __has_include(<infini/ops/contracts/fused_add_rms_norm.h>)
    const Context fused_context(cpu);
    float fused_weight_values[2]{2, 3};
    const auto fused_weight = view(fused_weight_values, {2});
    using FusedContract = contracts::FusedAddRmsNorm;
    if (!FusedContract::validate(fused_context, {x, y, fused_weight}, {}, true) ||
        !FusedContract::validate(fused_context, {x, y, std::nullopt}, {}, true) ||
        FusedContract::validate(fused_context, {x, x, fused_weight}, {}, true) ||
        FusedContract::validate(fused_context, {x, y, view(a.data(), {2})}, {}, true) ||
        FusedContract::validate(fused_context, {x, y, fused_weight}, {-1}, true))
      throw std::runtime_error("fused residual RMS failed parameter or mutation alias validation");
#endif
#if __has_include(<infini/ops/contracts/layer_norm.h>)
    const Context layer_context(cpu);
    float layer_weights[2]{1, 1}, layer_bias[2]{0, 0}, rebound_bias[2]{2, 3};
    const auto layer_weight = view(layer_weights, {2});
    const auto bias_view = view(layer_bias, {2});
    contracts::LayerNorm::Args absent{x, layer_weight, std::nullopt, z};
    contracts::LayerNorm::Args present{x, layer_weight, bias_view, z};
    const auto absent_metadata = contracts::LayerNorm::metadata(absent);
    const auto present_metadata = contracts::LayerNorm::metadata(present);
    if (!contracts::LayerNorm::validate(layer_context, absent, {}, true) ||
        !contracts::LayerNorm::validate(layer_context, present, {}, true) ||
        contracts::LayerNorm::matches_metadata(present, absent_metadata) ||
        contracts::LayerNorm::matches_metadata(absent, present_metadata) ||
        contracts::LayerNorm::validate(layer_context, present, {-1}, true))
      throw std::runtime_error("LayerNorm optional bias or epsilon validation failed");
    present.bias.emplace(view(rebound_bias, {2}));
    if (!contracts::LayerNorm::matches_metadata(present, present_metadata))
      throw std::runtime_error("LayerNorm rejected equivalent bias address rebind");
    present.bias.emplace(view(rebound_bias, {1, 2}));
    if (contracts::LayerNorm::matches_metadata(present, present_metadata) ||
        contracts::LayerNorm::validate(layer_context, present, {}, true))
      throw std::runtime_error("LayerNorm accepted changed bias rank");
    if (!std::get<2>(present_metadata) || std::get<2>(present_metadata)->shape != Tensor::Shape{2})
      throw std::runtime_error("LayerNorm optional metadata did not own its shape");
#endif
#if __has_include(<infini/ops/contracts/sum.h>)
    const Context sum_context(cpu);
    const auto sum_out = view(out.data(), {2});
    const auto scalar_sum = view(out.data(), {});
    if (!contracts::Sum::validate(sum_context, {x, sum_out}, {std::vector<int64_t>{-1}, false}, true) ||
        !contracts::Sum::validate(sum_context, {x, scalar_sum}, {}, true) ||
        !contracts::Sum::validate(sum_context, {x, scalar_sum}, {std::vector<int64_t>{}, false}, true) ||
        contracts::Sum::validate(sum_context, {x, sum_out}, {std::vector<int64_t>{0, -2}, false}, true) ||
        contracts::Sum::validate(sum_context, {x, sum_out}, {std::vector<int64_t>{2}, false}, true))
      throw std::runtime_error("Sum axis list normalization or shape validation failed");
#endif
#if __has_include(<infini/ops/contracts/take.h>)
    const Context take_context(cpu);
    std::int64_t take_index_values[4]{0, 1, -1, 2};
    const auto take_indices = view(take_index_values, {2, 2}, DataType::kInt64);
    if (!contracts::Take::validate(take_context, {x, take_indices, z}, {}, true) ||
        contracts::Take::validate(take_context, {x, y, z}, {}, true) ||
        contracts::Take::validate(take_context, {x, take_indices, x}, {}, true) ||
        contracts::Take::validate(take_context, {x, view(take_index_values, {4}, DataType::kInt64), z}, {}, true))
      throw std::runtime_error("Take did not enforce index dtype, shape, or output alias");
#endif
#if __has_include(<infini/ops/contracts/gelu.h>)
    const contracts::Gelu::Args gelu_arguments{x, z};
    auto exact_mode = compat::GeluCanonicalMapping::arguments(gelu_arguments, {false});
    auto tanh_mode = compat::GeluCanonicalMapping::arguments(gelu_arguments, {true});
    for (int repeat = 0; repeat < 128; ++repeat) {
      auto transient = compat::GeluCanonicalMapping::arguments(gelu_arguments, {repeat % 2 == 0});
      if (std::get<1>(transient) != (repeat % 2 == 0 ? "tanh" : "none"))
        throw std::runtime_error("converted GELU mode is invalid");
    }
    if (std::get<1>(exact_mode) != "none" || std::get<1>(tanh_mode) != "tanh")
      throw std::runtime_error("converted GELU mode outlived its storage");
#endif
    Add::Call(handle, config<Add>(), x, y, 2.0, z);
    equal(out, {11, 14, 17, 20}, "add");
    auto prepared = Add::Make(config<Add>(), x, y, 2.0, z);
    (*prepared)(handle, x, y, 2.0, z);
    equal(out, {11, 14, 17, 20}, "add_prepared");
    Add::Call(handle, config<Add>(), x, y, x); // original legal exact alias
    equal(a, {6, 8, 10, 12}, "add_alias");
    a = {1, 2, 3, 4};
#if __has_include(<infini/ops/contracts/add_v2.h>)
    const Context add_context(cpu);
    int8_t narrow[2]{1, 2}, result[2]{};
    auto narrow_input = view(narrow, {2}, DataType::kInt8);
    auto narrow_out = view(result, {2}, DataType::kInt8);
    for (const double invalid_alpha : {0.5, 128.0, std::numeric_limits<double>::infinity()})
      if (sdk::global_registry().can_prepare<contracts::AddV2>(
              add_context, {narrow_input, narrow_input, narrow_out}, {invalid_alpha}))
        throw std::runtime_error("modern integer Add accepted invalid alpha");
#endif
#if __has_include(<infini/ops/contracts/copy.h>)
    const Context copy_context(cpu);
    using CopyContract = contracts::Copy;
    if (!CopyContract::validate(copy_context, {y, z}, {}, true) ||
        !CopyContract::validate(copy_context, {z, z}, {}, true) ||
        CopyContract::validate(copy_context, {view(b.data(), {4}), z}, {}, true) ||
        CopyContract::validate(copy_context, {view(out.data(), {2}), z}, {}, true))
      throw std::runtime_error("modern Copy contract did not enforce broadcast and alias rules");
    if (sdk::global_registry().can_prepare<CopyContract>(copy_context, {y, z}, {}))
      throw std::runtime_error("modern Copy unexpectedly registered a pinned CPU provider");
#endif
#if __has_include(<infini/ops/contracts/argmax.h>) && __has_include(<infini/ops/contracts/softmax.h>)
    const Context reduction_context(cpu);
    if (!contracts::Softmax::validate(reduction_context, {x, z}, {-2}, true) ||
        contracts::Softmax::validate(reduction_context, {x, z}, {-3}, true))
      throw std::runtime_error("Softmax did not normalize or reject the reduction axis");
    int64_t argmax_indices[2]{};
    const auto index_out = view(argmax_indices, {2}, DataType::kInt64);
    const auto kept_out = view(argmax_indices, {2, 1}, DataType::kInt64);
    if (!contracts::Argmax::validate(reduction_context, {x, index_out}, {1, false}, true) ||
        !contracts::Argmax::validate(reduction_context, {x, kept_out}, {-1, true}, true) ||
        contracts::Argmax::validate(reduction_context, {x, index_out}, {1, true}, true) ||
        contracts::Argmax::validate(reduction_context, {x, z}, {1, true}, true))
      throw std::runtime_error("Argmax did not enforce output dtype, rank, or dimension");
#endif
    Mul::Call(handle, config<Mul>(), x, y, z);
    equal(out, {5, 12, 21, 32}, "mul_tensor");
    Mul::Call(handle, config<Mul>(), x, 2.0, z);
    equal(out, {2, 4, 6, 8}, "mul_scalar");
#if __has_include(<infini/ops/contracts/mul_scalar.h>)
    const Context mul_context(cpu);
    std::vector<int16_t> left{1, -2, 3, 4}, right{3, -4}, product(4, -99);
    functional::mul(mul_context, view(left.data(), {2, 2}, DataType::kInt16),
                    view(right.data(), {2}, DataType::kInt16),
                    view(product.data(), {2, 2}, DataType::kInt16));
    if (product != std::vector<int16_t>{3, 8, 9, -16})
      throw std::runtime_error("modern tensor Mul lost integer broadcasting");
    auto scalar_plan = functional::prepare_mul_scalar(mul_context, x, z, {-2.0});
    std::vector<float> scalar_values{1, -2, 3, -4};
    auto aliased_scalar = view(scalar_values.data(), {2, 2});
    scalar_plan.run(mul_context, {aliased_scalar, aliased_scalar});
    equal(scalar_values, {-2, 4, -6, 8}, "modern_mul_scalar_preserves_alias");
    auto strided_mul_view = Tensor(a.data(), {2, 2}, DataType::kFloat32, cpu, {1, 2});
    if (sdk::global_registry().can_prepare<contracts::MulScalar>(
            mul_context, {strided_mul_view, z}, {-2.0}))
      throw std::runtime_error("modern scalar Mul bypassed native layout qualification");
    double scalar_double[2]{1, 0};
    auto scalar_fp64_view = view(scalar_double, {2}, DataType::kFloat64);
    if (sdk::global_registry().can_prepare<contracts::MulScalar>(
            mul_context, {scalar_fp64_view, scalar_fp64_view}, {-2.0}))
      throw std::runtime_error("modern CPU scalar Mul gained FP64 support");
    auto signed_zero_plan = functional::prepare_mul_scalar(mul_context, x, z, {-0.0});
    bool changed_zero_rejected = false;
    try {
      signed_zero_plan.run(mul_context, {x, z}, {0.0});
    } catch (const std::invalid_argument &) {
      changed_zero_rejected = true;
    }
    if (!changed_zero_rejected)
      throw std::runtime_error("scalar Mul plan accepted changed alpha bits");
    using MulBF16 = infini::rt::BFloat16;
    std::vector<MulBF16> bf_input{{0x8000}, {0x3f80}, {0xffc1}};
    std::vector<MulBF16> bf_legacy(3), bf_modern(3);
    const auto bf_read = view(bf_input.data(), {3}, DataType::kBFloat16);
    const auto bf_legacy_out = view(bf_legacy.data(), {3}, DataType::kBFloat16);
    const auto bf_modern_out = view(bf_modern.data(), {3}, DataType::kBFloat16);
    for (const double alpha : {1.0, std::numeric_limits<double>::max()}) {
      Mul::Call(handle, config<Mul>(), bf_read, alpha, bf_legacy_out);
      functional::mul_scalar(mul_context, bf_read, bf_modern_out, {alpha});
      const std::vector<std::uint16_t> expected = alpha == 1.0
          ? std::vector<std::uint16_t>{0x8000, 0x3f80, 0x7fc0}
          : std::vector<std::uint16_t>{0x7fc0, 0x7f80, 0x7fc0};
      for (std::size_t i = 0; i < expected.size(); ++i) {
        if (bf_legacy[i].bits != expected[i] || bf_modern[i].bits != expected[i])
          throw std::runtime_error("CPU scalar Mul did not preserve its BF16 rounding and NaN bits");
      }
    }
#endif
    Fill::Call(handle, config<Fill>(), x, 7.0, z);
    equal(out, {7, 7, 7, 7}, "fill");
    if (Fill::CanMake(config<Fill>(), x, y, z))
      throw std::runtime_error("Tensor-valued Fill was incorrectly enabled");
#if __has_include(<infini/ops/contracts/fill.h>)
    const Context fill_context(cpu);
    auto fill_plan = functional::prepare_fill(fill_context, z, {-2.5});
    std::vector<float> fill_storage(4, -99);
    auto rebound = view(fill_storage.data(), {2, 2});
    fill_plan.run(fill_context, {rebound});
    equal(fill_storage, {-2.5, -2.5, -2.5, -2.5}, "modern_fill_rebound");
    functional::fill(fill_context, rebound, {std::numeric_limits<double>::quiet_NaN()});
    if (!std::all_of(fill_storage.begin(), fill_storage.end(), [](float v) { return std::isnan(v); }))
      throw std::runtime_error("modern Fill lost floating-point NaN semantics");
    std::vector<int8_t> fill_int8(4, -99);
    const auto fill_int = view(fill_int8.data(), {2, 2}, DataType::kInt8);
    if (sdk::global_registry().can_prepare<contracts::Fill>(fill_context, {fill_int}, {128}))
      throw std::runtime_error("modern Fill accepted an out-of-range scalar");
    functional::fill(fill_context, fill_int, {-128.75});
    if (fill_int8 != std::vector<int8_t>(4, -128))
      throw std::runtime_error("modern Fill lost integer truncation semantics");
#endif
    std::vector<double> converted(4, -99);
    Cast::Call(handle, config<Cast>(), x,
               view(converted.data(), {2, 2}, DataType::kFloat64));
    equal(converted, {1, 2, 3, 4}, "cast");
#if __has_include(<infini/ops/contracts/cast.h>)
    const Context cast_context(cpu);
    const auto &registry = sdk::global_registry();
    auto strided_cast_input = Tensor(a.data(), {2, 2}, DataType::kFloat32,
                                     cpu, {1, 2});
    if (registry.can_prepare<contracts::Cast>(cast_context,
            {strided_cast_input, view(converted.data(), {4}, DataType::kFloat64)}, {}))
      throw std::runtime_error("modern CPU Cast accepted mismatched ranks with strided input");
    alignas(double) double cast_alias_space[4]{};
    if (registry.can_prepare<contracts::Cast>(cast_context,
            {view(cast_alias_space, {4}), view(cast_alias_space, {4}, DataType::kFloat64)}, {}))
      throw std::runtime_error("modern Cast accepted an overlapping dtype conversion");
    std::fill(converted.begin(), converted.end(), -99);
    functional::cast(cast_context, x, view(converted.data(), {2, 2}, DataType::kFloat64));
    equal(converted, {1, 2, 3, 4}, "modern_cast");
#endif
    std::vector<float> joined(8, -99);
    Cat::Call(handle, config<Cat>(), std::vector<Tensor>{x, y}, int64_t{0},
              view(joined.data(), {4, 2}));
    equal(joined, {1, 2, 3, 4, 5, 6, 7, 8}, "cat");
    Gemm::Call(handle, config<Gemm>(), x, y, z);
    equal(out, {19, 22, 43, 50}, "gemm");
    auto legacy_gemm = Gemm::Make(config<Gemm>(), x, y, std::nullopt,
                                  std::optional<float>{0.5f}, std::nullopt, std::nullopt,
                                  std::optional<int>{1}, z);
    (*legacy_gemm)(handle, x, y, z);
    equal(out, {8.5, 11.5, 19.5, 26.5}, "gemm_prepared_short_defaults");
    (*legacy_gemm)(handle, x, y, std::nullopt, std::optional<float>{1.0f},
                   std::optional<float>{9.0f}, std::nullopt, std::optional<int>{0}, z);
    equal(out, {19, 22, 43, 50}, "gemm_prepared_live_transpose_and_beta_zero");
#if __has_include(<infini/ops/contracts/gemm.h>)
    const Context gemm_context(cpu);
    std::fill(out.begin(), out.end(), -99);
    functional::gemm(gemm_context, x, y, z);
    equal(out, {19, 22, 43, 50}, "modern_gemm");
    functional::GemmAttrs full;
    full.full_fp32 = true;
    if (sdk::global_registry().can_prepare<contracts::Gemm>(gemm_context, {x, y, z}, full))
      throw std::runtime_error("modern CPU GEMM gained a config-aware FullFp32 path");
    functional::GemmAttrs invalid_transpose;
    invalid_transpose.trans_a = 2;
    if (sdk::global_registry().can_prepare<contracts::Gemm>(gemm_context, {x, y, z}, invalid_transpose))
      throw std::runtime_error("modern GEMM accepted an invalid transpose flag");
#endif
    std::vector<int64_t> indices{1, 0};
    Embedding::Call(handle, config<Embedding>(),
                    view(indices.data(), {2}, DataType::kInt64), x, z);
    equal(out, {3, 4, 1, 2}, "embedding");
    const auto signed_ids = view(indices.data(), {2}, DataType::kInt64);
    auto legacy_embedding = Embedding::Make(config<Embedding>(), signed_ids, x, z);
    (*legacy_embedding)(handle, signed_ids, x, std::int64_t{-1}, true, true, z);
    equal(out, {3, 4, 1, 2}, "embedding_prepared_padding_and_flags");
    (*legacy_embedding)(handle, signed_ids, x, std::optional<std::int64_t>{-1},
                        std::nullopt, 2.0, true, true, z);
    equal(out, {3, 4, 1, 2}, "embedding_prepared_full_overload");
    std::fill(out.begin(), out.end(), -99);
    bool renormalization_rejected = false;
    try {
      (*legacy_embedding)(handle, signed_ids, x, std::nullopt, std::optional<double>{1.0},
                          2.0, false, false, z);
    } catch (const std::invalid_argument &error) {
      renormalization_rejected = std::string_view(error.what()) ==
          "CPU Embedding requires contiguous same-device plain lookup";
    }
    if (!renormalization_rejected || out != std::vector<float>(4, -99))
      throw std::runtime_error("legacy Embedding changed runtime max_norm failure");
    indices[1] = -1;
    bool negative_index_rejected = false;
    try {
      (*legacy_embedding)(handle, signed_ids, x, z);
    } catch (const std::out_of_range &error) {
      negative_index_rejected = std::string_view(error.what()) == "CPU Embedding index is negative";
    }
    if (!negative_index_rejected || out != std::vector<float>(4, -99))
      throw std::runtime_error("legacy Embedding wrote output before rejecting a negative index");
#if __has_include(<infini/ops/contracts/embedding.h>)
    const Context embedding_context(cpu);
    std::vector<uint64_t> modern_ids{1, 0};
    const auto ids_view = view(modern_ids.data(), {2}, DataType::kUInt64);
    auto embedding_plan = functional::prepare_embedding(embedding_context, ids_view, x, z);
    embedding_plan.run(embedding_context, {ids_view, x, z});
    equal(out, {3, 4, 1, 2}, "modern_embedding_unsigned");
    functional::EmbeddingAttrs renorm;
    renorm.max_norm = 1.0;
    if (sdk::global_registry().can_prepare<contracts::Embedding>(embedding_context,
                                                                {ids_view, x, z}, renorm))
      throw std::runtime_error("modern CPU Embedding gained renormalization");
    std::fill(out.begin(), out.end(), -99);
    modern_ids[1] = 2;
    bool rejected_ids = false;
    try {
      embedding_plan.run(embedding_context, {ids_view, x, z});
    } catch (const std::out_of_range &) {
      rejected_ids = true;
    }
    if (!rejected_ids || out != std::vector<float>(4, -99))
      throw std::runtime_error("modern CPU Embedding changed out-of-range index behavior");
#endif
    std::vector<float> signed_input{-1, 0, 1, 2};
    auto signed_view = view(signed_input.data(), {2, 2});
    Relu::Call(handle, config<Relu>(), signed_view, z);
    equal(out, {0, 0, 1, 2}, "relu");
#if __has_include(<infini/ops/contracts/relu.h>)
    static_assert(contracts::Relu::permits_exact_input_alias);
    std::vector<int64_t> relu_overlap{std::numeric_limits<int64_t>::min(),
                                      std::numeric_limits<int64_t>::max(), -2, 17, 99};
    std::vector<int64_t> relu_disjoint(4, -99);
    auto relu_input = view(relu_overlap.data(), {2, 2}, DataType::kInt64);
    auto relu_output = view(relu_overlap.data() + 1, {2, 2}, DataType::kInt64);
    auto relu_other = view(relu_disjoint.data(), {2, 2}, DataType::kInt64);
    const Context relu_context(cpu);
    auto relu_plan = functional::prepare_relu(relu_context, relu_input, relu_other);
    relu_plan.run(relu_context, {relu_input, relu_output});
    if (relu_overlap != std::vector<int64_t>{std::numeric_limits<int64_t>::min(),
                                            0, std::numeric_limits<int64_t>::max(), 0, 17})
      throw std::runtime_error("prepared ReLU lost integer precision or live input overlap semantics");
#endif
    Silu::Call(handle, config<Silu>(), signed_view, z);
    equal(out,
          {-1.0 / (1 + std::exp(1.0)), 0, 1.0 / (1 + std::exp(-1.0)),
           2.0 / (1 + std::exp(-2.0))},
          "silu");
#if __has_include(<infini/ops/contracts/silu.h>)
    const auto legacy_silu = out;
    const Context silu_context(cpu);
    std::vector<float> inplace = signed_input;
    auto inplace_view = view(inplace.data(), {2, 2});
    auto silu_plan = functional::prepare_silu(silu_context, signed_view, z);
    silu_plan.run(silu_context, {inplace_view, inplace_view});
    if (inplace != legacy_silu)
      throw std::runtime_error("prepared SiLU exact alias differs from legacy");
    std::vector<float> overlap{-1, 0, 1, 2, 3};
    const contracts::Silu::Args overlap_args{
        view(overlap.data(), {2, 2}), view(overlap.data() + 1, {2, 2})};
    if (sdk::global_registry().can_prepare<contracts::Silu>(
            silu_context, overlap_args, {}))
      throw std::runtime_error("modern SiLU accepted partial overlap");
    alignas(float) unsigned char raw_storage[4 * sizeof(float) + 1]{};
    if (sdk::global_registry().can_prepare<contracts::Silu>(
            silu_context, {view(raw_storage + 1, {2, 2}), z}, {}))
      throw std::runtime_error("modern SiLU accepted misaligned input");
    std::fill(out.begin(), out.end(), -99);
    functional::silu(silu_context, signed_view, z);
    if (out != legacy_silu)
      throw std::runtime_error("modern SiLU differs from legacy");
#endif
    std::vector<float> fused_input{1, 2, 3, 4}, fused_out(2, -99);
    SiluAndMul::Call(handle, config<SiluAndMul>(),
                     view(fused_input.data(), {1, 4}),
                     view(fused_out.data(), {1, 2}));
    equal(fused_out, {3.0 / (1 + std::exp(-1.0)), 8.0 / (1 + std::exp(-2.0))},
          "silu_and_mul");
#if __has_include(<infini/ops/contracts/silu_and_mul.h>)
    const auto legacy_fused = fused_out;
    const auto packed = view(fused_input.data(), {1, 4});
    auto unpacked = view(fused_out.data(), {1, 2});
    std::fill(fused_out.begin(), fused_out.end(), -99);
    functional::silu_and_mul(Context(cpu), packed, unpacked);
    if (fused_out != legacy_fused)
      throw std::runtime_error("modern fused SiLU differs from legacy");
    const contracts::SiluAndMul::Args in_place{packed,
                                             view(fused_input.data(), {1, 2})};
    if (sdk::global_registry().can_prepare<contracts::SiluAndMul>(
            Context(cpu), in_place, {}))
      throw std::runtime_error("modern fused SiLU accepted overlapping input");
#endif
    std::vector<float> norm_input{3, 4}, weight{2, 1}, norm_out(2, -99);
    auto n = view(norm_input.data(), {1, 2}), w = view(weight.data(), {2});
    auto no = view(norm_out.data(), {1, 2});
    RmsNorm::Call(handle, config<RmsNorm>(), n, w, 0.0f, no);
    equal(norm_out, {6 / std::sqrt(12.5), 4 / std::sqrt(12.5)}, "rms_norm");
#if defined(INFINIOPS_TEST_GENERATED_DISPATCH)
    using namespace generated_dispatch;
    for (auto device : {Device::Type::kCpu, Device::Type::kNvidia,
                        Device::Type::kCount}) {
      if (ActiveImplementationIndicesForRmsNorm(device) !=
          RmsNorm::active_implementation_indices(device))
        throw std::runtime_error("legacy RMSNorm dispatch indices differ");
    }
    norm_out[0] = norm_out[1] = -99;
    CallRmsNorm(handle, config<RmsNorm>(), n, w, 0.0f, no);
    equal(norm_out, {6 / std::sqrt(12.5), 4 / std::sqrt(12.5)},
          "rms_norm_legacy_dispatch");
#endif
    RowL2Normalize::Call(handle, config<RowL2Normalize>(), n, 0.0, no);
    equal(norm_out, {0.6, 0.8}, "row_l2_normalize");
#if __has_include(<infini/ops/contracts/row_l2_normalize.h>)
    const auto legacy_l2 = norm_out;
    std::fill(norm_out.begin(), norm_out.end(), -99);
    const Context l2_context(cpu);
    auto l2_plan = functional::prepare_row_l2_normalize(l2_context, n, no, {0.0});
    l2_plan.run(l2_context, {n, no});
    if (norm_out != legacy_l2)
      throw std::runtime_error("modern row L2 normalization differs from legacy");
    if (sdk::global_registry().can_prepare<contracts::RowL2Normalize>(
            l2_context, {n, no}, {-1.0}))
      throw std::runtime_error("modern row L2 normalization accepted negative epsilon");
#endif
    std::vector<float> rope_input{1, 2, 3, 4, 5, 6, 7, 8}, sine{0, 0, 1, 1},
        cosine{1, 1, 0, 0};
    std::vector<float> rope_out(8, -99);
    std::vector<int64_t> positions{0, 1};
    SeparateTableRope::Call(
        handle, config<SeparateTableRope>(), view(rope_input.data(), {2, 1, 4}),
        view(positions.data(), {2}, DataType::kInt64),
        view(sine.data(), {2, 2}), view(cosine.data(), {2, 2}), true,
        view(rope_out.data(), {2, 1, 4}));
    equal(rope_out, {1, 2, 3, 4, -7, -8, 5, 6}, "separate_table_rope");
#if __has_include(<infini/ops/contracts/separate_table_rope.h>)
    functional::separate_table_rope(Context(cpu), view(rope_input.data(), {2, 1, 4}),
        view(positions.data(), {2}, DataType::kInt64), view(sine.data(), {2, 2}),
        view(cosine.data(), {2, 2}), view(rope_out.data(), {2, 1, 4}), {false});
    equal(rope_out, {1, 2, 3, 4, -6, 5, -8, 7}, "modern_separate_table_rope");
    if (sdk::global_registry().can_prepare<contracts::SeparateTableRope>(Context(cpu),
            {view(rope_input.data(), {2, 1, 4}), view(positions.data(), {2}, DataType::kInt64),
             view(sine.data(), {2, 2}), view(cosine.data(), {2, 2}),
             view(rope_input.data(), {2, 1, 4})}, {}))
      throw std::runtime_error("modern separate-table RoPE accepted output alias");
#endif
    // The new functional entry remains installed alongside the legacy API.
#if defined(INFINIOPS_TEST_FUNCTIONAL)
    functional::add(Context(cpu), x, y, z);
    equal(out, {6, 8, 10, 12}, "functional_add");
    const functional::AddArgs tensor_args{x, y, z};
    auto bundled = functional::prepare_add_args(Context(cpu), tensor_args);
    bundled.run(Context(cpu), tensor_args);
    equal(out, {6, 8, 10, 12}, "functional_add_argument_bundle_plan");
    functional::add_args(Context(cpu), tensor_args);
    equal(out, {6, 8, 10, 12}, "functional_add_argument_bundle_call");
#endif
    std::cout << "PASS native_cpu_operators=13\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

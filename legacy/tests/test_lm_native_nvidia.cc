// Public installed-SDK numerical cases; reusable CUDA/oracle helpers stay
// separate.
#include "lm_nvidia_fixture.h"
#if __has_include(<infini/ops/contracts/cat.h>)
#include <infini/ops/contracts/cat.h>
#define INFINIOPS_TEST_MODERN_CAT 1
#endif
#if __has_include(<infini/ops/contracts/topk_softmax.h>)
#include <infini/ops/contracts/topk_softmax.h>
#include <infini/ops/contracts/topk_sigmoid.h>
#define INFINIOPS_TEST_MODERN_MOE_TOPK 1
#endif
#if __has_include(<infini/ops/contracts/i8_gemm.h>)
#include <infini/ops/contracts/i8_gemm.h>
#define INFINIOPS_TEST_MODERN_I8_GEMM 1
#endif
#if __has_include(<infini/ops/contracts/per_tensor_quant_i8.h>)
#include <infini/ops/contracts/per_tensor_quant_i8.h>
#include <infini/ops/contracts/per_tensor_dequant_i8.h>
#include <infini/ops/contracts/per_channel_quant_i8.h>
#define INFINIOPS_TEST_MODERN_QUANT_I8 1
#endif
#if __has_include(<infini/ops/contracts/mrope.h>)
#include <infini/ops/contracts/mrope.h>
#define INFINIOPS_TEST_MODERN_MROPE 1
#endif
#if __has_include(<infini/ops/contracts/rotary_embedding.h>)
#include <infini/ops/contracts/rotary_embedding.h>
#include <infini/ops/contracts/separate_table_rope.h>
#define INFINIOPS_TEST_MODERN_ROPE 1
#endif
#if __has_include(<infini/ops/contracts/fused_add_rms_norm.h>)
#include <infini/ops/contracts/fused_add_rms_norm.h>
#define INFINIOPS_TEST_MODERN_FUSED_ADD_RMS 1
#endif
#if __has_include(<infini/ops/contracts/layer_norm.h>)
#include <infini/ops/contracts/layer_norm.h>
#define INFINIOPS_TEST_MODERN_LAYER_NORM 1
#endif
#if __has_include(<infini/ops/contracts/sum.h>)
#include <infini/ops/contracts/sum.h>
#define INFINIOPS_TEST_MODERN_SUM 1
#endif
#if __has_include(<infini/ops/contracts/take.h>)
#include <infini/ops/contracts/take.h>
#define INFINIOPS_TEST_MODERN_TAKE 1
#endif
#if __has_include(<infini/ops/contracts/tril.h>)
#include <infini/ops/contracts/tril.h>
#include <infini/ops/contracts/triu.h>
#define INFINIOPS_TEST_MODERN_TRIANGULAR 1
#endif
#if __has_include(<infini/ops/contracts/argmax.h>)
#include <infini/ops/contracts/argmax.h>
#define INFINIOPS_TEST_MODERN_ARGMAX 1
#endif
#if __has_include(<infini/ops/contracts/gelu.h>)
#include <infini/ops/contracts/gelu.h>
#define INFINIOPS_TEST_MODERN_GELU 1
#endif
#if __has_include(<infini/ops/contracts/quick_gelu.h>)
#include <infini/ops/contracts/quick_gelu.h>
#define INFINIOPS_TEST_MODERN_QUICK_GELU 1
#endif
#if __has_include(<infini/ops/contracts/copy.h>)
#include <infini/ops/contracts/copy.h>
#define INFINIOPS_TEST_MODERN_COPY 1
#endif
#if __has_include(<infini/ops/contracts/mul_scalar.h>)
#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/mul_scalar.h>
#define INFINIOPS_TEST_MODERN_MUL 1
#endif
#if __has_include(<infini/ops/contracts/gemm.h>)
#include <infini/ops/contracts/gemm.h>
#define INFINIOPS_TEST_MODERN_GEMM 1
#endif
#if __has_include(<infini/ops/contracts/embedding.h>)
#include <infini/ops/contracts/embedding.h>
#define INFINIOPS_TEST_MODERN_EMBEDDING 1
#endif
#if __has_include(<infini/ops/contracts/fill.h>)
#include <infini/ops/contracts/fill.h>
#define INFINIOPS_TEST_MODERN_FILL 1
#endif
#if __has_include(<infini/ops/contracts/cast.h>)
#include <infini/ops/contracts/cast.h>
#define INFINIOPS_TEST_MODERN_CAST 1
#endif
#if __has_include(<infini/ops/contracts/relu.h>)
#include <infini/ops/contracts/relu.h>
#define INFINIOPS_TEST_MODERN_RELU 1
#endif
#if __has_include(<infini/ops/contracts/silu.h>)
#include <infini/ops/contracts/silu.h>
#define INFINIOPS_TEST_MODERN_SILU 1
#endif
#if __has_include(<infini/ops/contracts/silu_and_mul.h>)
#include <infini/ops/contracts/silu_and_mul.h>
#define INFINIOPS_TEST_MODERN_SILU_AND_MUL 1
#endif

using namespace infini::ops;
using namespace lm_nvidia_test;
namespace {

void elementary(Suite &suite) {
  auto &s = suite.stream;
  const std::vector<float> a{1, -2, 3, 4, -5, 6}, b{2, 3, -4, 5, 6, -7};
  suite.run("copy", [&] {
    Buffer<float> x(s, a), out(s, a.size());
    both<Copy>(
        s, [&] { out.poison(); },
        [&] {
          expect(out, a, "copy");
          expect(x, a, "copy input");
        },
        x.view({2, 3}), true, out.view({2, 3}));
    // Non-contiguous read and broadcast are actual view domains used by LM.
    const std::vector<float> transposed{1, 4, -2, -5, 3, 6};
    both<Copy>(
        s, [&] { out.poison(); },
        [&] { expect(out, transposed, "copy transpose"); },
        x.strided({3, 2}, {1, 3}), true, out.view({3, 2}));
#if defined(INFINIOPS_TEST_MODERN_COPY)
    auto input = x.strided({3, 2}, {1, 3});
    Context context(input.device());
    context.stream = s.value;
    functional::copy(context, input, input);
    expect(x, a, "modern Copy exact view is a no-op");
#endif
  });
  suite.run("fill", [&] {
    Buffer<float> x(s, a), out(s, a.size());
    both<Fill>(
        s, [&] { out.poison(); },
        [&] {
          expect(out, std::vector<float>(a.size(), 2.5f), "fill");
          expect(x, a, "fill input");
        },
        x.view({2, 3}), 2.5, out.view({2, 3}));
#if defined(INFINIOPS_TEST_MODERN_FILL)
    auto output = out.view({2, 3});
    Context context(output.device());
    context.stream = s.value;
    out.poison();
    auto plan = functional::prepare_fill(context, output, {-1.25});
    require(plan.capture_safe(), "prepared NVIDIA Fill lost capture capability");
    plan.run(context, {output});
    expect(out, std::vector<float>(a.size(), -1.25f), "modern prepared Fill");
    require(!Fill::CanMake(configuration<Fill>(), x.view({2, 3}), x.view({2, 3}), output),
            "frozen NVIDIA Fill gained a Tensor-valued overload");
#endif
  });
  suite.run("cast", [&] {
    Buffer<float> x(s, a);
    Buffer<int32_t> unsupported(s, a.size());
    require(!Cast::CanMake(configuration<Cast>(), x.view({2, 3}),
                           unsupported.view({2, 3})),
            "original NVIDIA Cast must not gain an integer conversion path");
    Buffer<__half> fp16(s, a.size());
    Buffer<__nv_bfloat16> bf16(s, a.size());
    std::vector<float> half_expected, bf_expected;
    for (float value : a) {
      half_expected.push_back(static_cast<float>(static_cast<__half>(value)));
      bf_expected.push_back(
          static_cast<float>(static_cast<__nv_bfloat16>(value)));
    }
    both<Cast>(
        s, [&] { fp16.poison(); },
        [&] {
          expect(fp16, half_expected, "cast FP16", 0, 0);
          expect(x, a, "cast input");
        },
        x.view({2, 3}), fp16.view({2, 3}));
    both<Cast>(
        s, [&] { bf16.poison(); },
        [&] {
          expect(bf16, bf_expected, "cast BF16", 0, 0);
          expect(x, a, "cast input");
        },
        x.view({2, 3}), bf16.view({2, 3}));
#if defined(INFINIOPS_TEST_MODERN_CAST)
    auto input = x.view({2, 3});
    auto output = bf16.view({2, 3});
    Context context(input.device());
    context.stream = s.value;
    const auto &registry = sdk::global_registry();
    require(!registry.can_prepare<contracts::Cast>(
                context, {input, unsupported.view({2, 3})}, {}),
            "modern NVIDIA Cast accepted an unavailable dtype pair");
    require(!registry.can_prepare<contracts::Cast>(
                context, {input, bf16.view({6})}, {}),
            "modern NVIDIA Cast accepted an unavailable reshape");
    bf16.poison();
    functional::cast(context, input, output);
    expect(bf16, bf_expected, "modern cast BF16", 0, 0);
#endif
  });
  suite.run("add", [&] {
    Buffer<float> x(s, a), y(s, b), out(s, a.size());
    std::vector<float> reference(a.size());
    for (std::size_t i = 0; i < a.size(); ++i)
      reference[i] = a[i] + 2.f * b[i];
    both<Add>(
        s, [&] { out.poison(); },
        [&] {
          expect(out, reference, "add");
          expect(x, a, "add input");
          expect(y, b, "add other");
        },
        x.view({2, 3}), y.view({2, 3}), 2.0, out.view({2, 3}));
    // Legal exact output alias; restore mutated input for every invocation.
    both<Add>(
        s, [&] { x.upload(a); }, [&] { expect(x, reference, "add alias"); },
        x.view({2, 3}), y.view({2, 3}), 2.0, x.view({2, 3}));
    const std::vector<float> row{1, 2, 3};
    Buffer<float> broadcast(s, row);
    for (std::size_t i = 0; i < a.size(); ++i)
      reference[i] = a[i] + row[i % 3];
    both<Add>(
        s,
        [&] {
          x.upload(a);
          out.poison();
        },
        [&] { expect(out, reference, "add broadcast"); }, x.view({2, 3}),
        broadcast.view({3}), 1.0, out.view({2, 3}));
  });
  suite.run("mul", [&] {
    Buffer<float> x(s, a), y(s, b), out(s, a.size());
    std::vector<float> reference(a.size());
    for (std::size_t i = 0; i < a.size(); ++i)
      reference[i] = a[i] * b[i];
    both<Mul>(
        s, [&] { out.poison(); }, [&] { expect(out, reference, "mul tensor"); },
        x.view({2, 3}), y.view({2, 3}), out.view({2, 3}));
#if defined(INFINIOPS_TEST_MODERN_MUL)
    auto lhs = x.view({2, 3});
    auto rhs = y.view({2, 3});
    auto dst = out.view({2, 3});
    Context context(lhs.device());
    context.stream = s.value;
    out.poison();
    auto tensor_plan = functional::prepare_mul(context, lhs, rhs, dst);
    require(tensor_plan.capture_safe(), "modern tensor Mul lost capture capability");
    tensor_plan.run(context, {lhs, rhs, dst});
    expect(out, reference, "modern tensor Mul");
#endif
    for (std::size_t i = 0; i < a.size(); ++i)
      reference[i] = a[i] * -0.5f;
    both<Mul>(
        s, [&] { out.poison(); },
        [&] {
          expect(out, reference, "mul scalar");
          expect(x, a, "mul input");
        },
        x.view({2, 3}), -0.5, out.view({2, 3}));
#if defined(INFINIOPS_TEST_MODERN_MUL)
    auto scalar_plan = functional::prepare_mul_scalar(context, lhs, dst, {-0.5});
    require(scalar_plan.capture_safe(), "modern scalar Mul lost capture capability");
    scalar_plan.run(context, {lhs, lhs});
    expect(x, reference, "modern scalar Mul exact alias");
    Buffer<__half> half_input(s, std::vector<float>{1.5f, -1.5f});
    Buffer<__half> half_out(s, 2);
    functional::mul_scalar(context, half_input.view({2}), half_out.view({2}), {1.0004});
    expect(half_out, std::vector<float>{1.5f, -1.5f}, "modern scalar Mul rounds alpha first", 0, 0);
#endif
  });
  suite.run("cat", [&] {
    Buffer<float> x(s, a), y(s, b), out(s, a.size() + b.size());
    std::vector<float> reference;
    for (int row = 0; row < 2; ++row) {
      reference.insert(reference.end(), a.begin() + row * 3,
                       a.begin() + (row + 1) * 3);
      reference.insert(reference.end(), b.begin() + row * 3,
                       b.begin() + (row + 1) * 3);
    }
    both<Cat>(
        s, [&] { out.poison(); }, [&] { expect(out, reference, "cat"); },
        std::vector<Tensor>{x.view({2, 3}), y.view({2, 3})}, int64_t{-1},
        out.view({2, 6}));
    struct CatHandle final : Handle {
      std::shared_ptr<int> calls, fail_at;
      CatHandle(std::shared_ptr<int> count, std::shared_ptr<int> fail)
          : calls(std::move(count)), fail_at(std::move(fail)) {}
      std::unique_ptr<Handle> Clone() const override {
        if (++*calls == *fail_at) throw std::runtime_error("Cat child Clone sentinel");
        return std::make_unique<CatHandle>(*this);
      }
    };
    auto calls = std::make_shared<int>(0), fail_at = std::make_shared<int>(0);
    CatHandle owner(calls, fail_at);
    owner.set_stream(s.value);
    const std::vector<Tensor> legacy_inputs{x.view({2, 3}), y.view({2, 3})};
    auto legacy = Cat::Make(configuration<Cat>(), legacy_inputs, int64_t{-1}, out.view({2, 6}));
    (*legacy)(owner, legacy_inputs, int64_t{-1}, out.view({2, 6}));
    require(*calls == 3, "Cat changed parent/child Handle Clone protocol");
    expect(out, reference, "Cat inherited Handle composition");
    *calls = 0;
    *fail_at = 2;
    out.poison();
    bool clone_failed = false;
    try { (*legacy)(owner, legacy_inputs, int64_t{-1}, out.view({2, 6})); }
    catch (const std::runtime_error &error) {
      clone_failed = std::string(error.what()) == "Cat child Clone sentinel";
    }
    require(clone_failed, "Cat did not propagate child Handle Clone failure");
    for (float value : out.download()) require(std::isnan(value), "Cat wrote before first child Clone failure");
    *calls = 0;
    *fail_at = 0;
    (*legacy)(owner, legacy_inputs, int64_t{-1}, out.view({2, 6}));
    require(*calls == 3, "Cat Clone failure changed the following invocation");
    expect(out, reference, "Cat recovery after Clone failure");
#ifdef INFINIOPS_TEST_MODERN_CAT
    Context context(x.view({2, 3}).device());
    context.stream = s.value;
    const std::vector<Tensor> inputs{x.view({2, 3}), y.view({2, 3})};
    auto plan = functional::prepare_cat(context, inputs, out.view({2, 6}), {-1});
    require(plan.capture_safe(), "Cat typed children lost capture eligibility");
    out.poison();
    plan.run(context, {inputs, out.view({2, 6})});
    expect(out, reference, "modern Cat typed Copy composition");
    out.poison();
    capture_and_replay(s, [&] { plan.run(context, {inputs, out.view({2, 6})}); }, [&] {
      for (float value : out.download()) require(std::isnan(value), "capture executed Cat children");
    }, [&] { expect(out, reference, "modern Cat Copy children graph replay"); });
    out.poison();
    bool rejected = false;
    try { plan.run(context, {{inputs[0]}, out.view({2, 6})}); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "Cat accepted changed list arity");
    for (float value : out.download()) require(std::isnan(value), "Cat submitted before list rejection");
    std::vector<float> axis0_reference = a;
    axis0_reference.insert(axis0_reference.end(), b.begin(), b.end());
    auto fast = functional::prepare_cat(context, inputs, out.view({4, 3}), {0});
    require(fast.capture_safe(), "Cat byte fast path lost capture eligibility");
    fast.run(context, {inputs, out.view({4, 3})});
    expect(out, axis0_reference, "modern Cat original byte kernel");
#endif
  });
}

void matrix_and_norms(Suite &suite) {
  auto &s = suite.stream;
  suite.run("gemm", [&] {
    const std::vector<float> a{1, 2, -1, 3, 0, 2}, b{2, 1, -1, 3, 4, -2};
    Buffer<float> x(s, a), y(s, b), out(s, 4);
    std::vector<float> reference(4, 0);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        for (int k = 0; k < 3; ++k)
          reference[i * 2 + j] += a[i * 3 + k] * b[k * 2 + j];
    both<Gemm>(
        s, [&] { out.poison(); },
        [&] {
          expect(out, reference, "gemm");
          expect(x, a, "gemm a");
          expect(y, b, "gemm b");
        },
        x.view({2, 3}), y.view({3, 2}), out.view({2, 2}));
#if defined(INFINIOPS_TEST_MODERN_GEMM)
    auto a_view = x.view({2, 3});
    auto b_view = y.view({3, 2});
    auto result = out.view({2, 2});
    Context context(a_view.device());
    context.stream = s.value;
    functional::GemmAttrs full;
    full.full_fp32 = true;
    auto prepared = functional::prepare_gemm(context, a_view, b_view, result, full);
    require(prepared.capture_safe(), "modern FullFp32 GEMM lost capture capability");
    out.poison();
    prepared.run(context, {a_view, b_view, result});
    expect(out, reference, "modern FullFp32 GEMM");
#endif
  });
  suite.run("embedding", [&] {
    const std::vector<float> weights{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::vector<int64_t> ids{3, 0, 2};
    std::vector<float> reference;
    for (auto id : ids)
      reference.insert(reference.end(), weights.begin() + id * 3,
                       weights.begin() + (id + 1) * 3);
    Buffer<float> w(s, weights), out(s, reference.size());
    Buffer<int64_t> indices(s, ids);
    both<Embedding>(
        s, [&] { out.poison(); },
        [&] {
          expect(out, reference, "embedding");
          expect(w, weights, "embedding weight");
        },
        indices.view({3}), w.view({4, 3}), out.view({3, 3}));
#if defined(INFINIOPS_TEST_MODERN_EMBEDDING)
    auto input = indices.view({3});
    auto weight = w.view({4, 3});
    auto output = out.view({3, 3});
    Context context(input.device());
    context.stream = s.value;
    auto plan = functional::prepare_embedding(context, input, weight, output);
    require(plan.capture_safe(), "plain NVIDIA Embedding lost capture capability");
    out.poison();
    plan.run(context, {input, weight, output});
    expect(out, reference, "modern prepared Embedding");

    Buffer<float> renorm_weight(s, std::vector<float>{3, 4, 8, 15});
    Buffer<float> renorm_output(s, 2);
    Buffer<int64_t> renorm_indices(s, std::vector<int64_t>{0});
    auto ri = renorm_indices.view({1});
    auto rw = renorm_weight.view({2, 2});
    auto ro = renorm_output.view({1, 2});
    functional::EmbeddingAttrs attrs;
    attrs.max_norm = 2.5;
    auto renorm_plan = functional::prepare_embedding(context, ri, rw, ro, attrs);
    require(!renorm_plan.capture_safe(), "NVIDIA Embedding renorm became capture eligible");
    renorm_plan.run(context, {ri, rw, ro});
    expect(renorm_output, std::vector<float>{1.5f, 2}, "modern Embedding renorm output");
    expect(renorm_weight, std::vector<float>{1.5f, 2, 8, 15}, "modern Embedding renorm weights");
#endif
  });
  const std::vector<float> data{1, -2, 3, 4, -2, 1, 2, -3},
      weights{1, 2, .5f, 1.5f};
  const float eps = 1e-5f;
  auto rms = [&](const std::vector<float> &x) {
    std::vector<float> out(x.size());
    for (int row = 0; row < 2; ++row) {
      double mean_square = 0;
      for (int col = 0; col < 4; ++col)
        mean_square += double(x[row * 4 + col]) * x[row * 4 + col] / 4;
      for (int col = 0; col < 4; ++col)
        out[row * 4 + col] =
            x[row * 4 + col] * weights[col] / std::sqrt(mean_square + eps);
    }
    return out;
  };
  suite.run("rms_norm", [&] {
    Buffer<float> x(s, data), w(s, weights), out(s, data.size());
    const auto reference = rms(data);
    both<RmsNorm>(
        s, [&] { out.poison(); },
        [&] {
          expect(out, reference, "rms norm");
          expect(x, data, "rms input");
        },
        x.view({2, 4}), w.view({4}), eps, out.view({2, 4}));
  });
  suite.run("fused_add_rms_norm", [&] {
    const std::vector<float> residual{.5f, 1, -.5f, 2, 1, -1, 2, .5f};
    std::vector<float> summed(data.size());
    for (std::size_t i = 0; i < data.size(); ++i)
      summed[i] = data[i] + residual[i];
    const auto reference = rms(summed);
    Buffer<float> x(s, data), r(s, residual), w(s, weights);
    both<FusedAddRmsNorm>(
        s,
        [&] {
          x.upload(data);
          r.upload(residual);
        },
        [&] {
          expect(x, reference, "fused norm");
          expect(r, summed, "fused residual");
          expect(w, weights, "fused weight");
        },
        x.view({2, 4}), r.view({2, 4}), std::optional<Tensor>{w.view({4})},
        eps);
#if defined(INFINIOPS_TEST_MODERN_FUSED_ADD_RMS)
    const auto src = x.view({2, 4}), res = r.view({2, 4});
    const std::optional<Tensor> weight{w.view({4})};
    Context context(src.device());
    context.stream = s.value;
    auto plan = functional::prepare_fused_add_rms_norm(context, src, res, weight, {eps});
    require(plan.capture_safe(), "modern fused residual RMS lost capture support");
    x.upload(data);
    r.upload(residual);
    plan.run(context, {src, res, weight});
    expect(x, reference, "modern fused normalized input");
    expect(r, summed, "modern fused updated residual");
    expect(w, weights, "modern fused immutable weight");
    require(!sdk::global_registry().can_prepare<contracts::FusedAddRmsNorm>(
                context, {src, src, weight}, {eps}),
            "modern fused residual RMS accepted coincident mutable buffers");
    bool rejected = false;
    try {
      plan.run(context, {src, res, std::nullopt});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "prepared fused residual RMS accepted a removed weight");
    expect(x, reference, "rejected fused call kept input");
    expect(r, summed, "rejected fused call kept residual");
#endif
  });
  suite.run("layer_norm", [&] {
    const std::vector<float> bias{.1f, -.2f, .3f, -.4f};
    std::vector<float> reference(data.size());
    for (int row = 0; row < 2; ++row) {
      double mean = 0, variance = 0;
      for (int col = 0; col < 4; ++col)
        mean += data[row * 4 + col] / 4.0;
      for (int col = 0; col < 4; ++col)
        variance += std::pow(data[row * 4 + col] - mean, 2) / 4.0;
      for (int col = 0; col < 4; ++col)
        reference[row * 4 + col] = (data[row * 4 + col] - mean) /
                                       std::sqrt(variance + eps) *
                                       weights[col] +
                                   bias[col];
    }
    Buffer<float> x(s, data), w(s, weights), b(s, bias), out(s, data.size());
    both<LayerNorm>(
        s, [&] { out.poison(); },
        [&] {
          expect(out, reference, "layer norm");
          expect(x, data, "layer input");
        },
        x.view({2, 4}), w.view({4}), std::optional<Tensor>{b.view({4})}, eps,
        out.view({2, 4}));
#if defined(INFINIOPS_TEST_MODERN_LAYER_NORM)
    const auto src = x.view({2, 4}), weight = w.view({4}), dst = out.view({2, 4});
    const std::optional<Tensor> bias_input{b.view({4})};
    Context context(src.device());
    context.stream = s.value;
    auto plan = functional::prepare_layer_norm(context, src, weight, bias_input, dst, {eps});
    require(plan.capture_safe(), "modern LayerNorm lost capture support");
    out.poison();
    plan.run(context, {src, weight, bias_input, dst});
    expect(out, reference, "modern biased LayerNorm");
    bool rejected = false;
    try {
      plan.run(context, {src, weight, std::nullopt, dst});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "LayerNorm plan accepted a removed bias");
    std::vector<float> unbiased = reference;
    for (std::size_t i = 0; i < unbiased.size(); ++i)
      unbiased[i] -= bias[i % bias.size()];
    functional::layer_norm(context, src, weight, std::nullopt, src, {eps});
    expect(x, unbiased, "modern unbiased exact-alias LayerNorm");
#endif
  });
}

template <class Key, class Function>
void unary(Suite &suite, const char *name, Function function) {
  suite.run(name, [&] {
    auto &s = suite.stream;
    const std::vector<float> input{-3, -1, 0, .5f, 1, 3};
    std::vector<float> reference;
    for (float value : input)
      reference.push_back(function(double(value)));
    Buffer<float> x(s, input), out(s, input.size());
    both<Key>(
        s, [&] { out.poison(); },
        [&] {
          expect(out, reference, name);
          expect(x, input, "unary input");
        },
        x.view({2, 3}), out.view({2, 3}));
#if defined(INFINIOPS_TEST_MODERN_SILU)
    if constexpr (std::is_same_v<Key, Silu>) {
      auto src = x.view({2, 3});
      auto dst = out.view({2, 3});
      Context context(src.device());
      context.stream = s.value;
      out.poison();
      functional::silu(context, src, dst);
      expect(out, reference, "modern SiLU");
      out.poison();
      auto plan = functional::prepare_silu(context, src, dst);
      require(plan.capture_safe(), "prepared NVIDIA SiLU lost capture capability");
      plan.run(context, {src, dst});
      expect(out, reference, "modern prepared SiLU");
    }
#endif
  });
}

#if defined(INFINIOPS_TEST_MODERN_QUICK_GELU)
template <class T>
void check_quick_gelu_inplace(Stream &stream) {
  const std::vector<float> input{-3, -1.25f, 0, .125f, 1, 3};
  Buffer<T> x(stream, input), old_out(stream, input.size());
  auto src = x.view({2, 3});
  auto dst = old_out.view({2, 3});
  Handle handle;
  handle.set_stream(stream.value);
  QuickGelu::Call(handle, configuration<QuickGelu>(), src, dst);
  const auto reference = old_out.download_floats();
  Context context(src.device());
  context.stream = stream.value;
  auto plan = functional::prepare_quick_gelu(context, src, src);
  require(plan.capture_safe(), "prepared QuickGelu lost capture support");
  plan.run(context, {src, src});
  require(x.download_floats() == reference,
          "modern exact-alias QuickGelu changed reduced dtype rounding");
}
#endif

void activations(Suite &suite) {
  unary<Relu>(suite, "relu", [](double x) { return std::max(x, 0.0); });
#if defined(INFINIOPS_TEST_MODERN_RELU)
  suite.run("modern_relu_partial_overlap", [&] {
    auto &s = suite.stream;
    const std::vector<int32_t> data{-3, 7, -2, 5, 99};
    Buffer<int32_t> values(s, data);
    auto storage = values.view({5});
    auto *base = static_cast<int32_t *>(storage.data());
    const Tensor input(base, {4}, DataType::kInt32, storage.device());
    const Tensor output(base + 1, {4}, DataType::kInt32, storage.device());
    Context context(storage.device());
    context.stream = s.value;
    auto plan = functional::prepare_relu(context, input, output);
    require(!plan.capture_safe(), "ReLU overlap staging is outside device capture");
    plan.run(context, {input, output});
    require(values.download() == std::vector<int32_t>{-3, 0, 7, 0, 5},
            "modern NVIDIA ReLU changed partially overlapping input semantics");
  });
#endif
  unary<Sigmoid>(suite, "sigmoid",
                 [](double x) { return 1.0 / (1.0 + std::exp(-x)); });
  unary<Silu>(suite, "silu", [](double x) { return x / (1.0 + std::exp(-x)); });
  unary<QuickGelu>(suite, "quick_gelu",
                   [](double x) { return x / (1.0 + std::exp(-1.702 * x)); });
#if defined(INFINIOPS_TEST_MODERN_QUICK_GELU)
  suite.run("modern_quick_gelu_reduced_inplace", [&] {
    check_quick_gelu_inplace<__half>(suite.stream);
    check_quick_gelu_inplace<__nv_bfloat16>(suite.stream);
  });
#endif
  suite.run("gelu", [&] {
    auto &s = suite.stream;
    const std::vector<float> input{-3, -1, 0, .5f, 1, 3};
    Buffer<float> x(s, input), out(s, input.size());
    for (const auto &mode : {std::string("none"), std::string("tanh")}) {
      std::vector<float> reference;
      for (double v : input)
        reference.push_back(
            mode == "none" ? .5 * v * (1 + std::erf(v / std::sqrt(2.0)))
                           : .5 * v *
                                 (1 + std::tanh(std::sqrt(2 / std::acos(-1.0)) *
                                                (v + .044715 * v * v * v))));
      both<Gelu>(
          s, [&] { out.poison(); }, [&] { expect(out, reference, "gelu"); },
          x.view({2, 3}), mode, out.view({2, 3}));
#if defined(INFINIOPS_TEST_MODERN_GELU)
      auto src = x.view({2, 3});
      auto dst = out.view({2, 3});
      Context context(src.device());
      context.stream = s.value;
      const bool tanh_approximation = mode == "tanh";
      out.poison();
      auto plan = functional::prepare_gelu(context, src, dst, {tanh_approximation});
      require(plan.capture_safe(), "prepared Gelu lost capture support");
      plan.run(context, {src, dst});
      expect(out, reference, "modern prepared Gelu");
      bool rejected = false;
      try {
        plan.run(context, {src, dst}, {!tanh_approximation});
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "prepared Gelu accepted a changed approximation mode");
#endif
    }
  });
  suite.run("silu_and_mul", [&] {
    auto &s = suite.stream;
    const std::vector<float> input{1, -2, 3, 4, -1, 2, -3, 4};
    std::vector<float> reference;
    for (int row = 0; row < 2; ++row)
      for (int col = 0; col < 2; ++col) {
        const double gate = input[row * 4 + col];
        reference.push_back(gate / (1 + std::exp(-gate)) *
                            input[row * 4 + col + 2]);
      }
    Buffer<float> x(s, input), out(s, reference.size());
    both<SiluAndMul>(
        s, [&] { out.poison(); },
        [&] { expect(out, reference, "silu and mul"); }, x.view({2, 4}),
        out.view({2, 2}));
#if defined(INFINIOPS_TEST_MODERN_SILU_AND_MUL)
    auto src = x.view({2, 4});
    auto dst = out.view({2, 2});
    Context context(src.device());
    context.stream = s.value;
    out.poison();
    auto plan = functional::prepare_silu_and_mul(context, src, dst);
    require(plan.capture_safe(), "prepared fused SiLU lost capture capability");
    plan.run(context, {src, dst});
    expect(out, reference, "modern prepared fused SiLU");
#endif
  });
}

void reductions_and_views(Suite &suite) {
  auto &s = suite.stream;
  const std::vector<float> input{1, 2, -1, 4, -2, 3, 5, 0};
  suite.run("softmax", [&] {
    std::vector<float> reference(input.size());
    for (int row = 0; row < 2; ++row) {
      double denominator = 0;
      const double maximum = *std::max_element(input.begin() + row * 4,
                                               input.begin() + (row + 1) * 4);
      for (int col = 0; col < 4; ++col)
        denominator += std::exp(input[row * 4 + col] - maximum);
      for (int col = 0; col < 4; ++col)
        reference[row * 4 + col] =
            std::exp(input[row * 4 + col] - maximum) / denominator;
    }
    Buffer<float> x(s, input), out(s, input.size());
    both<Softmax>(
        s, [&] { out.poison(); }, [&] { expect(out, reference, "softmax"); },
        x.view({2, 4}), int64_t{-1}, std::optional<DataType>{},
        out.view({2, 4}));
  });
  suite.run("sum", [&] {
    Buffer<float> x(s, input), out(s, 2);
    const std::vector<float> reference{
        std::accumulate(input.begin(), input.begin() + 4, 0.f),
        std::accumulate(input.begin() + 4, input.end(), 0.f)};
    // The fixed NVIDIA provider accepts a normalized, nonnegative single axis.
    both<Sum>(
        s, [&] { out.poison(); }, [&] { expect(out, reference, "sum"); },
        x.view({2, 4}),
        std::optional<std::vector<int64_t>>{std::vector<int64_t>{1}}, false,
        std::optional<DataType>{}, out.view({2}));
#if defined(INFINIOPS_TEST_MODERN_SUM)
    const auto src = x.view({2, 4}), dst = out.view({2});
    Context context(src.device());
    context.stream = s.value;
    auto plan = functional::prepare_sum(context, src, dst, {std::vector<int64_t>{1}, false});
    require(plan.capture_safe(), "modern Sum lost capture support");
    out.poison();
    plan.run(context, {src, dst});
    expect(out, reference, "modern prepared Sum");
    bool rejected = false;
    try {
      plan.run(context, {src, dst}, {std::vector<int64_t>{0}, false});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "prepared Sum accepted a changed dimension list");
    require(!sdk::global_registry().can_prepare<contracts::Sum>(
                context, {src, dst}, {std::vector<int64_t>{-1}, false}),
            "modern pinned Sum silently expanded the native axis domain");
#endif
  });
  suite.run("argmax", [&] {
    Buffer<float> x(s, input);
    Buffer<int64_t> out(s, 2);
    std::vector<int64_t> reference;
    for (int row = 0; row < 2; ++row)
      reference.push_back(std::max_element(input.begin() + row * 4,
                                           input.begin() + (row + 1) * 4) -
                          (input.begin() + row * 4));
    both<Argmax>(
        s, [&] { out.poison(); }, [&] { expect(out, reference, "argmax"); },
        x.view({2, 4}), std::optional<int64_t>{1}, false, out.view({2}));
#if defined(INFINIOPS_TEST_MODERN_ARGMAX)
    constexpr std::size_t width = 4097;
    std::vector<float> wide_input(2 * width, -33.0f);
    wide_input[2050] = std::numeric_limits<float>::quiet_NaN();
    wide_input[4096] = wide_input[2050];
    wide_input[2 * width - 1] = 27.f;
    Buffer<float> wide(s, wide_input);
    auto src = wide.view({2, width});
    auto dst = out.view({2});
    Context context(src.device());
    context.stream = s.value;
    auto plan = functional::prepare_argmax(context, src, dst, {1, false});
    require(plan.capture_safe() && plan.workspace_size_in_bytes() > 0,
            "wide Argmax lost capture or workspace protocol");
    out.poison();
    bool rejected = false;
    try {
      plan.run(context, {src, dst});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected && out.download() == std::vector<int64_t>{-1, -1},
            "Argmax with missing workspace must reject before writing");
    Storage workspace(plan.workspace_size_in_bytes());
    context.workspace = workspace.data;
    context.workspace_size_in_bytes = workspace.bytes;
    plan.run(context, {src, dst});
    require(out.download() == std::vector<int64_t>{2050, 4096},
            "modern wide Argmax index or NaN tie behavior changed");
#endif
  });
  suite.run("take", [&] {
    const std::vector<int64_t> indices{6, 0, -1, 2};
    std::vector<float> reference;
    for (auto index : indices)
      reference.push_back(input[index < 0 ? input.size() + index : index]);
    Buffer<float> x(s, input), out(s, indices.size());
    Buffer<int64_t> i(s, indices);
    both<Take>(
        s, [&] { out.poison(); }, [&] { expect(out, reference, "take"); },
        x.view({2, 4}), i.view({2, 2}), out.view({2, 2}));
#if defined(INFINIOPS_TEST_MODERN_TAKE)
    const auto src = x.view({2, 4}), ids = i.view({2, 2}), dst = out.view({2, 2});
    Context context(src.device());
    context.stream = s.value;
    auto plan = functional::prepare_take(context, src, ids, dst);
    require(plan.capture_safe(), "modern Take lost capture support");
    out.poison();
    plan.run(context, {src, ids, dst});
    expect(out, reference, "modern prepared Take");
    Buffer<float> alternate(s, std::vector<float>{8, 7, 6, 5, 4, 3, 2, 1});
    plan.run(context, {alternate.view({2, 4}), ids, dst});
    expect(out, std::vector<float>{2, 8, 1, 6}, "modern Take address rebind");
#endif
  });
  const std::vector<float> square{1, 2, 3, 4, 5, 6, 7, 8, 9};
  suite.run("tril", [&] {
    std::vector<float> reference(9, 0);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j <= i; ++j)
        reference[i * 3 + j] = square[i * 3 + j];
    Buffer<float> x(s, square), out(s, 9);
    both<Tril>(
        s, [&] { out.poison(); }, [&] { expect(out, reference, "tril"); },
        x.view({3, 3}), int64_t{0}, out.view({3, 3}));
#if defined(INFINIOPS_TEST_MODERN_TRIANGULAR)
    auto src = x.view({3, 3});
    Context context(src.device());
    context.stream = s.value;
    auto plan = functional::prepare_tril(context, src, src);
    require(plan.capture_safe(), "modern Tril lost capture support");
    plan.run(context, {src, src});
    expect(x, reference, "modern exact-alias Tril");
#endif
  });
  suite.run("triu", [&] {
    std::vector<float> reference(9, 0);
    for (int i = 0; i < 3; ++i)
      for (int j = i + 1; j < 3; ++j)
        reference[i * 3 + j] = square[i * 3 + j];
    Buffer<float> x(s, square), out(s, 9);
    both<Triu>(
        s, [&] { out.poison(); }, [&] { expect(out, reference, "triu"); },
        x.view({3, 3}), int64_t{1}, out.view({3, 3}));
#if defined(INFINIOPS_TEST_MODERN_TRIANGULAR)
    auto src = x.view({3, 3});
    Context context(src.device());
    context.stream = s.value;
    functional::triu(context, src, src, {1});
    expect(x, reference, "modern exact-alias Triu");
#endif
  });
  suite.run("pad", [&] {
    std::vector<float> reference(4 * 7, -2.f);
    for (int row = 0; row < 2; ++row)
      for (int col = 0; col < 4; ++col)
        reference[(row + 1) * 7 + col + 1] = input[row * 4 + col];
    Buffer<float> x(s, input), out(s, reference.size());
    both<Pad>(
        s, [&] { out.poison(); }, [&] { expect(out, reference, "pad"); },
        x.view({2, 4}), std::vector<int64_t>{1, 2, 1, 1},
        std::string("constant"), std::optional<double>{-2.0}, out.view({4, 7}));
  });
}

std::vector<float> rotate(const std::vector<float> &input, bool neox) {
  // Token 0 uses cos=1/sin=0; token 1 cos=0/sin=1, independently by head.
  auto result = input;
  const std::size_t width = input.size() / 2;
  for (std::size_t h = 0; h < width; h += 4)
    for (std::size_t pair = 0; pair < 2; ++pair) {
      const auto first = width + h + (neox ? pair : pair * 2),
                 second = first + (neox ? 2 : 1);
      result[first] = -input[second];
      result[second] = input[first];
    }
  return result;
}
void ropes(Suite &suite) {
  auto &s = suite.stream;
  const std::vector<float> input{1, 2, 3, 4, 5, 6, 7, 8},
      key{2, 3, 4, 5, 6, 7, 8, 9};
  const std::vector<int64_t> positions{0, 1};
  const std::vector<float> sin{0, 0, 1, 1}, cos{1, 1, 0, 0},
      cache{1, 1, 0, 0, 0, 0, 1, 1};
  suite.run("separate_table_rope", [&] {
    Buffer<float> x(s, input), sine(s, sin), cosine(s, cos),
        out(s, input.size());
    Buffer<int64_t> p(s, positions);
    for (bool neox : {true, false}) {
      const auto reference = rotate(input, neox);
      both<SeparateTableRope>(
          s, [&] { out.poison(); },
          [&] {
            expect(out, reference, "separate rope");
            expect(x, input, "rope input");
          },
          x.view({2, 1, 4}), p.view({2}), sine.view({2, 2}),
          cosine.view({2, 2}), neox, out.view({2, 1, 4}));
#if defined(INFINIOPS_TEST_MODERN_ROPE)
      Context context(x.view({2, 1, 4}).device());
      context.stream = s.value;
      out.poison();
      functional::separate_table_rope(context, x.view({2, 1, 4}), p.view({2}),
          sine.view({2, 2}), cosine.view({2, 2}), out.view({2, 1, 4}), {neox});
      expect(out, reference, "modern separate-table RoPE");
#endif
    }
  });
  suite.run("rotary_embedding", [&] {
    Buffer<float> q(s, input), k(s, key), cs(s, cache);
    Buffer<int64_t> p(s, positions);
    for (bool neox : {true, false}) {
      const auto qref = rotate(input, neox), kref = rotate(key, neox);
      both<RotaryEmbedding>(
          s,
          [&] {
            q.upload(input);
            k.upload(key);
          },
          [&] {
            expect(q, qref, "rotary q");
            expect(k, kref, "rotary k");
          },
          p.view({2}), q.view({2, 4}), std::optional<Tensor>{k.view({2, 4})},
          cs.view({2, 4}), int64_t{4}, neox, int64_t{0}, false);
#if defined(INFINIOPS_TEST_MODERN_ROPE)
      const auto pv = p.view({2}), qv = q.view({2, 4}), cv = cs.view({2, 4});
      const std::optional<Tensor> kv{k.view({2, 4})};
      Context context(qv.device());
      context.stream = s.value;
      auto plan = functional::prepare_rotary_embedding(context, pv, qv, kv, cv, {4, neox});
      require(plan.capture_safe(), "packed rotary lost capture support");
      q.upload(input);
      k.upload(key);
      plan.run(context, {pv, qv, kv, cv});
      expect(q, qref, "modern packed query rotation");
      expect(k, kref, "modern packed key rotation");
      bool rejected = false;
      try { plan.run(context, {pv, qv, std::nullopt, cv}); }
      catch (const std::invalid_argument &) { rejected = true; }
      require(rejected, "packed rotary plan accepted changed key presence");
#endif
    }
  });
  suite.run("mrope", [&] {
    std::vector<float> qdata(24), kdata(24);
    for (int i = 0; i < 24; ++i) {
      qdata[i] = float(i + 1);
      kdata[i] = float(30 - i);
    }
    // Three different position rows distinguish contiguous sections from
    // temporal/spatial interleaving. Both use first-half/second-half pairing.
    const std::vector<int64_t> axes_positions{0, 1, 1, 0, 1, 1};
    const std::vector<float> sine_table{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1};
    const std::vector<float> cosine_table{1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0};
    Buffer<float> q(s, qdata), k(s, kdata), sine(s, sine_table),
        cosine(s, cosine_table), qo(s, 24), ko(s, 24);
    Buffer<int64_t> p(s, axes_positions);
    for (bool interleaved : {false, true}) {
      const std::vector<int> axes = interleaved
                                        ? std::vector<int>{0, 1, 2, 0, 1, 2}
                                        : std::vector<int>{0, 0, 1, 1, 2, 2};
      auto reference = [&](const std::vector<float> &data) {
        auto out = data;
        for (int row = 0; row < 2; ++row)
          for (int pair = 0; pair < 6; ++pair)
            if (axes_positions[axes[pair] * 2 + row] == 1) {
              out[row * 12 + pair] = -data[row * 12 + pair + 6];
              out[row * 12 + pair + 6] = data[row * 12 + pair];
            }
        return out;
      };
      const auto qref = reference(qdata), kref = reference(kdata);
      both<Mrope>(
          s,
          [&] {
            qo.poison();
            ko.poison();
          },
          [&] {
            expect(qo, qref, "mrope q");
            expect(ko, kref, "mrope k");
            expect(q, qdata, "mrope input");
          },
          q.view({2, 12}), k.view({2, 12}), cosine.view({2, 6}),
          sine.view({2, 6}), p.view({3, 2}), 12, 12, 2, 2, 2, interleaved,
          qo.view({2, 12}), ko.view({2, 12}));
#if defined(INFINIOPS_TEST_MODERN_MROPE)
      const auto qv = q.view({2, 12}), kv = k.view({2, 12});
      const auto cv = cosine.view({2, 6}), sv = sine.view({2, 6}), pv = p.view({3, 2});
      const auto qout = qo.view({2, 12}), kout = ko.view({2, 12});
      Context context(qv.device());
      context.stream = s.value;
      auto plan = functional::prepare_mrope(context, qv, kv, cv, sv, pv, qout, kout,
                                           {12, 12, 2, 2, 2, interleaved});
      require(!plan.capture_safe(), "MRoPE changed the pinned host replay qualification");
      qo.poison();
      ko.poison();
      plan.run(context, {qv, kv, cv, sv, pv, qout, kout});
      expect(qo, qref, "modern MRoPE query output");
      expect(ko, kref, "modern MRoPE key output");
      plan.run(context, {qv, kv, cv, sv, pv, qv, kv});
      expect(q, qref, "modern MRoPE exact query alias");
      expect(k, kref, "modern MRoPE exact key alias");
      q.upload(qdata);
      k.upload(kdata);
#endif
    }
  });
}

std::vector<int8_t> quant_reference(const std::vector<float> &x, float scale) {
  std::vector<int8_t> out;
  for (float value : x) {
    const double rounded = std::round(double(value) / scale);
    out.push_back(
        static_cast<int8_t>(std::max(-127.0, std::min(127.0, rounded))));
  }
  return out;
}
void int8_operations(Suite &suite) {
  auto &s = suite.stream;
  const std::vector<float> input{-127, -60, -2, 0, 1, 12, 63, 127};
  suite.run("per_tensor_quant_i8", [&] {
    Buffer<float> x(s, input), scale(s, std::vector<float>{1});
    Buffer<int8_t> out(s, input.size());
    for (bool is_static : {true, false}) {
      const float expected_scale = is_static ? 2.f : 1.f;
      const auto reference = quant_reference(input, expected_scale);
      both<PerTensorQuantI8>(
          s,
          [&] {
            out.poison();
            scale.upload({is_static ? 2.f : 0.f});
          },
          [&] {
            expect(out, reference, "per tensor quant");
            expect(scale, std::vector<float>{expected_scale},
                   "per tensor scale");
            expect(x, input, "quant input");
          },
          x.view({2, 4}), out.view({2, 4}), scale.view({1}),
          std::optional<Tensor>{}, is_static);
#if defined(INFINIOPS_TEST_MODERN_QUANT_I8)
      Context context(x.view({2, 4}).device());
      context.stream = s.value;
      out.poison();
      scale.upload({is_static ? 2.f : 0.f});
      auto plan = functional::prepare_per_tensor_quant_i8(context, x.view({2, 4}),
          out.view({2, 4}), scale.view({1}), {is_static});
      require(plan.capture_safe(), "modern per-tensor quantization lost capture support");
      plan.run(context, {x.view({2, 4}), out.view({2, 4}), scale.view({1})});
      expect(out, reference, "modern per-tensor packed output");
      expect(scale, std::vector<float>{expected_scale}, "modern per-tensor persistent scale");
      if (!is_static) {
        auto larger = input;
        for (auto &value : larger)
          value *= 2;
        x.upload(larger);
        plan.run(context, {x.view({2, 4}), out.view({2, 4}), scale.view({1})});
        expect(scale, std::vector<float>{2}, "modern dynamic scale grows on prepared replay");
        x.upload(input);
        plan.run(context, {x.view({2, 4}), out.view({2, 4}), scale.view({1})});
        expect(scale, std::vector<float>{2}, "modern dynamic scale persists after smaller input");
        expect(out, quant_reference(input, 2.f), "modern quantization uses persisted scale");
      }
#endif
    }
  });
  suite.run("per_tensor_dequant_i8", [&] {
    const std::vector<int8_t> packed{-127, -32, -1, 0, 2, 7, 64, 127};
    const float factor = .25f;
    std::vector<float> reference;
    for (auto value : packed)
      reference.push_back(value * factor);
    Buffer<int8_t> q(s, packed);
    Buffer<float> scale(s, std::vector<float>{factor}), out(s, packed.size());
    both<PerTensorDequantI8>(
        s, [&] { out.poison(); },
        [&] {
          expect(out, reference, "dequant");
          expect(q, packed, "dequant input");
        },
        out.view({2, 4}), q.view({2, 4}), scale.view({1}),
        std::optional<Tensor>{});
#if defined(INFINIOPS_TEST_MODERN_QUANT_I8)
    Context context(out.view({2, 4}).device());
    context.stream = s.value;
    out.poison();
    functional::per_tensor_dequant_i8(context, out.view({2, 4}), q.view({2, 4}), scale.view({1}));
    expect(out, reference, "modern per-tensor dequantization");
    expect(q, packed, "modern dequantization immutable codes");
#endif
  });
  suite.run("per_channel_quant_i8", [&] {
    const std::vector<float> values{-127, -4, 1, 127, -254, -60, 2, 254};
    Buffer<float> x(s, values), scale(s, 2);
    Buffer<int8_t> out(s, values.size());
    std::vector<int8_t> reference;
    for (int row = 0; row < 2; ++row) {
      std::vector<float> slice(values.begin() + row * 4,
                               values.begin() + (row + 1) * 4);
      const auto q = quant_reference(slice, float(row + 1));
      reference.insert(reference.end(), q.begin(), q.end());
    }
    both<PerChannelQuantI8>(
        s,
        [&] {
          out.poison();
          scale.poison();
        },
        [&] {
          expect(out, reference, "per channel quant");
          expect(scale, std::vector<float>{1, 2}, "per channel scale");
        },
        x.view({2, 4}), out.view({2, 4}), scale.view({2, 1}));
#if defined(INFINIOPS_TEST_MODERN_QUANT_I8)
    Context context(x.view({2, 4}).device());
    context.stream = s.value;
    out.poison();
    scale.poison();
    functional::per_channel_quant_i8(context, x.view({2, 4}), out.view({2, 4}), scale.view({2, 1}));
    expect(out, reference, "modern per-channel packed output");
    expect(scale, std::vector<float>{1, 2}, "modern per-channel scales");
#endif
  });
  suite.run("i8_gemm", [&] {
    const std::vector<int8_t> a{1, 2, -1, 3, -2, 1, 0, 4};
    // Weight physical [N,K], presented as a column-major [K,N] TensorView.
    const std::vector<int8_t> b{1,  0, 2, -1, 2, 1, 0,  1,
                                -1, 3, 2, 0,  0, 1, -2, 2};
    const std::vector<float> as{.5f, 2.f}, bs{1.f, .5f, 2.f, .25f},
        bias{1, -1, 2, -2, .5f, -.5f, 3, -3};
    std::vector<float> reference(8);
    for (int row = 0; row < 2; ++row)
      for (int col = 0; col < 4; ++col) {
        int acc = 0;
        for (int k = 0; k < 4; ++k)
          acc += int(a[row * 4 + k]) * int(b[col * 4 + k]);
        reference[row * 4 + col] =
            acc * as[row] * bs[col] + bias[row * 4 + col];
      }
    Buffer<int8_t> aa(s, a), bb(s, b);
    Buffer<float> sa(s, as), sb(s, bs), bi(s, bias), out(s, 8);
    both<I8Gemm>(
        s, [&] { out.poison(); }, [&] { expect(out, reference, "i8 gemm"); },
        out.view({2, 4}), aa.view({2, 4}), sa.view({2, 1}),
        bb.strided({4, 4}, {1, 4}), sb.view({4, 1}),
        std::optional<Tensor>{bi.view({2, 4})});
#if defined(INFINIOPS_TEST_MODERN_I8_GEMM)
    const auto c = out.view({2, 4}), av = aa.view({2, 4}), bv = bb.strided({4, 4}, {1, 4});
    const auto asv = sa.view({2, 1}), bsv = sb.view({4, 1});
    const std::optional<Tensor> bias_view{bi.view({2, 4})};
    Context context(c.device());
    context.stream = s.value;
    auto plan = functional::prepare_i8_gemm(context, c, av, asv, bv, bsv, bias_view);
    require(plan.capture_safe() && plan.workspace_size_in_bytes() > 0,
            "modern I8 GEMM lost graph or workspace qualification");
    out.poison();
    bool rejected = false;
    try { plan.run(context, {c, av, asv, bv, bsv, bias_view}); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "modern I8 GEMM accepted missing workspace");
    const auto required_workspace = plan.workspace_size_in_bytes();
    Storage workspace(required_workspace + 256);
    context.workspace = workspace.data;
    context.workspace_size_in_bytes = required_workspace - 1;
    rejected = false;
    try { plan.run(context, {c, av, asv, bv, bsv, bias_view}); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "modern I8 GEMM accepted undersized workspace");
    context.workspace = static_cast<char *>(workspace.data) + 1;
    context.workspace_size_in_bytes = required_workspace;
    rejected = false;
    try { plan.run(context, {c, av, asv, bv, bsv, bias_view}); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "modern I8 GEMM accepted misaligned workspace");
    context.workspace = workspace.data;
    const Tensor overlapping_a(workspace.data, {2, 4}, DataType::kInt8, c.device());
    rejected = false;
    try { plan.run(context, {c, overlapping_a, asv, bv, bsv, bias_view}); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "modern I8 GEMM accepted workspace overlapping an operand");
    for (float value : out.download())
      require(std::isnan(value), "I8 GEMM wrote output before rejecting workspace");
    context.workspace_size_in_bytes = required_workspace;
    plan.run(context, {c, av, asv, bv, bsv, bias_view});
    expect(out, reference, "modern I8 GEMM with caller workspace");
    out.poison();
    s.sync();
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    cuda_check(cudaStreamBeginCapture(s.value, cudaStreamCaptureModeThreadLocal), "capture I8 GEMM");
    try {
      plan.run(context, {c, av, asv, bv, bsv, bias_view});
      cuda_check(cudaStreamEndCapture(s.value, &graph), "finish I8 GEMM capture");
    } catch (...) {
      cudaGraph_t abandoned{};
      cudaStreamEndCapture(s.value, &abandoned);
      if (abandoned) cudaGraphDestroy(abandoned);
      throw;
    }
    try {
      cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate I8 GEMM graph");
      cuda_check(cudaGraphLaunch(executable, s.value), "replay I8 GEMM graph");
      expect(out, reference, "I8 GEMM library and epilogue graph replay");
    } catch (...) {
      if (executable) cudaGraphExecDestroy(executable);
      cudaGraphDestroy(graph);
      throw;
    }
    cuda_check(cudaGraphExecDestroy(executable), "destroy I8 GEMM executable");
    cuda_check(cudaGraphDestroy(graph), "destroy I8 GEMM graph");
#endif
  });
}

void routing_and_resize(Suite &suite) {
  auto &s = suite.stream;
  const std::vector<float> logits{1, 4, -1, 2, 3, -2, 1, 5};
  auto routing = [&](bool sigmoid) {
    Buffer<float> x(s, logits), weights(s, 4);
    Buffer<int32_t> indices(s, 4), token(s, 4);
    std::vector<float> reference;
    std::vector<int32_t> ids, tokens;
    for (int row = 0; row < 2; ++row) {
      std::vector<int> order{0, 1, 2, 3};
      std::sort(order.begin(), order.end(), [&](int a, int b) {
        return logits[row * 4 + a] > logits[row * 4 + b];
      });
      const double first =
          sigmoid ? 1 / (1 + std::exp(-double(logits[row * 4 + order[0]])))
                  : std::exp(logits[row * 4 + order[0]] - 5.0);
      const double second =
          sigmoid ? 1 / (1 + std::exp(-double(logits[row * 4 + order[1]])))
                  : std::exp(logits[row * 4 + order[1]] - 5.0);
      const double scaling = sigmoid ? 1.5 : 1.0;
      reference.push_back(first / (first + second) * scaling);
      reference.push_back(second / (first + second) * scaling);
      ids.push_back(order[0]);
      ids.push_back(order[1]);
      tokens.push_back(row);
      tokens.push_back(2 + row);
    }
    auto reset = [&] {
      weights.poison();
      indices.poison();
      token.poison();
    };
    auto verify = [&] {
      expect(weights, reference, "routing weights");
      expect(indices, ids, "routing expert indices");
      expect(token, tokens, "routing token indices");
      expect(x, logits, "routing input");
    };
    if (sigmoid)
      both<TopkSigmoid>(s, reset, verify, x.view({2, 4}),
                        std::optional<Tensor>{}, std::optional<Tensor>{}, true,
                        1.5, weights.view({2, 2}), indices.view({2, 2}),
                        token.view({2, 2}));
    else
      both<TopkSoftmax>(s, reset, verify, x.view({2, 4}),
                        std::optional<Tensor>{}, std::optional<Tensor>{}, true,
                        weights.view({2, 2}), indices.view({2, 2}),
                        token.view({2, 2}));
#ifdef INFINIOPS_TEST_MODERN_MOE_TOPK
    Context context(x.view({2, 4}).device());
    context.stream = s.value;
    reset();
    if (sigmoid) {
      auto plan = functional::prepare_topk_sigmoid(context, x.view({2, 4}),
          std::nullopt, std::nullopt, weights.view({2, 2}), indices.view({2, 2}),
          token.view({2, 2}), {true, 1.5});
      require(!plan.capture_safe(), "modern sigmoid routing changed host-replay capability");
      plan.run(context, {x.view({2, 4}), std::nullopt, std::nullopt, weights.view({2, 2}),
          indices.view({2, 2}), token.view({2, 2})});
      verify();
    } else {
      functional::topk_softmax(context, x.view({2, 4}), std::nullopt, std::nullopt,
          weights.view({2, 2}), indices.view({2, 2}), token.view({2, 2}), {true, 0, 0});
      verify();
      // A non-default preparation config must affect native construction.
      // Compare both APIs against an independent full-row reference.
      for (int row = 0; row < 2; ++row) {
        double probabilities[4], total = 0;
        for (int col = 0; col < 4; ++col) {
          probabilities[col] = std::exp(1.25 * std::tanh(logits[row * 4 + col] / 1.25));
          total += probabilities[col];
        }
        for (int rank = 0; rank < 2; ++rank)
          reference[row * 2 + rank] = probabilities[ids[row * 2 + rank]] / total / 1.5;
      }
      both_with_config<TopkSoftmax>(s, TopkSoftmaxConfig(1.25f, 1.5f), reset, verify, x.view({2, 4}),
          std::optional<Tensor>{}, std::optional<Tensor>{}, true, weights.view({2, 2}), indices.view({2, 2}),
          token.view({2, 2}));
      auto plan = functional::prepare_topk_softmax(context, x.view({2, 4}),
          std::nullopt, std::nullopt, weights.view({2, 2}), indices.view({2, 2}),
          token.view({2, 2}), {true, 1.25f, 1.5f});
      require(plan.capture_safe(), "modern softmax routing lost capture capability");
      const contracts::TopkSoftmax::Args args{x.view({2, 4}), std::nullopt, std::nullopt,
          weights.view({2, 2}), indices.view({2, 2}), token.view({2, 2})};
      reset();
      plan.run(context, args);
      verify();
      const contracts::TopkSoftmax::Args overlapping{x.view({2, 4}), std::nullopt,
          std::nullopt, weights.view({2, 2}), token.view({2, 2}), token.view({2, 2})};
      reset();
      bool rejected = false;
      try { plan.run(context, overlapping); }
      catch (const std::invalid_argument &) { rejected = true; }
      require(rejected, "modern routing allowed overlapping output buffers");
      for (float value : weights.download())
        require(std::isnan(value), "modern routing wrote before rejecting output aliases");
      s.sync();
      cudaGraph_t graph{};
      cudaGraphExec_t executable{};
      cuda_check(cudaStreamBeginCapture(s.value, cudaStreamCaptureModeThreadLocal), "capture routing");
      try {
        plan.run(context, args);
        cuda_check(cudaStreamEndCapture(s.value, &graph), "finish routing capture");
      } catch (...) {
        cudaGraph_t abandoned{};
        cudaStreamEndCapture(s.value, &abandoned);
        if (abandoned) cudaGraphDestroy(abandoned);
        throw;
      }
      try {
        cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate routing graph");
        cuda_check(cudaGraphLaunch(executable, s.value), "replay routing graph");
        verify();
      } catch (...) {
        if (executable) cudaGraphExecDestroy(executable);
        cudaGraphDestroy(graph);
        throw;
      }
      cuda_check(cudaGraphExecDestroy(executable), "destroy routing executable");
      cuda_check(cudaGraphDestroy(graph), "destroy routing graph");
    }
#endif
  };
  suite.run("topk_softmax", [&] { routing(false); });
  suite.run("topk_sigmoid", [&] { routing(true); });
  suite.run("upsample_bilinear2d", [&] {
    const std::vector<float> input{1, 3, 5, 7};
    std::vector<float> reference(9);
    for (int row = 0; row < 3; ++row)
      for (int col = 0; col < 3; ++col) {
        const double h = row / 2.0, w = col / 2.0;
        reference[row * 3 + col] =
            (1 - h) * ((1 - w) * input[0] + w * input[1]) +
            h * ((1 - w) * input[2] + w * input[3]);
      }
    Buffer<float> x(s, input), out(s, 9);
    both<UpsampleBilinear2d>(
        s, [&] { out.poison(); }, [&] { expect(out, reference, "bilinear"); },
        x.view({1, 1, 2, 2}), std::vector<int64_t>{3, 3}, true,
        std::optional<double>{}, std::optional<double>{},
        out.view({1, 1, 3, 3}));
  });
}

// Separate from operator count: exercise the lifetime and graph behavior that
// an LM graph owner needs, without any provider-specific entry points.
void prepared_graph(Suite &suite) {
  suite.run("prepared_add_rebind_capture", [&] {
    auto &s = suite.stream;
    const std::vector<float> a{1, 2, 3, 4}, b{2, -1, 4, 3}, other{7, 8, -2, 1};
    Buffer<float> x(s, a), y(s, b), replacement(s, other), out(s, 4),
        rebound_out(s, 4);
    const auto config = configuration<Add>();
    auto plan = Add::Make(config, x.view({4}), y.view({4}), 1.0, out.view({4}));
    require(bool(plan) && plan->capture_safe(),
            "prepared Add must support graph capture");
    Storage workspace(plan->workspace_size_in_bytes());
    Handle handle;
    handle.set_stream(s.value);
    handle.set_workspace(workspace.data);
    handle.set_workspace_size_in_bytes(workspace.bytes);
    std::vector<float> reference(4);
    for (int i = 0; i < 4; ++i)
      reference[i] = other[i] + b[i];
    (*plan)(handle, replacement.view({4}), y.view({4}), 1.0,
            rebound_out.view({4}));
    s.sync();
    expect(rebound_out, reference, "prepared address rebind");
    // The original output was never passed to execution and must stay poisoned.
    for (float value : out.download())
      require(std::isnan(value),
              "prepared instance retained original output address");
#if defined(INFINIOPS_TEST_MODERN_COPY)
    Buffer<float> copied(s, 4);
    auto copy_input = rebound_out.strided({2, 2}, {1, 2});
    auto copy_output = copied.view({2, 2});
    Context copy_context(copy_output.device());
    copy_context.stream = s.value;
    auto copy_plan = functional::prepare_copy(copy_context, copy_input, copy_output);
    require(copy_plan.capture_safe(), "strided Copy must support graph capture");
    const auto verify_copy = [&] {
      expect(copied, std::vector<float>{reference[0], reference[2], reference[1], reference[3]},
             "graph Copy reads the preceding Add output");
    };
#endif
#if defined(INFINIOPS_TEST_MODERN_TAKE)
    Buffer<int64_t> gather_indices(s, std::vector<int64_t>{-1, 0, 2, 1});
    Buffer<float> gathered(s, 4);
    const auto take_input = rebound_out.view({4});
    const auto take_indices = gather_indices.view({4});
    const auto take_output = gathered.view({4});
    Context take_context(take_input.device());
    take_context.stream = s.value;
    auto take_plan = functional::prepare_take(take_context, take_input, take_indices, take_output);
    require(take_plan.capture_safe(), "prepared Take must support graph capture");
    const auto verify_take = [&] {
      expect(gathered, std::vector<float>{reference[3], reference[0], reference[2], reference[1]},
             "graph Take reads the preceding Add output");
    };
#endif
    rebound_out.poison();
    s.sync();
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    cuda_check(
        cudaStreamBeginCapture(s.value, cudaStreamCaptureModeThreadLocal),
        "begin graph capture");
    try {
      (*plan)(handle, replacement.view({4}), y.view({4}), 1.0,
              rebound_out.view({4}));
#if defined(INFINIOPS_TEST_MODERN_COPY)
      copy_plan.run(copy_context, {copy_input, copy_output});
#endif
#if defined(INFINIOPS_TEST_MODERN_TAKE)
      take_plan.run(take_context, {take_input, take_indices, take_output});
#endif
      cuda_check(cudaStreamEndCapture(s.value, &graph), "end graph capture");
    } catch (...) {
      cudaGraph_t abandoned{};
      cudaStreamEndCapture(s.value, &abandoned);
      if (abandoned)
        cudaGraphDestroy(abandoned);
      if (graph)
        cudaGraphDestroy(graph);
      throw;
    }
    try {
      cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
                 "instantiate graph");
      cuda_check(cudaGraphLaunch(executable, s.value), "first graph launch");
      s.sync();
      expect(rebound_out, reference, "graph result");
#if defined(INFINIOPS_TEST_MODERN_TAKE)
      verify_take();
#endif
#if defined(INFINIOPS_TEST_MODERN_COPY)
      verify_copy();
#endif
      // Change data at the captured addresses. Replaying must read current
      // data.
      replacement.upload(a);
      rebound_out.poison();
#if defined(INFINIOPS_TEST_MODERN_COPY)
      copied.poison();
#endif
      for (int i = 0; i < 4; ++i)
        reference[i] = a[i] + b[i];
      cuda_check(cudaGraphLaunch(executable, s.value), "second graph launch");
      s.sync();
      expect(rebound_out, reference, "graph replay current data");
#if defined(INFINIOPS_TEST_MODERN_TAKE)
      verify_take();
#endif
#if defined(INFINIOPS_TEST_MODERN_COPY)
      verify_copy();
#endif
      cuda_check(cudaGraphExecDestroy(executable), "destroy graph executable");
      executable = nullptr;
      cuda_check(cudaGraphDestroy(graph), "destroy graph");
      graph = nullptr;
    } catch (...) {
      if (executable)
        cudaGraphExecDestroy(executable);
      if (graph)
        cudaGraphDestroy(graph);
      throw;
    }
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
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, 0), "device properties");
    require(prop.major >= 8,
            "SM80 or newer is required for this validation recipe");
    std::cout << "DEVICE " << prop.name << " sm=" << prop.major << prop.minor
              << '\n';
    std::cout << "SCOPE public-API deterministic f32/i32/i64/i8 fixtures; Call "
                 "+ Make; no timing; not full dtype/shape/model coverage\n";
    Suite suite;
    elementary(suite);
    matrix_and_norms(suite);
    activations(suite);
    reductions_and_views(suite);
    ropes(suite);
    int8_operations(suite);
    routing_and_resize(suite);
    prepared_graph(suite);
    const std::vector<std::string> untested{"causal_conv1d",
                                            "chunk_gated_delta_rule",
                                            "convolution",
                                            "deepseek_moe",
                                            "flash_attn_varlen_func",
                                            "flash_attn_with_kvcache",
                                            "fused_gated_delta_net_gating",
                                            "mamba_selective_scan",
                                            "moe_align_block_size",
                                            "moe_fused_dense",
                                            "moe_fused_gate",
                                            "recurrent_gated_delta_rule",
                                            "reshape_and_cache_flash",
                                            "top_k_top_p_sampling_from_logits",
                                            "w4_marlin_gemm",
                                            "w4_marlin_parameters",
                                            "w4_marlin_repack"};
    for (const auto &name : untested)
      std::cout << "UNTESTED " << name
                << " reason=no-host-oracle-in-this-program\n";
    std::cout << "NOT_IMPLEMENTED_NVIDIA row_l2_normalize "
                 "reason=current-migrated-profile-has-CPU-provider-only\n";
    std::cout << "NOT_IMPLEMENTED_NVIDIA upsample_bicubic2d "
                 "reason=public-api-only-in-fixed-profile\n";
    const auto total = suite.passed.size() + suite.failed.size();
    constexpr std::size_t additional_cases = 0
#if defined(INFINIOPS_TEST_MODERN_RELU)
        + 1
#endif
#if defined(INFINIOPS_TEST_MODERN_QUICK_GELU)
        + 1
#endif
        ;
    require(total == 35 + additional_cases, "NVIDIA case inventory mismatch");
    std::cout << "SUMMARY executed_operators=34 lifecycle_cases=1 passed_cases="
              << suite.passed.size() << " failed_cases=" << suite.failed.size()
              << " additional_fixture_cases=" << additional_cases
              << " untested_operators=19 full_sdk_qualified=false\n";
    return suite.failed.empty() ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << "FATAL " << error.what() << '\n';
    return 2;
  }
}

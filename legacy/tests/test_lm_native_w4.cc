// SPDX-License-Identifier: Apache-2.0
// Public-format permutation reference portions adapted from vLLM contributors.
// Reference revision: ffc4f08c8ee130d4ea6347c1bf31ffd4f8af28ab
// vllm/model_executor/layers/quantization/utils/marlin_utils.py
//   Git blob: f6d96f574d8a5f836e6618c2c2408d9fe81b125a
// and marlin_utils_test.py, as reproduced in the pinned InfiniOps
// tests/test_gptq_marlin_repack.py (the same reference revision).
// This host-only format oracle does not call Torch, provider-private code, or
// any GPU reference implementation. Checkpoint packing, parameter/repack bytes,
// and dense dequantized GEMM are checked separately through installed public
// APIs.
#include "lm_nvidia_fixture.h"
#if __has_include(<infini/ops/contracts/w4_marlin_gemm.h>)
#include <infini/ops/functional.h>
#define INFINIOPS_TEST_MODERN_W4 1
#endif

#include <array>
#include <cstring>

using namespace infini::ops;
using namespace lm_nvidia_test;
namespace {
constexpr int K = 128, N = 64, M = 2;
constexpr std::array<int, 8> awq_positions{0, 4, 1, 5, 2, 6, 3, 7};
constexpr std::array<int, 8> marlin_interleave{0, 2, 4, 6, 1, 3, 5, 7};

int32_t signed_word(uint32_t bits) {
  int32_t value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}
Tensor empty_i32() {
  return Tensor(nullptr, Tensor::Shape{0}, DataType::kInt32,
                Device(Device::Type::kNvidia, 0));
}
template <class T> Tensor empty_float() {
  return Tensor(nullptr, Tensor::Shape{0}, dtype<T>(),
                Device(Device::Type::kNvidia, 0));
}

// AWQ stores eight logical N values in a permuted nibble order; GPTQ stores
// eight consecutive K values per word. Both start from the same logical Q[K,N].
std::vector<int32_t> checkpoint_pack(const std::vector<int> &logical,
                                     int scheme) {
  require(logical.size() == K * N, "logical checkpoint size");
  std::vector<uint32_t> words(K * N / 8, 0);
  for (int k = 0; k < K; ++k)
    for (int n = 0; n < N; ++n) {
      require(logical[k * N + n] >= 0 && logical[k * N + n] < 16,
              "checkpoint nibble range");
      const int word = scheme == 0 ? k * (N / 8) + n / 8 : (k / 8) * N + n;
      const int lane = scheme == 0 ? awq_positions[n % 8] : k % 8;
      words[word] |= uint32_t(logical[k * N + n]) << (4 * lane);
    }
  std::vector<int32_t> out;
  for (auto word : words)
    out.push_back(signed_word(word));
  return out;
}
std::vector<int32_t> pack_awq_zeros(const std::vector<int> &logical,
                                    int groups) {
  require(logical.size() == std::size_t(groups * N), "AWQ zero size");
  std::vector<int32_t> out;
  for (int row = 0; row < groups; ++row)
    for (int col = 0; col < N; col += 8) {
      uint32_t word = 0;
      for (int lane = 0; lane < 8; ++lane)
        word |= uint32_t(logical[row * N + col + lane])
                << (4 * awq_positions[lane]);
      out.push_back(signed_word(word));
    }
  return out;
}

std::vector<int> scale_permutation(bool single) {
  std::vector<int> perm;
  if (single) {
    for (int i = 0; i < 4; ++i)
      for (int j : {0, 1, 8, 9, 16, 17, 24, 25})
        perm.push_back(2 * i + j);
  } else {
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 8; ++j)
        perm.push_back(i + 8 * j);
  }
  require(std::set<int>(perm.begin(), perm.end()).size() == perm.size(),
          "scale permutation must be bijective");
  return perm;
}
template <class T>
std::vector<T> permute_blocks(const std::vector<T> &source,
                              const std::vector<int> &perm) {
  require(!perm.empty() && source.size() % perm.size() == 0,
          "permutation block shape");
  std::vector<T> result(source.size());
  for (std::size_t block = 0; block < source.size(); block += perm.size())
    for (std::size_t col = 0; col < perm.size(); ++col)
      result[block + col] = source[block + perm[col]];
  return result;
}
std::vector<int32_t> marlin_zeros(const std::vector<int> &logical) {
  const auto reordered = permute_blocks(logical, scale_permutation(false));
  std::vector<int32_t> out;
  for (std::size_t col = 0; col < reordered.size(); col += 8) {
    uint32_t word = 0;
    for (int lane = 0; lane < 8; ++lane)
      word |= uint32_t(reordered[col + marlin_interleave[lane]]) << (4 * lane);
    out.push_back(signed_word(word));
  }
  return out;
}

std::vector<int> weight_permutation() {
  // Public Marlin W4A16 16x64 tile layout, followed by its nibble interleave.
  std::vector<int> perm;
  for (int index = 0; index < 32; ++index) {
    const int column = index / 4;
    const std::array<int, 4> rows{2 * (index % 4), 2 * (index % 4) + 1,
                                  2 * (index % 4 + 4), 2 * (index % 4 + 4) + 1};
    std::vector<int> block;
    for (int half : {0, 1})
      for (int row : rows)
        block.push_back(16 * row + column + 8 * half);
    for (int offset = 0; offset < 4; ++offset)
      for (int value : block)
        perm.push_back(value + 256 * offset);
  }
  require(perm.size() == 1024 &&
              std::set<int>(perm.begin(), perm.end()).size() == 1024,
          "weight permutation must cover one complete tile");
  return permute_blocks(perm, std::vector<int>(marlin_interleave.begin(),
                                               marlin_interleave.end()));
}
std::vector<int32_t> marlin_pack(const std::vector<int> &logical,
                                 const std::vector<int32_t> &row_permutation) {
  // Equivalent to reshape(K/16,16,N/16,16).transpose(1,2), then public
  // 1024-element permutation. The source remains the independent checkpoint Q.
  std::vector<int> tiled;
  for (int kt = 0; kt < K / 16; ++kt)
    for (int nt = 0; nt < N / 16; ++nt)
      for (int inner_k = 0; inner_k < 16; ++inner_k)
        for (int inner_n = 0; inner_n < 16; ++inner_n) {
          const int row = kt * 16 + inner_k;
          const int original_row =
              row_permutation.empty() ? row : row_permutation[row];
          tiled.push_back(logical[original_row * N + nt * 16 + inner_n]);
        }
  const auto reordered = permute_blocks(tiled, weight_permutation());
  std::vector<int32_t> packed;
  for (std::size_t i = 0; i < reordered.size(); i += 8) {
    uint32_t word = 0;
    for (int lane = 0; lane < 8; ++lane)
      word |= uint32_t(reordered[i + lane]) << (4 * lane);
    packed.push_back(signed_word(word));
  }
  return packed;
}
template <class T>
std::vector<uint16_t> float_bits(const std::vector<T> &values) {
  static_assert(sizeof(T) == sizeof(uint16_t),
                "FP16/BF16 bit-preserving oracle");
  std::vector<uint16_t> result(values.size());
  std::memcpy(result.data(), values.data(), values.size() * sizeof(T));
  return result;
}
template <class T>
void expect_bits(const Buffer<T> &actual, const std::vector<T> &expected,
                 const char *label) {
  compare(float_bits(actual.download()), float_bits(expected), label, 0, 0);
}

struct Fixture {
  int scheme, group, groups;
  bool act_order, has_bias;
  float alpha;
  std::vector<int> q, zeros, original_group;
  std::vector<int32_t> perm, sorted_g_idx;
  std::vector<float> scales, a, bias;
  Fixture(int packing, int group_size, bool act, bool bias_enabled,
          float multiplier)
      : scheme(packing), group(group_size), groups(group == -1 ? 1 : K / group),
        act_order(act), has_bias(bias_enabled), alpha(multiplier), q(K * N),
        zeros(groups * N), original_group(K), scales(groups * N), a(M * K) {
    require(!act_order || (scheme == 1 && groups > 1),
            "act-order fixture domain");
    for (int row = 0; row < K; ++row) {
      original_group[row] =
          act_order ? row % groups : (group == -1 ? 0 : row / group);
      for (int col = 0; col < N; ++col)
        q[row * N + col] =
            (row * 5 + col * 3 + (row / 16) * 7 + (col / 16) * 11) % 16;
    }
    for (int g = 0; g < groups; ++g)
      for (int col = 0; col < N; ++col) {
        scales[g * N + col] = float(1 + (g * 3 + col) % 7) / 64.f;
        // AWQ runtime zero points deliberately vary by channel and group. GPTQ
        // is symmetric U4B8, so its independent dense reference subtracts
        // eight.
        zeros[g * N + col] = scheme == 0 ? 4 + (g * 3 + col * 5) % 8 : 8;
      }
    for (int row = 0; row < M; ++row)
      for (int k = 0; k < K; ++k)
        a[row * K + k] = float((row * 11 + k * 7) % 13 - 6) / 8.f;
    if (has_bias)
      for (int col = 0; col < N; ++col)
        bias.push_back(float(col % 9 - 4) / 32.f);
    if (act_order) {
      // Checkpoint rows are interleaved by quantization group. The loading
      // permutation groups rows stably; GEMM receives sorted g_idx + that perm.
      for (int g = 0; g < groups; ++g)
        for (int row = 0; row < K; ++row)
          if (original_group[row] == g) {
            perm.push_back(row);
            sorted_g_idx.push_back(g);
          }
      require(std::set<int32_t>(perm.begin(), perm.end()).size() == K,
              "act-order permutation is not a bijection");
    }
  }
};

template <class T> std::vector<float> dense_reference(const Fixture &fixture) {
  const auto a = host_values<T>(fixture.a),
             scales = host_values<T>(fixture.scales),
             bias = host_values<T>(fixture.bias);
  std::vector<float> result(M * N);
  for (int row = 0; row < M; ++row)
    for (int col = 0; col < N; ++col) {
      double sum = 0;
      for (int k = 0; k < K; ++k) {
        const int group = fixture.original_group[k];
        const double weight =
            (fixture.q[k * N + col] - fixture.zeros[group * N + col]) *
            numeric_value(scales[group * N + col]);
        sum += numeric_value(a[row * K + k]) * weight;
      }
      // The public contract runs Marlin to T, then alpha/bias to T. Preserve
      // the documented intermediate rounding; all original quantization values
      // here are dyadic and representable in the selected activation dtype.
      const T marlin_output = static_cast<T>(static_cast<float>(sum));
      const float epilogue = float(marlin_output) * fixture.alpha +
                             (fixture.has_bias ? float(bias[col]) : 0.f);
      result[row * N + col] = float(static_cast<T>(epilogue));
    }
  return result;
}

template <class T>
void pipeline(Stream &stream, const Fixture &fixture, const char *label) {
  const auto checkpoint = checkpoint_pack(fixture.q, fixture.scheme);
  const auto packed_reference = marlin_pack(fixture.q, fixture.perm);
  const auto input_scales = host_values<T>(fixture.scales);
  const auto scales_reference =
      permute_blocks(input_scales, scale_permutation(fixture.group == -1 ||
                                                     fixture.group >= K));
  const auto qzeros = fixture.scheme == 0
                          ? pack_awq_zeros(fixture.zeros, fixture.groups)
                          : std::vector<int32_t>{};
  const auto zeros_reference = fixture.scheme == 0 ? marlin_zeros(fixture.zeros)
                                                   : std::vector<int32_t>{};

  Buffer<int32_t> qweight(stream, checkpoint),
      packed(stream, packed_reference.size());
  // Empty operands are public zero-length views; do not invoke cudaMalloc or
  // cudaMemset with a null pointer and zero bytes through the shared fixture.
  Buffer<int32_t> zero_input(stream,
                             qzeros.empty() ? std::vector<int32_t>{0} : qzeros);
  Buffer<int32_t> zero_output(stream,
                              std::max<std::size_t>(1, zeros_reference.size()));
  Buffer<int32_t> permutation(
      stream, fixture.perm.empty() ? std::vector<int32_t>{0} : fixture.perm);
  Buffer<int32_t> group_indices(stream, fixture.sorted_g_idx.empty()
                                            ? std::vector<int32_t>{0}
                                            : fixture.sorted_g_idx);
  Buffer<T> scales(stream, input_scales),
      scale_output(stream, input_scales.size());
  Buffer<T> a(stream, fixture.a),
      bias(stream, fixture.bias.empty() ? std::vector<float>{0} : fixture.bias),
      out(stream, M * N);
  const Tensor qz = fixture.scheme == 0
                        ? zero_input.view({std::size_t(fixture.groups), N / 8})
                        : empty_i32();
  const Tensor zp = fixture.scheme == 0
                        ? zero_output.view({std::size_t(fixture.groups), N / 8})
                        : empty_i32();
  const Tensor perm = fixture.act_order ? permutation.view({K}) : empty_i32();
  const Tensor g_idx =
      fixture.act_order ? group_indices.view({K}) : empty_i32();
  const Tensor bias_view = fixture.has_bias ? bias.view({N}) : empty_float<T>();
  const Tensor src_scales = scales.view({std::size_t(fixture.groups), N});
  const Tensor dst_scales = scale_output.view({std::size_t(fixture.groups), N});
  const Tensor src_weights =
      fixture.scheme == 0 ? qweight.view({K, N / 8}) : qweight.view({K / 8, N});
  const Tensor dst_weights = packed.view({K / 16, N * 2});

  both<W4MarlinParameters>(
      stream,
      [&] {
        scale_output.poison();
        zero_output.poison();
      },
      [&] {
        expect_bits(scale_output, scales_reference,
                    "W4 scale permutation bit exact");
        expect_bits(scales, input_scales,
                    "W4 parameter input remains unchanged");
        if (fixture.scheme == 0) {
          expect(zero_output, zeros_reference, "W4 zero permutation bit exact",
                 0, 0);
          expect(zero_input, qzeros, "W4 input zeros unchanged", 0, 0);
        }
      },
      src_scales, qz, int64_t(fixture.scheme), int64_t(K), int64_t(N),
      int64_t(fixture.group), dst_scales, zp);
  std::cout << "CHECK " << label << " parameters_bit_exact=Call,Make\n";

  both<W4MarlinRepack>(
      stream, [&] { packed.poison(); },
      [&] {
        expect(packed, packed_reference, "W4 repacked weight bit exact", 0, 0);
        expect(qweight, checkpoint, "W4 checkpoint remains unchanged", 0, 0);
        if (fixture.act_order)
          expect(permutation, fixture.perm, "W4 permutation unchanged", 0, 0);
      },
      src_weights, perm, int64_t(fixture.scheme), int64_t(K), int64_t(N),
      dst_weights);
  std::cout << "CHECK " << label << " repack_bit_exact=Call,Make\n";

  const auto reference = dense_reference<T>(fixture);
  const double atol = std::is_same_v<T, __half> ? .002 : .02;
  const double rtol = std::is_same_v<T, __half> ? .002 : .01;
  both<W4MarlinGemm>(
      stream, [&] { out.poison(); },
      [&] {
        expect(out, reference, "W4 dense dequantized GEMM", atol, rtol);
        expect_bits(a, host_values<T>(fixture.a), "W4 activation unchanged");
        expect_bits(scale_output, scales_reference, "W4 GEMM scales unchanged");
        expect(packed, packed_reference, "W4 GEMM packed weights unchanged", 0,
               0);
        if (fixture.act_order)
          expect(group_indices, fixture.sorted_g_idx, "W4 g_idx unchanged", 0,
                 0);
        if (fixture.has_bias)
          expect_bits(bias, host_values<T>(fixture.bias), "W4 bias unchanged");
      },
      a.view({M, K}), dst_weights, dst_scales, zp, g_idx, perm, bias_view,
      int64_t(fixture.scheme), int64_t(fixture.group), true, fixture.alpha,
      out.view({M, N}));
  std::cout << "CHECK " << label
            << " dense_gemm_oracle=Call,Make alpha=" << fixture.alpha
            << " bias=" << fixture.has_bias << " group=" << fixture.group
            << " act_order=" << fixture.act_order << " atol=" << atol
            << " rtol=" << rtol << '\n';
#ifdef INFINIOPS_TEST_MODERN_W4
  Context context(Device(Device::Type::kNvidia, 0));
  context.stream = stream.value;
  const auto optional = [](const Tensor &t) -> std::optional<Tensor> {
    return t.numel() ? std::optional<Tensor>{t} : std::nullopt;
  };
  using P = contracts::W4MarlinParameters;
  using R = contracts::W4MarlinRepack;
  using G = contracts::W4MarlinGemm;
  const P::Args pargs{src_scales, dst_scales, optional(qz), optional(zp)};
  const P::Attrs pattrs{fixture.scheme, K, fixture.group};
  const R::Args rargs{src_weights, dst_weights, optional(perm)};
  const R::Attrs rattrs{fixture.scheme};
  const G::Args gargs{a.view({M, K}), dst_weights, dst_scales, out.view({M, N}),
      optional(zp), optional(g_idx), optional(perm), optional(bias_view)};
  const G::Attrs gattrs{fixture.scheme, fixture.group, true, fixture.alpha};
  const auto legacy_bits = float_bits(out.download());
  auto pp = functional::prepare_w4_marlin_parameters_args(context, pargs, pattrs);
  auto rp = functional::prepare_w4_marlin_repack_args(context, rargs, rattrs);
  auto gp = functional::prepare_w4_marlin_gemm_args(context, gargs, gattrs);
  require(!pp.capture_safe() && !rp.capture_safe() && !gp.capture_safe(), "modern W4 changed host replay capability");
  require(pp.workspace_size_in_bytes() == 0 && rp.workspace_size_in_bytes() == 0 &&
          gp.workspace_size_in_bytes() > 0, "W4 preparation resource requirements changed");
  scale_output.poison(); zero_output.poison();
  pp.run(context, pargs);
  expect_bits(scale_output, scales_reference, "modern W4 scale permutation");
  if (fixture.scheme == 0) expect(zero_output, zeros_reference, "modern W4 zeros", 0, 0);
  packed.poison(); rp.run(context, rargs);
  expect(packed, packed_reference, "modern W4 repack", 0, 0);
  out.poison();
  bool rejected = false;
  try { gp.run(context, gargs); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected, "modern W4 GEMM accepted missing workspace");
  for (auto value : out.download()) require(std::isnan(float(value)), "W4 wrote before workspace rejection");
  Storage workspace(gp.workspace_size_in_bytes());
  context.workspace = workspace.data;
  context.workspace_size_in_bytes = workspace.bytes;
  gp.run(context, gargs);
  compare(float_bits(out.download()), legacy_bits, "W4 old/modern GEMM bit exact", 0, 0);
  // Every live address is rebound, including optional operands and both
  // loading outputs. Reuse a plan without silently re-preparing the instance.
  Buffer<T> rs(stream, input_scales), rs_out(stream, input_scales.size()),
      ra(stream, fixture.a), rbias(stream, fixture.bias.empty() ? std::vector<float>{0} : fixture.bias),
      rout(stream, M * N);
  Buffer<int32_t> rz(stream, qzeros.empty() ? std::vector<int32_t>{0} : qzeros),
      rz_out(stream, std::max<std::size_t>(1, zeros_reference.size())), rq(stream, checkpoint),
      rw(stream, packed_reference.size()), rperm(stream, fixture.perm.empty() ? std::vector<int32_t>{0} : fixture.perm),
      rgidx(stream, fixture.sorted_g_idx.empty() ? std::vector<int32_t>{0} : fixture.sorted_g_idx);
  const auto rzero = fixture.scheme == 0 ? std::optional<Tensor>{rz_out.view({std::size_t(fixture.groups), N / 8})} : std::nullopt;
  const auto rpermutation = fixture.act_order ? std::optional<Tensor>{rperm.view({K})} : std::nullopt;
  const P::Args pbound{rs.view({std::size_t(fixture.groups), N}), rs_out.view({std::size_t(fixture.groups), N}),
      fixture.scheme == 0 ? std::optional<Tensor>{rz.view({std::size_t(fixture.groups), N / 8})} : std::nullopt, rzero};
  pp.run(context, pbound);
  expect_bits(rs_out, scales_reference, "W4 parameter address rebind");
  if (fixture.scheme == 0) expect(rz_out, zeros_reference, "W4 zero address rebind", 0, 0);
  const R::Args rbound{fixture.scheme == 0 ? rq.view({K, N / 8}) : rq.view({K / 8, N}), rw.view({K / 16, N * 2}), rpermutation};
  rp.run(context, rbound);
  expect(rw, packed_reference, "W4 repack address rebind", 0, 0);
  const G::Args gbound{ra.view({M, K}), rbound.out, pbound.scales_out, rout.view({M, N}), rzero,
      fixture.act_order ? std::optional<Tensor>{rgidx.view({K})} : std::nullopt, rpermutation,
      fixture.has_bias ? std::optional<Tensor>{rbias.view({N})} : std::nullopt};
  gp.run(context, gbound);
  compare(float_bits(rout.download()), legacy_bits, "W4 GEMM address rebind bit exact", 0, 0);
  auto changed = fixture;
  for (auto &value : changed.a) value = -value;
  ra.upload_floats(changed.a);
  gp.run(context, gbound);
  expect(rout, dense_reference<T>(changed), "W4 plan reads live activation contents", atol, rtol);
  auto changed_attrs = gattrs;
  changed_attrs.alpha += .25f;
  const auto saved = float_bits(rout.download());
  rejected = false;
  try { gp.run(context, gbound, changed_attrs); } catch (const std::invalid_argument &) { rejected = true; }
  require(rejected && float_bits(rout.download()) == saved, "W4 changed attributes wrote before rejection");
  // Host replay is retained; attempted CUDA capture fails before any write.
  rout.poison(); stream.sync();
  cuda_check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal), "begin rejected W4 capture");
  rejected = false;
  try { gp.run(context, gbound); } catch (const std::exception &) { rejected = true; }
  cudaGraph_t abandoned{};
  const auto capture_status = cudaStreamEndCapture(stream.value, &abandoned);
  if (abandoned) cuda_check(cudaGraphDestroy(abandoned), "destroy rejected W4 capture");
  require(capture_status == cudaSuccess || capture_status == cudaErrorStreamCaptureInvalidated, "unexpected W4 capture termination");
  if (capture_status != cudaSuccess) cudaGetLastError();
  require(rejected, "W4 was unexpectedly accepted inside a device graph");
  for (auto value : rout.download()) require(std::isnan(float(value)), "W4 wrote while rejecting capture");
  if (fixture.act_order) {
    // Exercise original partial-K algorithm even when local/global scale
    // counts coincide. Shared cases additionally cover a larger global table.
    const G::Attrs partial{1, fixture.group, false, fixture.alpha};
    auto plan = functional::prepare_w4_marlin_gemm_args(context, gbound, partial);
    Storage scratch(plan.workspace_size_in_bytes());
    context.workspace = scratch.data; context.workspace_size_in_bytes = scratch.bytes;
    plan.run(context, gbound);
    expect(rout, dense_reference<T>(changed), "modern partial-K W4 host replay", atol, rtol);
  }
  std::cout << "CHECK " << label << " modern_contracts=3 old_new_bit_exact=true address_content_rebind=true capture_rejected=true\n";
#endif
}
} // namespace

int main() {
  try {
    int count = 0;
    cuda_check(cudaGetDeviceCount(&count), "device count");
    require(count > 0, "W4 tests require an actual NVIDIA device");
    cuda_check(cudaSetDevice(0), "set device");
    cudaDeviceProp properties{};
    cuda_check(cudaGetDeviceProperties(&properties, 0), "device properties");
    require(properties.major >= 8, "W4 recipe requires SM80 or newer");
    std::cout << "DEVICE " << properties.name << " sm=" << properties.major
              << properties.minor << '\n';
    std::cout << "SCOPE W4MarlinParameters/Repack/Gemm; K=128 N=64 M=2; "
                 "independent CPU bit layouts and dense numerical oracle; no "
                 "Torch/no performance claim\n";
    Suite suite;
    suite.run("w4_awq_fp16_group32_bias_alpha", [&] {
      pipeline<__half>(suite.stream, Fixture(0, 32, false, true, .5f),
                       "AWQ-FP16-group32");
    });
    suite.run("w4_gptq_fp16_group32_bias_alpha", [&] {
      pipeline<__half>(suite.stream, Fixture(1, 32, false, true, 1.25f),
                       "GPTQ-FP16-group32");
    });
    suite.run("w4_awq_fp16_channelwise", [&] {
      pipeline<__half>(suite.stream, Fixture(0, -1, false, false, 1.f),
                       "AWQ-FP16-channelwise");
    });
    suite.run("w4_gptq_fp16_channelwise", [&] {
      pipeline<__half>(suite.stream, Fixture(1, -1, false, false, 1.f),
                       "GPTQ-FP16-channelwise");
    });
    suite.run("w4_gptq_fp16_act_order_full_k", [&] {
      pipeline<__half>(suite.stream, Fixture(1, 32, true, true, .75f),
                       "GPTQ-FP16-act-order");
    });
    suite.run("w4_awq_bf16_group32", [&] {
      pipeline<__nv_bfloat16>(suite.stream, Fixture(0, 32, false, true, .5f),
                              "AWQ-BF16-group32");
    });
    suite.run("w4_gptq_bf16_group32", [&] {
      pipeline<__nv_bfloat16>(suite.stream, Fixture(1, 32, false, true, 1.25f),
                              "GPTQ-BF16-group32");
    });
    require(suite.passed.size() + suite.failed.size() == 7,
            "W4 pipeline inventory mismatch");
    std::cout << "UNTESTED W4 distributed partial-K tensor-parallel shards; "
                 "large M; "
                 "multi-device/concurrent execution\n";
    std::cout
        << "SUMMARY public_operators=3 pipeline_cases=7 passed_cases="
        << suite.passed.size() << " failed_cases=" << suite.failed.size()
        << " parameters_layout_oracle=host_bit_exact "
           "repack_layout_oracle=host_bit_exact full_sdk_qualified=false\n";
    return suite.failed.empty() ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << "FATAL " << error.what() << '\n';
    return 2;
  }
}

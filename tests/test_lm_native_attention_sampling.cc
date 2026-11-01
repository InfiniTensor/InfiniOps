// Public API fixtures shared by the old and candidate SDKs. FP16 attention
// tolerances inherit the fixed upstream tests (2e-3 absolute and relative).
#include "lm_nvidia_fixture.h"

using namespace lm_nvidia_test;
namespace {
std::vector<float> values(std::size_t count, int offset) {
  std::vector<float> result(count);
  for (std::size_t i = 0; i < count; ++i)
    result[i] = float((int(i * 7) + offset) % 17 - 8) / 16.f;
  return result; // binary fractions are exactly representable in FP16
}

// Dense scalar softmax attention, independent of native Flash launch/layout.
std::vector<float> attention(const std::vector<float> &q,
                             const std::vector<float> &k,
                             const std::vector<float> &v,
                             const std::vector<int> &q_offsets,
                             const std::vector<int> &k_offsets, int dim) {
  std::vector<float> result(q.size());
  for (std::size_t batch = 0; batch + 1 < q_offsets.size(); ++batch) {
    for (int row = q_offsets[batch]; row < q_offsets[batch + 1]; ++row) {
      std::vector<double> scores;
      for (int token = k_offsets[batch]; token < k_offsets[batch + 1];
           ++token) {
        double score = 0;
        for (int d = 0; d < dim; ++d)
          score += double(q[row * dim + d]) * k[token * dim + d];
        scores.push_back(score / std::sqrt(double(dim)));
      }
      const double peak = *std::max_element(scores.begin(), scores.end());
      double denominator = 0;
      for (double &score : scores)
        denominator += (score = std::exp(score - peak));
      for (int d = 0; d < dim; ++d) {
        double sum = 0;
        for (std::size_t token = 0; token < scores.size(); ++token)
          sum += scores[token] / denominator *
                 v[(k_offsets[batch] + token) * dim + d];
        result[row * dim + d] = float(sum);
      }
    }
  }
  return result;
}

void varlen(Suite &suite) {
  suite.run("flash_attn_varlen_func", [&] {
    auto &stream = suite.stream;
    constexpr int d = 32;
    const auto q_host = values(3 * d, 1), k_host = values(4 * d, 2),
               v_host = values(4 * d, 3);
    Buffer<__half> q(stream, q_host), k(stream, k_host), v(stream, v_host),
        out(stream, 3 * d);
    Buffer<int32_t> q_lengths(stream, std::vector<int32_t>{0, 2, 3});
    Buffer<int32_t> k_lengths(stream, std::vector<int32_t>{0, 2, 4});
    const auto expected =
        attention(q_host, k_host, v_host, {0, 2, 3}, {0, 2, 4}, d);
    require(!FlashAttnVarlenFunc::CanMake(
                configuration<FlashAttnVarlenFunc>(), q.view({3, 1, d}),
                k.view({4, 1, d}), v.view({4, 1, d}), q_lengths.view({3}),
                k_lengths.view({3}), int64_t{2}, int64_t{2},
                out.view({3, 1, d})),
            "native varlen short overload unexpectedly enabled");
    const std::optional<Tensor> none;
    both<FlashAttnVarlenFunc>(
        stream, [&] { out.poison(); },
        [&] {
          expect(out, expected, "packed variable attention", 2e-3, 2e-3);
          compare(q.download_floats(), q_host, "attention Q read-only", 0, 0);
          compare(k.download_floats(), k_host, "attention K read-only", 0, 0);
          compare(v.download_floats(), v_host, "attention V read-only", 0, 0);
        },
        q.view({3, 1, d}), k.view({4, 1, d}), v.view({4, 1, d}),
        q_lengths.view({3}), k_lengths.view({3}), none, none, int64_t{2},
        int64_t{2}, 0.0, std::optional<double>{}, false,
        std::vector<int64_t>{-1, -1}, 0.0, false, false, out.view({3, 1, d}),
        none, none);
  });
}

void kv_cache(Suite &suite) {
  suite.run("flash_attn_with_kvcache", [&] {
    auto &stream = suite.stream;
    constexpr int d = 32, capacity = 4;
    const auto q_host = values(2 * d, 4), k_host = values(2 * capacity * d, 5),
               v_host = values(2 * capacity * d, 6);
    Buffer<__half> q(stream, q_host), k(stream, k_host), v(stream, v_host),
        out(stream, 2 * d);
    const std::vector<int32_t> initial_lengths{2, 3};
    Buffer<int32_t> lengths(stream, initial_lengths);
    auto expected_k = k_host, expected_v = v_host;
    std::vector<float> packed_k, packed_v;
    std::vector<int> offsets{0};
    for (int batch = 0; batch < 2; ++batch) {
      const int length = initial_lengths[batch];
      for (int token = 0; token < length; ++token)
        for (int axis = 0; axis < d; ++axis) {
          packed_k.push_back(expected_k[(batch * capacity + token) * d + axis]);
          packed_v.push_back(expected_v[(batch * capacity + token) * d + axis]);
        }
      offsets.push_back(offsets.back() + length);
    }
    const auto expected =
        attention(q_host, packed_k, packed_v, {0, 1, 2}, offsets, d);
    FlashAttnWithKvcacheConfig config(3);
    config.set_implementation_index(0);
    const std::optional<Tensor> none;
    require(!FlashAttnWithKvcache::CanMake(
                config, q.view({2, 1, 1, d}), k.view({2, capacity, 1, d}),
                v.view({2, capacity, 1, d}),
                std::optional<Tensor>{q.view({2, 1, 1, d})},
                std::optional<Tensor>{q.view({2, 1, 1, d})}, none, none,
                std::optional<Tensor>{lengths.view({2})}, none, none, none,
                none, std::optional<double>{}, false,
                std::vector<int64_t>{-1, -1}, 0.0, true, int64_t{0}, false,
                out.view({2, 1, 1, d}), none),
            "native KV append unexpectedly enabled");
    both_with_config<FlashAttnWithKvcache>(
        stream, config,
        [&] {
          k.upload_floats(k_host);
          v.upload_floats(v_host);
          lengths.upload(initial_lengths);
          out.poison();
        },
        [&] {
          expect(out, expected, "read-only KV attention", 2e-3, 2e-3);
          compare(k.download_floats(), expected_k, "KV K remains read-only", 0,
                  0);
          compare(v.download_floats(), expected_v, "KV V remains read-only", 0,
                  0);
          compare(lengths.download(), initial_lengths,
                  "KV lengths remain caller-owned", 0, 0);
        },
        q.view({2, 1, 1, d}), k.view({2, capacity, 1, d}),
        v.view({2, capacity, 1, d}), none, none, none, none,
        std::optional<Tensor>{lengths.view({2})}, none, none, none, none,
        std::optional<double>{}, false, std::vector<int64_t>{-1, -1}, 0.0, true,
        int64_t{0}, false, out.view({2, 1, 1, d}), none);
  });
}

void sampling(Suite &suite) {
  suite.run("top_k_top_p_sampling_from_logits", [&] {
    auto &stream = suite.stream;
    Buffer<float> logits(
        stream, std::vector<float>{1, 3, -2, 0, 5, 4, 2, 1, 0, 1, 7, -1});
    Buffer<int64_t> out(stream, 2);
    std::vector<int64_t> top_k{1, 1};
    std::vector<float> top_p{0.7f, 1.f};
    std::vector<int64_t> selected_rows{2, 0};
    const Device host(Device::Type::kCpu);
    const Tensor tk(top_k.data(), {2}, DataType::kInt64, host);
    const Tensor tp(top_p.data(), {2}, DataType::kFloat32, host);
    const std::optional<Tensor> indices{
        Tensor(selected_rows.data(), {2}, DataType::kInt64, host)};
    const auto config = configuration<TopKTopPSamplingFromLogits>();
    require(config.implementation_index() == 16,
            "sampling legacy slot changed");
    std::vector<int32_t> wrong_rows{2, 0};
    bool rejected = false;
    try {
      TopKTopPSamplingFromLogits::Make(
          config, logits.view({3, 4}), tk, tp,
          std::optional<Tensor>{
              Tensor(wrong_rows.data(), {2}, DataType::kInt32, host)},
          std::string{"joint"}, true, false, std::optional<int64_t>{123},
          std::optional<int64_t>{0}, out.view({2}));
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected,
            "mismatched sampling index/output dtype unexpectedly accepted");
    // With top-k=1, both filter orders have a unique mathematical result,
    // independent of seed/offset and random implementation details.
    for (const std::string order : {"top_k_first", "joint"}) {
      both<TopKTopPSamplingFromLogits>(
          stream, [&] { out.poison(); },
          [&] {
            expect(out, std::vector<int64_t>{2, 1},
                   "sampling selected-row argmax");
            require(top_k == std::vector<int64_t>({1, 1}) &&
                        top_p == std::vector<float>({0.7f, 1.f}),
                    "sampling modified host controls");
          },
          logits.view({3, 4}), tk, tp, indices, order, true, false,
          std::optional<int64_t>{123}, std::optional<int64_t>{0},
          out.view({2}));
      auto plan = TopKTopPSamplingFromLogits::Make(
          config, logits.view({3, 4}), tk, tp, indices, order, true, false,
          std::optional<int64_t>{123}, std::optional<int64_t>{0},
          out.view({2}));
      Storage workspace(plan->workspace_size_in_bytes());
      Handle handle;
      handle.set_stream(stream.value);
      handle.set_workspace(workspace.data);
      handle.set_workspace_size_in_bytes(workspace.bytes);
      out.poison();
      (*plan)(handle, logits.view({3, 4}), tk, tp, indices, order, true, false,
              std::optional<int64_t>{321}, std::optional<int64_t>{100},
              out.view({2}));
      stream.sync();
      expect(out, std::vector<int64_t>{2, 1}, "dynamic sampling seed/offset");
    }
  });
}
} // namespace

int main() {
  try {
    cuda_check(cudaSetDevice(0), "set device");
    Suite suite;
    varlen(suite);
    kv_cache(suite);
    sampling(suite);
    require(suite.passed.size() + suite.failed.size() == 3,
            "attention/sampling case inventory mismatch");
    std::cout << "SUMMARY executed_operators=3 passed_cases="
              << suite.passed.size() << " failed_cases=" << suite.failed.size()
              << " full_sdk_qualified=false\n";
    return suite.failed.empty() ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << "FATAL " << error.what() << '\n';
    return 2;
  }
}

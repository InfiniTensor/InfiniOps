// Identical installed-SDK test for old and new InfiniOps. This is an instance
// replay protocol oracle, not a recommendation for new operator semantics.
// The frozen old providers deliberately differ in which scalar arguments are
// live. See native/cpu/ops/{add,rms_norm,gemm,fill},
// native/cuda/ops/{fill,softmax} and native/cuda/nvidia/ops/layer_norm in
// pinned Ops 1ca4777610d77e90.
#include "lm_nvidia_fixture.h"
#include <memory>
#include <tuple>

using namespace infini::ops;
using namespace lm_nvidia_test;

namespace {
struct Cases {
  std::size_t passed = 0, failed = 0;
  std::size_t matrix_allowed = 0, matrix_rejected = 0, matrix_unsupported = 0;
  template <class Body> void run(const char *name, Body body) {
    std::cout << "RUN " << name << std::endl;
    try {
      body();
      ++passed;
      std::cout << "PASS " << name << std::endl;
    } catch (const std::exception &error) {
      ++failed;
      std::cerr << "FAIL " << name << ": " << error.what() << std::endl;
    }
  }
};

Tensor host_view(std::vector<float> &data, Tensor::Shape shape) {
  return Tensor(data.data(), std::move(shape), DataType::kFloat32,
                Device(Device::Type::kCpu));
}
template <class Key> Config cpu_config() {
  return Key::DefaultConfig(Device::Type::kCpu);
}

template <class Action>
void native_rejects(Action action, const char *expected_message) {
  try {
    action();
  } catch (const std::invalid_argument &error) {
    require(std::string(error.what()) == expected_message,
            std::string("wrong rejection origin: ") + error.what());
    std::cout << "OBSERVED_NATIVE_REJECTION " << error.what() << std::endl;
    return;
  } catch (const std::exception &error) {
    throw std::runtime_error(std::string("wrong rejection type/origin: ") +
                             error.what());
  }
  throw std::runtime_error("native frozen argument unexpectedly accepted");
}

void cpu_cases(Cases &cases) {
  cases.run("cpu_add_live_alpha_a_b_a", [] {
    Handle handle;
    std::vector<float> a{1, 2, 3, 4}, b{5, 6, 7, 8}, out(4, -99);
    auto x = host_view(a, {2, 2}), y = host_view(b, {2, 2});
    auto z = host_view(out, {2, 2});
    auto instance = Add::Make(cpu_config<Add>(), x, y, 2.0, z);
    (*instance)(handle, x, y, 2.0, z);
    compare(out, std::vector<float>{11, 14, 17, 20}, "Add alpha A");
    std::fill(out.begin(), out.end(), -99);
    (*instance)(handle, x, y, -0.5, z);
    compare(out, std::vector<float>{-1.5, -1, -0.5, 0}, "Add alpha B");
    std::fill(out.begin(), out.end(), -99);
    (*instance)(handle, x, y, 2.0, z);
    compare(out, std::vector<float>{11, 14, 17, 20}, "Add alpha A again");
  });
  cases.run("cpu_add_full_to_short_uses_one", [] {
    Handle handle;
    std::vector<float> a{1, 2}, b{5, 6}, out(2, -99);
    auto x = host_view(a, {2}), y = host_view(b, {2}), z = host_view(out, {2});
    auto instance = Add::Make(cpu_config<Add>(), x, y, 2.0, z);
    (*instance)(handle, x, y, -0.5, z);
    compare(out, std::vector<float>{-1.5, -1}, "Add full");
    (*instance)(handle, x, y, z);
    compare(out, std::vector<float>{6, 8}, "Add short uses 1, not ctor/last");
  });
  cases.run("cpu_rms_live_eps_a_b_a", [] {
    Handle handle;
    std::vector<float> a{3, 4}, weight{2, 1}, out(2, -99);
    auto x = host_view(a, {1, 2}), w = host_view(weight, {2});
    auto z = host_view(out, {1, 2});
    auto instance = RmsNorm::Make(cpu_config<RmsNorm>(), x, w, 3.5f, z);
    (*instance)(handle, x, w, 3.5f, z);
    compare(out, std::vector<float>{1.5f, 1}, "RmsNorm eps A");
    (*instance)(handle, x, w, 12.5f, z);
    compare(out, std::vector<float>{1.2f, 0.8f}, "RmsNorm eps B");
    (*instance)(handle, x, w, 3.5f, z);
    compare(out, std::vector<float>{1.5f, 1}, "RmsNorm eps A again");
  });
  cases.run("cpu_rms_full_to_short_uses_ctor", [] {
    Handle handle;
    std::vector<float> a{3, 4}, weight{2, 1}, out(2, -99);
    auto x = host_view(a, {1, 2}), w = host_view(weight, {2});
    auto z = host_view(out, {1, 2});
    auto instance = RmsNorm::Make(cpu_config<RmsNorm>(), x, w, 3.5f, z);
    (*instance)(handle, x, w, 12.5f, z);
    compare(out, std::vector<float>{1.2f, 0.8f}, "RmsNorm full");
    (*instance)(handle, x, w, z);
    compare(out, std::vector<float>{1.5f, 1}, "RmsNorm short ctor eps");
  });
  cases.run("cpu_gemm_live_alpha_a_b_a", [] {
    Handle handle;
    std::vector<float> a{1, 2, 3, 4}, b{5, 6, 7, 8}, out(4, -99);
    auto x = host_view(a, {2, 2}), y = host_view(b, {2, 2});
    auto z = host_view(out, {2, 2});
    auto instance =
        Gemm::Make(cpu_config<Gemm>(), x, y, std::nullopt, 2.0f, 0.0f, 0, 0, z);
    (*instance)(handle, x, y, std::nullopt, 2.0f, 0.0f, 0, 0, z);
    compare(out, std::vector<float>{38, 44, 86, 100}, "Gemm alpha A");
    (*instance)(handle, x, y, std::nullopt, -1.0f, 0.0f, 0, 0, z);
    compare(out, std::vector<float>{-19, -22, -43, -50}, "Gemm alpha B");
    (*instance)(handle, x, y, std::nullopt, 2.0f, 0.0f, 0, 0, z);
    compare(out, std::vector<float>{38, 44, 86, 100}, "Gemm alpha A again");
  });
  cases.run("cpu_gemm_beta_ignored_without_c", [] {
    Handle handle;
    std::vector<float> a{1, 2, 3, 4}, b{5, 6, 7, 8}, out(4, -99);
    auto x = host_view(a, {2, 2}), y = host_view(b, {2, 2});
    auto z = host_view(out, {2, 2});
    // EffectiveBeta ignores ctor and live beta when C is absent. C itself is
    // unsupported; deliberately do not convert this into a BLAS C test.
    auto instance = Gemm::Make(cpu_config<Gemm>(), x, y, std::nullopt, 1.0f,
                               17.0f, 0, 0, z);
    for (float beta : {0.0f, 9.0f, -2.0f}) {
      std::fill(out.begin(), out.end(), 123.0f);
      (*instance)(handle, x, y, std::nullopt, 1.0f, beta, 0, 0, z);
      compare(out, std::vector<float>{19, 22, 43, 50}, "Gemm beta ignored");
    }
  });
  cases.run("cpu_gemm_live_square_transposes", [] {
    Handle handle;
    std::vector<float> a{1, 2, 3, 4}, b{5, 6, 7, 8}, out(4, -99);
    auto x = host_view(a, {2, 2}), y = host_view(b, {2, 2});
    auto z = host_view(out, {2, 2});
    auto instance = Gemm::Make(cpu_config<Gemm>(), x, y, z);
    // Only square matrices: old Make fixes m/n/k and strides. This does not
    // assert that changing transpose on rectangular metadata is supported.
    (*instance)(handle, x, y, std::nullopt, 1.0f, 0.0f, 0, 0, z);
    compare(out, std::vector<float>{19, 22, 43, 50}, "Gemm NN");
    (*instance)(handle, x, y, std::nullopt, 1.0f, 0.0f, 1, 0, z);
    compare(out, std::vector<float>{26, 30, 38, 44}, "Gemm TN");
    (*instance)(handle, x, y, std::nullopt, 1.0f, 0.0f, 0, 1, z);
    compare(out, std::vector<float>{17, 23, 39, 53}, "Gemm NT");
    (*instance)(handle, x, y, std::nullopt, 1.0f, 0.0f, 1, 1, z);
    compare(out, std::vector<float>{23, 31, 34, 46}, "Gemm TT");
    (*instance)(handle, x, y, std::nullopt, 1.0f, 0.0f, 0, 0, z);
    compare(out, std::vector<float>{19, 22, 43, 50}, "Gemm NN again");
  });
  cases.run("cpu_gemm_full_to_short_uses_ctor", [] {
    Handle handle;
    std::vector<float> a{1, 2, 3, 4}, b{5, 6, 7, 8}, out(4, -99);
    auto x = host_view(a, {2, 2}), y = host_view(b, {2, 2});
    auto z = host_view(out, {2, 2});
    auto instance =
        Gemm::Make(cpu_config<Gemm>(), x, y, std::nullopt, 2.0f, 0.0f, 1, 0, z);
    (*instance)(handle, x, y, std::nullopt, 3.0f, 0.0f, 0, 1, z);
    compare(out, std::vector<float>{51, 69, 117, 159}, "Gemm live full NT");
    (*instance)(handle, x, y, z);
    compare(out, std::vector<float>{52, 60, 76, 88},
            "Gemm short ctor alpha/TN");
  });
  cases.run("cpu_fill_native_frozen_value_rejection", [] {
    Handle handle;
    std::vector<float> a{1, 2}, out(2, -99);
    auto x = host_view(a, {2}), z = host_view(out, {2});
    auto instance = Fill::Make(cpu_config<Fill>(), x, 2.0, z);
    (*instance)(handle, x, 2.0, z);
    compare(out, std::vector<float>{2, 2}, "CPU Fill initial");
    std::fill(out.begin(), out.end(), -99);
    native_rejects([&] { (*instance)(handle, x, 3.0, z); },
                   "CPU Fill metadata/value changed after Make");
    compare(out, std::vector<float>{-99, -99},
            "CPU Fill rejected before write");
    (*instance)(handle, x, 2.0, z);
    compare(out, std::vector<float>{2, 2}, "CPU Fill valid after rejection");
  });
}

void gpu_cases(Cases &cases) {
  cuda_check(cudaSetDevice(0), "select device");
  Stream stream;
  cases.run("gpu_fill_live_value_a_b_a", [&] {
    Buffer<float> a(stream, std::vector<float>{1, 2, 3, 4}), out(stream, 4);
    auto x = a.view({2, 2}), z = out.view({2, 2});
    auto instance = Fill::Make(configuration<Fill>(), x, 2.0, z);
    Storage scratch(instance->workspace_size_in_bytes());
    Handle handle;
    handle.set_stream(stream.value);
    handle.set_workspace(scratch.data);
    handle.set_workspace_size_in_bytes(scratch.bytes);
    for (double value : {2.0, -3.0, 2.0}) {
      out.poison();
      (*instance)(handle, x, value, z);
      expect(out, std::vector<float>(4, static_cast<float>(value)),
             "GPU Fill live value");
    }
  });
  cases.run("gpu_layernorm_native_frozen_eps_rejection", [&] {
    Buffer<float> a(stream, std::vector<float>{1, 3});
    Buffer<float> weight(stream, std::vector<float>{2, 1}), out(stream, 2);
    auto x = a.view({1, 2}), w = weight.view({2}), z = out.view({1, 2});
    auto instance = LayerNorm::Make(configuration<LayerNorm>(), x, w,
                                    std::nullopt, 0.25f, z);
    Storage scratch(instance->workspace_size_in_bytes());
    Handle handle;
    handle.set_stream(stream.value);
    handle.set_workspace(scratch.data);
    handle.set_workspace_size_in_bytes(scratch.bytes);
    const std::vector<float> expected{-2.0f / std::sqrt(1.25f),
                                      1.0f / std::sqrt(1.25f)};
    (*instance)(handle, x, w, std::nullopt, 0.25f, z);
    expect(out, expected, "LayerNorm ctor eps");
    out.upload(std::vector<float>{19, -17});
    native_rejects(
        [&] { (*instance)(handle, x, w, std::nullopt, 0.5f, z); },
        "NVIDIA LayerNorm call metadata or alias changed after Make");
    expect(out, std::vector<float>{19, -17}, "LayerNorm rejected before write");
    (*instance)(handle, x, w, std::nullopt, 0.25f, z);
    expect(out, expected, "LayerNorm valid after rejection");
  });
  cases.run("gpu_softmax_live_dim_dtype_ignored_ctor_axis", [&] {
    Buffer<float> a(stream, std::vector<float>{0, 1, 2, 4}), out(stream, 4);
    auto x = a.view({2, 2}), z = out.view({2, 2});
    auto instance =
        Softmax::Make(configuration<Softmax>(), x, int64_t{1},
                      std::optional<DataType>{DataType::kFloat32}, z);
    Storage scratch(instance->workspace_size_in_bytes());
    Handle handle;
    handle.set_stream(stream.value);
    handle.set_workspace(scratch.data);
    handle.set_workspace_size_in_bytes(scratch.bytes);
    const float first = 1.0f / (1.0f + std::exp(1.0f));
    const float second = 1.0f / (1.0f + std::exp(2.0f));
    const std::vector<float> expected{first, 1 - first, second, 1 - second};
    (*instance)(handle, x, int64_t{1},
                std::optional<DataType>{DataType::kFloat32}, z);
    expect(out, expected, "Softmax ctor axis");
    out.poison();
    (*instance)(handle, x, int64_t{0},
                std::optional<DataType>{DataType::kFloat16}, z);
    expect(out, expected, "Softmax ignores changed axis and dtype");
    out.poison();
    (*instance)(handle, x, int64_t{99},
                std::optional<DataType>{DataType::kFloat64}, z);
    expect(out, expected, "Softmax ignores invalid live axis/dtype");
    out.poison();
    (*instance)(handle, x, int64_t{1},
                std::optional<DataType>{DataType::kFloat32}, z);
    expect(out, expected, "Softmax ctor axis again");
  });
  stream.sync();
}
enum class MatrixResult { Allowed, NativeRejected, MakeUnsupported };

// Every directed edge prepares a fresh A instance, verifies A, exercises B,
// then verifies A again on that same object. Unsupported Make is counted
// separately and never described as successful operator execution.
template <class Key, class A, class B, class Reset, class VerifyA,
          class VerifyB, class VerifyUnwritten>
void matrix_edge(Cases &cases, const char *name, const char *device,
                 Config config, const A &a, const B &b, MatrixResult expected,
                 const char *reason, Reset reset, VerifyA verify_a,
                 VerifyB verify_b, VerifyUnwritten verify_unwritten,
                 Stream *stream = nullptr, bool canonical = true) {
  cases.run(name, [&] {
    const bool can_make = std::apply(
        [&](const auto &...args) { return Key::CanMake(config, args...); }, a);
    auto make = [&] {
      return std::apply(
          [&](const auto &...args) { return Key::Make(config, args...); }, a);
    };
    reset();
    if (expected == MatrixResult::MakeUnsupported) {
      require(!can_make, "expected unsupported constructor became available");
      bool rejected = false;
      try {
        auto instance = make();
        (void)instance;
      } catch (const std::invalid_argument &error) {
        require(std::string(error.what()) == reason,
                std::string("wrong Make rejection: ") + error.what());
        rejected = true;
      }
      require(rejected, "unsupported Make unexpectedly returned an instance");
      verify_unwritten();
      ++cases.matrix_unsupported;
    } else {
      require(can_make, "expected constructor is not supported");
      auto instance = make();
      require(bool(instance), "Make returned null");
      const auto bytes = instance->workspace_size_in_bytes();
      std::vector<std::byte> host_scratch;
      std::unique_ptr<Storage> gpu_scratch;
      Handle handle;
      if (stream) {
        gpu_scratch = std::make_unique<Storage>(bytes);
        handle.set_stream(stream->value);
        handle.set_workspace(gpu_scratch->data);
      } else {
        host_scratch.resize(bytes);
        handle.set_workspace(host_scratch.data());
      }
      handle.set_workspace_size_in_bytes(bytes);
      auto call = [&](const auto &args) {
        std::apply(
            [&](const auto &...values) { (*instance)(handle, values...); },
            args);
      };
      call(a);
      verify_a();
      reset();
      if (expected == MatrixResult::NativeRejected) {
        native_rejects([&] { call(b); }, reason);
        verify_unwritten();
        ++cases.matrix_rejected;
      } else {
        call(b);
        verify_b();
        ++cases.matrix_allowed;
      }
      reset();
      call(a);
      verify_a();
    }
    const char *status = expected == MatrixResult::Allowed
                             ? "ALLOWED_AND_CORRECT"
                         : expected == MatrixResult::NativeRejected
                             ? "NATIVE_REJECTED"
                             : "MAKE_UNSUPPORTED_NOT_EXECUTED";
    std::cout << "MATRIX_JSON={\"id\":\"" << name << "\",\"device\":\""
              << device << "\",\"requested_implementation_index\":"
              << config.implementation_index() << ",\"selection_mode\":\""
              << (config.implementation_index() ==
                          std::numeric_limits<std::size_t>::max()
                      ? "automatic"
                      : "explicit")
              << "\""
              << ",\"canonical_direction\":" << (canonical ? "true" : "false")
              << ",\"status\":\"" << status << "\",\"reason\":\"" << reason
              << "\",\"cross_call_executed\":"
              << (expected == MatrixResult::MakeUnsupported ? "false" : "true")
              << ",\"cross_call_numerically_verified\":"
              << (expected == MatrixResult::Allowed ? "true" : "false") << "}"
              << std::endl;
  });
}

void cpu_matrix(Cases &cases) {
  std::vector<float> av{1, 2, 3, 4}, bv{5, 6, 7, 8}, output(4, -99);
  auto x = host_view(av, {2, 2}), y = host_view(bv, {2, 2});
  auto z = host_view(output, {2, 2});
  auto reset = [&] { std::fill(output.begin(), output.end(), -99); };
  auto unchanged = [&] {
    compare(output, std::vector<float>(4, -99), "rejected matrix write");
  };
  auto verify = [&](std::vector<float> expected) {
    return
        [&, expected] { compare(output, expected, "matrix numerical result"); };
  };
  auto add_short = std::make_tuple(x, y, z);
  auto add_full = std::make_tuple(x, y, 2.0, z);
  matrix_edge<Add>(cases, "Add.short_to_full", "cpu", cpu_config<Add>(),
                   add_short, add_full, MatrixResult::Allowed, "", reset,
                   verify({6, 8, 10, 12}), verify({11, 14, 17, 20}), unchanged);
  matrix_edge<Add>(cases, "Add.full_to_short", "cpu", cpu_config<Add>(),
                   add_full, add_short, MatrixResult::Allowed, "", reset,
                   verify({11, 14, 17, 20}), verify({6, 8, 10, 12}), unchanged);
  const auto scalar_fill = std::make_tuple(x, 2.0, z);
  const auto tensor_fill = std::make_tuple(x, y, z);
  matrix_edge<Fill>(cases, "Fill.scalar_to_tensor", "cpu", cpu_config<Fill>(),
                    scalar_fill, tensor_fill, MatrixResult::NativeRejected,
                    "CPU Fill does not supply a Tensor-valued provider", reset,
                    verify({2, 2, 2, 2}), verify({}), unchanged);
  matrix_edge<Fill>(
      cases, "Fill.tensor_to_scalar", "cpu", cpu_config<Fill>(), tensor_fill,
      scalar_fill, MatrixResult::MakeUnsupported,
      "requested operator implementation does not support these parameters",
      reset, verify({}), verify({}), unchanged);
  auto gemm_short = std::make_tuple(x, y, z);
  auto gemm_full = std::make_tuple(
      x, y, std::optional<Tensor>{}, std::optional<float>{2},
      std::optional<float>{0}, std::optional<int>{1}, std::optional<int>{0}, z);
  matrix_edge<Gemm>(cases, "Gemm.short_to_full", "cpu", cpu_config<Gemm>(),
                    gemm_short, gemm_full, MatrixResult::Allowed, "", reset,
                    verify({19, 22, 43, 50}), verify({52, 60, 76, 88}),
                    unchanged);
  matrix_edge<Gemm>(cases, "Gemm.full_to_short", "cpu", cpu_config<Gemm>(),
                    gemm_full, gemm_short, MatrixResult::Allowed, "", reset,
                    verify({52, 60, 76, 88}), verify({52, 60, 76, 88}),
                    unchanged);
  std::vector<float> nv{3, 4}, wv{2, 1}, norm_out(2, -99);
  auto n = host_view(nv, {1, 2}), w = host_view(wv, {2}),
       no = host_view(norm_out, {1, 2});
  auto norm_reset = [&] { std::fill(norm_out.begin(), norm_out.end(), -99); };
  auto norm_unwritten = [&] {
    compare(norm_out, std::vector<float>(2, -99), "Rms rejected write");
  };
  auto default_norm = [&] {
    compare(
        norm_out,
        std::vector<double>{6 / std::sqrt(12.500001), 4 / std::sqrt(12.500001)},
        "Rms default ctor");
  };
  auto custom_norm = [&] {
    compare(norm_out, std::vector<float>{1.5f, 1}, "Rms saved ctor");
  };
  auto norm_short = std::make_tuple(n, w, no);
  auto norm_full = std::make_tuple(n, w, 3.5f, no);
  matrix_edge<RmsNorm>(cases, "RmsNorm.short_to_full", "cpu",
                       cpu_config<RmsNorm>(), norm_short, norm_full,
                       MatrixResult::Allowed, "", norm_reset, default_norm,
                       custom_norm, norm_unwritten);
  matrix_edge<RmsNorm>(cases, "RmsNorm.full_to_short", "cpu",
                       cpu_config<RmsNorm>(), norm_full, norm_short,
                       MatrixResult::Allowed, "", norm_reset, custom_norm,
                       custom_norm, norm_unwritten);
}

void gpu_elementary_matrix(Cases &cases, Stream &stream) {
  Buffer<int64_t> ids(stream, std::vector<int64_t>{1, 0});
  Buffer<float> weights(stream, std::vector<float>{10, 20, 30, 40});
  Buffer<float> output(stream, 4);
  auto i = ids.view({2}), w = weights.view({2, 2}), z = output.view({2, 2});
  auto reset = [&] { output.upload(std::vector<float>(4, -99)); };
  auto unchanged = [&] {
    expect(output, std::vector<float>(4, -99), "GPU matrix rejected write");
  };
  auto lookup = [&] {
    expect(output, std::vector<float>{30, 40, 10, 20}, "Embedding lookup");
  };
  const auto full =
      std::make_tuple(i, w, std::optional<int64_t>{1}, std::optional<double>{},
                      3.0, true, false, z);
  const auto short_args = std::make_tuple(i, w, z);
  const auto deprecated = std::make_tuple(i, w, int64_t{0}, false, true, z);
  auto edge = [&](const char *name, const auto &a, const auto &b) {
    matrix_edge<Embedding>(cases, name, "nvidia", configuration<Embedding>(), a,
                           b, MatrixResult::Allowed, "", reset, lookup, lookup,
                           unchanged, &stream);
  };
  edge("Embedding.full_to_short", full, short_args);
  edge("Embedding.full_to_deprecated", full, deprecated);
  edge("Embedding.short_to_full", short_args, full);
  edge("Embedding.short_to_deprecated", short_args, deprecated);
  edge("Embedding.deprecated_to_full", deprecated, full);
  edge("Embedding.deprecated_to_short", deprecated, short_args);
  Buffer<float> a(stream, std::vector<float>{1, 2, 3, 4});
  Buffer<float> b(stream, std::vector<float>{5, 6, 7, 8});
  const auto tensor = std::make_tuple(a.view({2, 2}), b.view({2, 2}), z);
  const auto scalar = std::make_tuple(a.view({2, 2}), 3.0, z);
  auto tensor_correct = [&] {
    expect(output, std::vector<float>{5, 12, 21, 32}, "Mul tensor");
  };
  auto scalar_correct = [&] {
    expect(output, std::vector<float>{3, 6, 9, 12}, "Mul scalar");
  };
  matrix_edge<Mul>(
      cases, "Mul.tensor_to_scalar", "nvidia", configuration<Mul>(), tensor,
      scalar, MatrixResult::NativeRejected, "Mul prepared for tensor operands",
      reset, tensor_correct, scalar_correct, unchanged, &stream);
  matrix_edge<Mul>(
      cases, "Mul.scalar_to_tensor", "nvidia", configuration<Mul>(), scalar,
      tensor, MatrixResult::NativeRejected, "Mul prepared for a scalar operand",
      reset, scalar_correct, tensor_correct, unchanged, &stream);
}

void gpu_attention_matrix(Cases &cases, Stream &stream) {
  constexpr int d = 32;
  Buffer<__half> q(stream, std::vector<float>(d, 0));
  Buffer<__half> k(stream, std::vector<float>(4 * d, 0));
  std::vector<float> values(4 * d);
  for (int row = 0; row < 4; ++row)
    std::fill(values.begin() + row * d, values.begin() + (row + 1) * d,
              float(1 + 2 * row));
  Buffer<__half> v(stream, values), output(stream, d);
  Buffer<int32_t> q_offsets(stream, std::vector<int32_t>{0, 1});
  Buffer<int32_t> k_offsets(stream, std::vector<int32_t>{0, 4});
  Buffer<int32_t> lengths(stream, std::vector<int32_t>{2});
  const std::optional<Tensor> none;
  auto reset = [&] { output.upload_floats(std::vector<float>(d, -99)); };
  auto unchanged = [&] {
    expect(output, std::vector<float>(d, -99), "attention rejected write", 0,
           0);
  };
  // Q and K are zero, so native softmax attention must average the valid V
  // rows: four rows -> 4; two rows selected by device lengths -> 2.
  auto all_rows = [&] {
    expect(output, std::vector<float>(d, 4), "four-row attention", 2e-3, 2e-3);
  };
  auto two_rows = [&] {
    expect(output, std::vector<float>(d, 2), "device-length attention", 2e-3,
           2e-3);
  };
  const auto var_short =
      std::make_tuple(q.view({1, 1, d}), k.view({4, 1, d}), v.view({4, 1, d}),
                      q_offsets.view({2}), k_offsets.view({2}), int64_t{1},
                      int64_t{4}, output.view({1, 1, d}));
  auto var_full = [&](std::optional<double> scale) {
    return std::make_tuple(
        q.view({1, 1, d}), k.view({4, 1, d}), v.view({4, 1, d}),
        q_offsets.view({2}), k_offsets.view({2}), none, none, int64_t{1},
        int64_t{4}, 0.0, scale, false, std::vector<int64_t>{-1, -1}, 0.0, false,
        false, output.view({1, 1, d}), none, none);
  };
  matrix_edge<FlashAttnVarlenFunc>(
      cases, "FlashAttnVarlen.full_to_short", "nvidia",
      configuration<FlashAttnVarlenFunc>(), var_full({}), var_short,
      MatrixResult::Allowed, "", reset, all_rows, all_rows, unchanged, &stream);
  matrix_edge<FlashAttnVarlenFunc>(
      cases, "FlashAttnVarlen.short_to_full", "nvidia",
      configuration<FlashAttnVarlenFunc>(), var_short, var_full({}),
      MatrixResult::MakeUnsupported,
      "no active operator implementation supports these parameters", reset,
      all_rows, all_rows, unchanged, &stream);
  matrix_edge<FlashAttnVarlenFunc>(
      cases, "FlashAttnVarlen.full_to_short.nondefault_scale", "nvidia",
      configuration<FlashAttnVarlenFunc>(), var_full(0.5), var_short,
      MatrixResult::NativeRejected,
      "native varlen Attention prepared metadata changed", reset, all_rows,
      all_rows, unchanged, &stream, false);

  const auto kv_short =
      std::make_tuple(q.view({1, 1, 1, d}), k.view({1, 4, 1, d}),
                      v.view({1, 4, 1, d}), output.view({1, 1, 1, d}));
  auto kv_full = [&](const auto &length) {
    return std::make_tuple(q.view({1, 1, 1, d}), k.view({1, 4, 1, d}),
                           v.view({1, 4, 1, d}), none, none, none, none, length,
                           none, none, none, none, std::optional<double>{},
                           false, std::vector<int64_t>{-1, -1}, 0.0, true,
                           int64_t{0}, false, output.view({1, 1, 1, d}), none);
  };
  const auto kv_tensor = kv_full(std::optional<Tensor>{lengths.view({1})});
  const auto kv_scalar = kv_full(int64_t{2});
  const auto kv_absent = kv_full(none);
  auto config = configuration<FlashAttnWithKvcache>();
  const char *native_scalar =
      "native KV Attention requires device length metadata";
  const char *native_changed = "native Attention prepared metadata changed";
  const char *make_scalar =
      "no active operator implementation supports these parameters";
  matrix_edge<FlashAttnWithKvcache>(
      cases, "FlashAttnWithKvcache.short_to_tensor", "nvidia", config, kv_short,
      kv_tensor, MatrixResult::NativeRejected, native_changed, reset, all_rows,
      two_rows, unchanged, &stream);
  matrix_edge<FlashAttnWithKvcache>(
      cases, "FlashAttnWithKvcache.short_to_scalar", "nvidia", config, kv_short,
      kv_scalar, MatrixResult::NativeRejected, native_scalar, reset, all_rows,
      two_rows, unchanged, &stream);
  matrix_edge<FlashAttnWithKvcache>(
      cases, "FlashAttnWithKvcache.tensor_to_short", "nvidia", config,
      kv_tensor, kv_short, MatrixResult::NativeRejected, native_changed, reset,
      two_rows, all_rows, unchanged, &stream);
  matrix_edge<FlashAttnWithKvcache>(
      cases, "FlashAttnWithKvcache.tensor_to_scalar", "nvidia", config,
      kv_tensor, kv_scalar, MatrixResult::NativeRejected, native_scalar, reset,
      two_rows, two_rows, unchanged, &stream);
  matrix_edge<FlashAttnWithKvcache>(
      cases, "FlashAttnWithKvcache.scalar_to_short", "nvidia", config,
      kv_scalar, kv_short, MatrixResult::MakeUnsupported, make_scalar, reset,
      two_rows, all_rows, unchanged, &stream);
  matrix_edge<FlashAttnWithKvcache>(
      cases, "FlashAttnWithKvcache.scalar_to_tensor", "nvidia", config,
      kv_scalar, kv_tensor, MatrixResult::MakeUnsupported, make_scalar, reset,
      two_rows, two_rows, unchanged, &stream);
  matrix_edge<FlashAttnWithKvcache>(
      cases, "FlashAttnWithKvcache.short_to_tensor.absent_lengths", "nvidia",
      config, kv_short, kv_absent, MatrixResult::Allowed, "", reset, all_rows,
      all_rows, unchanged, &stream, false);
  matrix_edge<FlashAttnWithKvcache>(
      cases, "FlashAttnWithKvcache.tensor_to_short.absent_lengths", "nvidia",
      config, kv_absent, kv_short, MatrixResult::Allowed, "", reset, all_rows,
      all_rows, unchanged, &stream, false);
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 1 || (argc == 2 && std::string(argv[1]) == "--cpu-only"),
            "usage: test_lm_instance_protocol [--cpu-only]");
    Cases cases;
    cpu_cases(cases);
    cpu_matrix(cases);
    if (argc == 1) {
      gpu_cases(cases);
      Stream stream;
      gpu_elementary_matrix(cases, stream);
      gpu_attention_matrix(cases, stream);
    }
    const std::size_t expected = argc == 1 ? 39 : 17;
    std::cout << "INSTANCE_PROTOCOL_SUMMARY expected=" << expected
              << " passed=" << cases.passed << " failed=" << cases.failed
              << " sdk_qualified=false" << std::endl;
    std::cout << "MATRIX_SUMMARY allowed=" << cases.matrix_allowed
              << " native_rejected=" << cases.matrix_rejected
              << " make_unsupported_not_executed=" << cases.matrix_unsupported
              << " canonical_directions=" << (argc == 1 ? 24 : 8)
              << " additional_parameter_variants=" << (argc == 1 ? 3 : 0)
              << std::endl;
    return cases.failed == 0 && cases.passed == expected ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << "INSTANCE_PROTOCOL_FATAL " << error.what() << std::endl;
    return 1;
  }
}

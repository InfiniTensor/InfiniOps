#include "../ascend_common/device_fixture.h"
#include <infini/ops/testing/rms_norm_suite.h>
#ifndef INFINIOPS_TEST_OLD_SDK
#include <infini/ops/contracts/rms_norm.h>
#endif
#ifdef INFINIOPS_TEST_LEGACY_RMS
#include <infini/ops.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace infini::ops::testing {
template <class Invoke>
void run_ascend_rms_case(const RmsNormCase &fixture, float eps, Invoke invoke) {
  invoke(fixture, eps);
  std::cout << "PASS shared\n";
}
} // namespace infini::ops::testing

namespace {
using namespace infini::ops;
using namespace infini::ops::testing;
using namespace infini::ops::testing::ascend_fixture;

#if defined(INFINIOPS_TEST_LEGACY_RMS) && !defined(INFINIOPS_TEST_OLD_SDK)
void check_fused_rebind(Device device, rt::Stream stream) {
  // The repeatable executor writes both in-place outputs, even after rebinding.
  constexpr size_t width = 64;
  auto row = [](float value) { return std::vector<float>(width, value); };
  Buffer<float> x(stream, row(1)), r(stream, row(1)), w(stream, row(2));
  Buffer<float> next(stream, row(3)), skip(stream, row(1)), scale(stream, row(-1));
  auto view = [&](const Buffer<float> &b) {
    return b.view(device, {1, width}, DataType::kFloat32);
  };
  auto weight = [&](const Buffer<float> &b) {
    return std::optional<Tensor>{b.view(device, {width}, DataType::kFloat32)};
  };
  Handle handle;
  handle.set_stream(stream);
  const auto config = FusedAddRmsNorm::DefaultConfig(device.type());
  auto plan = FusedAddRmsNorm::Make(config, view(x), view(r), weight(w), 0.0f);
  (*plan)(handle, view(x), view(r), weight(w), 0.0f);
  (*plan)(handle, view(next), view(skip), weight(scale), 0.0f);
  for (auto value : next.read())
    require(std::abs(value + 1.0f) < 1e-5f, "rebound normalized output not updated");
  skip.compare(row(4));
  for (auto value : x.read())
    require(std::abs(value - 2.0f) < 1e-5f, "previous normalized output overwritten");
  r.compare(row(2));
  w.compare(row(2));
  scale.compare(row(-1));
}

// Mixed signs and nonuniform weights expose the stored residual's rounding.
template <class T>
void check_rounded_residual(Device device, rt::Stream stream, DataType dtype) {
  constexpr size_t width = 1024;
  std::vector<T> initial(width), offsets(width), weights(width, T::FromFloat(1.f));
  for (size_t i = 0; i < width; ++i) {
    weights[i] = T::FromFloat(1.f + (i % 122) * .00367f);
    initial[i] = T::FromFloat((static_cast<float>((i * 13) % 127) - 63) / 32);
    offsets[i] = T::FromFloat((static_cast<float>((i * 29) % 97) - 48) / 64);
  }
  Buffer<T> x(stream, initial), r(stream, offsets), gamma(stream, weights);
  Buffer<T> reference(stream, initial), skip(stream, offsets);
  auto view = [&](const Buffer<T> &b) { return b.view(device, {1, width}, dtype); };
  auto weight = gamma.view(device, {width}, dtype);
  Handle handle;
  handle.set_stream(stream);
  const auto cfg = FusedAddRmsNorm::DefaultConfig(device.type());
  auto plan = FusedAddRmsNorm::Make(cfg, view(x), view(r), std::optional<Tensor>{weight}, 1e-6f);
  Add::Call(handle, Add::DefaultConfig(device.type()), view(reference), view(skip), view(skip));
  RmsNorm::Call(handle, RmsNorm::DefaultConfig(device.type()), view(skip), weight, 1e-6f, view(reference));
  Buffer<T> next(stream, initial), next_residual(stream, offsets), next_gamma(stream, weights);
  auto verify = [&](const Buffer<T> &in, const Buffer<T> &res, const Buffer<T> &scale) {
    auto rebound = scale.view(device, {width}, dtype);
    (*plan)(handle, view(in), view(res), std::optional<Tensor>{rebound}, 1e-6f);
    require(std::memcmp(res.read().data(), skip.read().data(), width * sizeof(T)) == 0,
            "residual mismatch after low-precision addition");
    require(std::memcmp(in.read().data(), reference.read().data(), width * sizeof(T)) == 0,
            "normalization did not use the rounded residual");
  };
  verify(x, r, gamma);
  verify(next, next_residual, next_gamma);
}
#endif

template <class T>
Tensor view(Device device, const Buffer<T> &buffer, const RmsNormLayout &layout, DataType dtype) {
  auto const_view = buffer.view(device, layout.shape, dtype);
  return Tensor(const_view.data(), layout.shape, dtype, device, layout.strides);
}

template <class T>
void record(const std::vector<T> &values) {
  std::cout << "BITS";
  for (const T &value : values) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(value));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}

template <class T, class W>
void run_case(Device device, rt::Stream stream, const std::string &mode,
              DataType dtype, DataType weight_dtype, const RmsNormLayout &input_layout,
              const RmsNormLayout &output_layout, const std::vector<T> &input,
              const std::vector<W> &weight, const std::vector<T> &initial, float eps) {
  const auto expected = rms_reference(input, weight, initial, input_layout, output_layout, eps);
  auto second_input = input;
  auto second_weight = weight;
  for (auto &value : second_input)
    value = rms_number<T>(-rms_numeric(value));
  for (auto &value : second_weight)
    value = rms_number<W>(0.5L * rms_numeric(value));
  const auto second_expected = rms_reference(second_input, second_weight, initial,
                                              input_layout, output_layout, eps);
  Buffer<T> a(stream, input), b(stream, second_input), o(stream, initial), p(stream, initial);
  Buffer<W> w(stream, weight), v(stream, second_weight);
  const RmsNormLayout weight_layout{{weight.size()}, {1}};
  const auto x = view(device, a, input_layout, dtype), y = view(device, b, input_layout, dtype);
  const auto gamma = view(device, w, weight_layout, weight_dtype);
  const auto next_gamma = view(device, v, weight_layout, weight_dtype);
  const auto out = view(device, o, output_layout, dtype), next = view(device, p, output_layout, dtype);

#ifndef INFINIOPS_TEST_OLD_SDK
  if (mode == "modern" || mode == "mixed") {
    Context context(device);
    context.stream = stream;
    using Contract = contracts::RmsNorm;
    require(!functional::can_prepare_rms_norm(Context(device), {x, gamma, out}, {eps}) &&
                !functional::can_prepare_rms_norm(context, {x, gamma, out}, {-1.0f}),
            "modern RMSNorm accepted an implicit stream or invalid epsilon");
    auto plan = functional::prepare_rms_norm(context, x, gamma, out, {eps});
    require(plan.provider_id() == std::string("pilot.ascend.rms_norm.0:") + Contract::hash &&
                !plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
            "modern RMSNorm selection or capture policy changed");
    Stream foreign;
    Context other(device);
    other.stream = foreign.value;
    bool rejected = false;
    try {
      plan.call(other, {x, gamma, out});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "modern RMSNorm accepted a foreign stream");
    rms_exact(o.read(), initial, "foreign RMSNorm wrote output");
    plan.call(context, {x, gamma, out});
    plan.call(context, {y, next_gamma, next});
    rms_check_output(o.read(), expected, output_layout, "modern RMSNorm");
    rms_check_output(p.read(), second_expected, output_layout, "modern rebound RMSNorm");
  }
#endif
#ifdef INFINIOPS_TEST_LEGACY_RMS
  if (mode != "modern") {
    Handle handle;
    handle.set_stream(stream);
    const auto config = RmsNorm::DefaultConfig(device.type());
    require(config.implementation_index() == 0 &&
                RmsNorm::active_implementation_indices(device.type()) == std::vector<std::size_t>{0} &&
                RmsNorm::CanMake(config, x, gamma, eps, out),
            "legacy RMSNorm slot or long overload changed");
    std::cout << "SHORT_QUERY " << RmsNorm::CanMake(config, x, gamma, out) << '\n';
    // Reverse both outcomes, so the mixed test catches a legacy no-op.
    if (mode == "legacy-call") {
      RmsNorm::Call(handle, config, y, next_gamma, eps, out);
      RmsNorm::Call(handle, config, x, gamma, eps, next);
    } else {
      auto plan = RmsNorm::Make(config, x, gamma, eps, out);
      require(!plan->capture_safe() && plan->workspace_size_in_bytes() == 0,
              "legacy RMSNorm capture or workspace policy changed");
      (*plan)(handle, y, next_gamma, out);
      (*plan)(handle, x, gamma, eps + 1.0f, next);
    }
    rms_check_output(o.read(), second_expected, output_layout, "legacy RMSNorm");
    rms_check_output(p.read(), expected, output_layout, "legacy rebound RMSNorm");
    record(o.read());
    record(p.read());
#ifndef INFINIOPS_TEST_OLD_SDK
    if (mode == "mixed") {
      Context context(device);
      context.stream = stream;
      functional::rms_norm(context, x, gamma, out, {eps});
      rms_check_output(o.read(), expected, output_layout, "modern after legacy RMSNorm");
    }
#endif
  }
#endif
  if (mode == "modern" || mode == "mixed")
    record(o.read());
  rms_exact(a.read(), input, "RMSNorm input storage");
  rms_exact(b.read(), second_input, "RMSNorm alternate input storage");
  rms_exact(w.read(), weight, "RMSNorm weight storage");
  rms_exact(v.read(), second_weight, "RMSNorm alternate weight storage");
}

#ifndef INFINIOPS_TEST_OLD_SDK
void run_alias_and_empty(Device device, rt::Stream stream) {
  Context context(device);
  context.stream = stream;
  const auto dtype = DataType::kFloat32;
  const std::vector<float> initial{1, -1, 2, -2, -37}, weight{2, 3};
  Buffer<float> input(stream, initial), gamma(stream, weight);
  const auto x = input.view(device, {2, 2}, dtype);
  const auto w = gamma.view(device, {2}, dtype);
  auto alias_plan = functional::prepare_rms_norm(context, x, w, x, {0.0f});
  alias_plan.call(context, {x, w, x});
  rms_check_output(input.read(), std::vector<float>{2, -3, 2, -3, -37},
                   RmsNormLayout{{2, 2}, {2, 1}}, "Ascend exact alias");
  const auto empty = input.view(device, {0, 2}, dtype);
  const auto before = input.read();
  functional::rms_norm(context, empty, w, empty);
  rms_exact(input.read(), before, "empty Ascend RMSNorm");
}
#endif
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "pass physical device and execution mode");
    const std::string mode = argv[2];
#ifdef INFINIOPS_TEST_OLD_SDK
    require(mode == "legacy-call" || mode == "legacy-plan", "unknown legacy test mode");
#elif defined(INFINIOPS_TEST_LEGACY_RMS)
    require(mode == "modern" || mode == "legacy-call" || mode == "legacy-plan" || mode == "mixed",
            "unknown dual-interface test mode");
#else
    require(mode == "modern", "legacy tests require the dual-interface SDK");
#endif
    const auto device = select_device(std::stoi(argv[1]));
    Stream stream;
#if defined(INFINIOPS_TEST_LEGACY_RMS) && !defined(INFINIOPS_TEST_OLD_SDK)
    if (mode == "legacy-plan") {
      check_fused_rebind(device, stream.value);
      check_rounded_residual<infini::rt::BFloat16>(device, stream.value, DataType::kBFloat16);
      check_rounded_residual<infini::rt::Float16>(device, stream.value, DataType::kFloat16);
    }
#endif
    const auto invoke = [&](const RmsNormCase &fixture, float eps) {
      const RmsNormLayout input{fixture.input_shape, fixture.input_strides.empty() ?
          rms_contiguous(fixture.input_shape) : fixture.input_strides};
      const RmsNormLayout output{fixture.output_shape, fixture.output_strides.empty() ?
          rms_contiguous(fixture.output_shape) : fixture.output_strides};
      rms_check_output(fixture.expected, rms_reference(fixture.input, fixture.weight,
          fixture.initial, input, output, eps), output, "public golden");
      run_case(device, stream.value, mode, DataType::kFloat32, DataType::kFloat32,
               input, output, fixture.input, fixture.weight, fixture.initial, eps);
    };
#include "cases.inc"
    using H = infini::rt::Float16;
    using B = infini::rt::BFloat16;
    const RmsNormLayout layout{{2, 2}, {2, 1}};
    run_case(device, stream.value, mode, DataType::kFloat16, DataType::kBFloat16, layout, layout,
             std::vector<H>{H::FromFloat(1), H::FromFloat(-1), H::FromFloat(2), H::FromFloat(-2)},
             std::vector<B>{B::FromFloat(2), B::FromFloat(3)},
             std::vector<H>(5, H::FromFloat(-37)), 0);
    std::cout << "PASS fp16_weight_promotion\n";
    run_case(device, stream.value, mode, DataType::kBFloat16, DataType::kFloat32, layout, layout,
             std::vector<B>{B::FromFloat(1), B::FromFloat(-1), B::FromFloat(2), B::FromFloat(-2)},
             std::vector<float>{2, 3}, std::vector<B>(5, B::FromFloat(-37)), 0);
    std::cout << "PASS bf16_fp32_weight\n";
#ifndef INFINIOPS_TEST_OLD_SDK
    if (mode == "modern" || mode == "mixed")
      run_alias_and_empty(device, stream.value);
#endif
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

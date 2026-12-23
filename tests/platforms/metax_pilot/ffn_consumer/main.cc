#ifdef METAX_FFN_NATIVE_REFERENCE
#include "native/cuda/metax/ops/fused_add_rms_norm/kernel.h"
#include "native/cuda/metax/ops/silu_and_mul/kernel.h"
#if defined(METAX_FFN_POINTWISE) || defined(METAX_FFN_MUL_SILU)
#include "native/cuda/metax/ops/gelu/kernel.h"
#include "native/cuda/metax/ops/relu/kernel.h"
#include "native/cuda/metax/ops/sigmoid/kernel.h"
#endif
#ifdef METAX_FFN_MUL_SILU
#include "native/cuda/metax/ops/mul/kernel.h"
#include "native/cuda/metax/ops/silu/kernel.h"
#endif
#ifdef METAX_VISION_MOE
#include "native/cuda/metax/ops/convolution/kernel.h"
#include "native/cuda/metax/ops/topk_softmax/kernel.h"
#endif
#else
#include <infini/ops.h>
#include <infini/ops/contracts/fused_add_rms_norm.h>
#include <infini/ops/contracts/silu_and_mul.h>
#if defined(METAX_FFN_POINTWISE) || defined(METAX_FFN_MUL_SILU)
#include <infini/ops/contracts/gelu.h>
#include <infini/ops/contracts/relu.h>
#include <infini/ops/contracts/sigmoid.h>
#endif
#ifdef METAX_FFN_MUL_SILU
#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/mul_scalar.h>
#include <infini/ops/contracts/silu.h>
#endif
#ifdef METAX_VISION_MOE
#include <infini/ops/contracts/convolution.h>
#include <infini/ops/contracts/topk_softmax.h>
#endif
#endif
#include <infini/rt/device_guard.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
namespace rt = infini::rt::runtime;
constexpr auto platform = Device::Type::kMetax;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void check(rt::Error status) {
  if (status != rt::kSuccess)
    throw std::runtime_error("InfiniRT transfer, allocation or stream error " + std::to_string(int(status)));
}

struct Stream {
  rt::Stream value{};
  Stream() { check(rt::StreamCreate(&value)); }
  ~Stream() { rt::StreamDestroy(value); }
  void wait() const { check(rt::StreamSynchronize(value)); }
};

template <DataType Type>
struct Storage {
  using Value = std::conditional_t<Type == DataType::kFloat32, float,
                std::conditional_t<Type == DataType::kFloat64, double,
                std::conditional_t<Type == DataType::kInt32, std::int32_t,
                std::conditional_t<Type == DataType::kInt64, std::int64_t,
                std::conditional_t<Type == DataType::kBool, std::uint8_t, std::uint16_t>>>>>;
  static constexpr bool reduced_float = Type == DataType::kFloat16 || Type == DataType::kBFloat16;
  static constexpr int fraction = Type == DataType::kFloat16 ? 10 : 7;
  static constexpr int bias = Type == DataType::kFloat16 ? 15 : 127;

  static Value encode(float input) {
    if constexpr (!reduced_float) {
      return static_cast<Value>(input);
    } else {
      if (input == 0)
        return 0;
      int exponent = 0;
      const float mantissa = std::frexp(std::abs(input), &exponent) * 2 - 1;
      const auto part = std::ldexp(mantissa, fraction);
      require(part == std::floor(part), "fixture value is not exact in its storage type");
      return (input < 0 ? 0x8000u : 0) | ((bias + exponent - 1) << fraction) |
             static_cast<std::uint16_t>(part);
    }
  }

  static float decode(Value value) {
    if constexpr (!reduced_float) {
      return static_cast<float>(value);
    } else {
      const unsigned exponent = (value & 0x7fffu) >> fraction;
      require(exponent != 2 * bias + 1, "nonfinite result");
      const unsigned mantissa = (value & ((1u << fraction) - 1));
      const float magnitude = exponent ? std::ldexp(float((1u << fraction) + mantissa),
                                                     int(exponent) - bias - fraction)
                                       : std::ldexp(float(mantissa), 1 - bias - fraction);
      return value & 0x8000u ? -magnitude : magnitude;
    }
  }
};

template <DataType Type>
class Buffer {
public:
  using Value = typename Storage<Type>::Value;
  Buffer(const Stream &stream, std::size_t size) : stream_(stream), size_(size) {
    check(rt::Malloc(&data_, size * sizeof(Value)));
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() { rt::StreamSynchronize(stream_.value); rt::Free(data_); }
  Tensor view(Device device, Tensor::Shape shape, Tensor::Strides strides) const {
    return Tensor(data_, std::move(shape), Type, device, std::move(strides));
  }
  void put(const std::vector<float> &values) const {
    require(values.size() == size_, "invalid fixture size");
    std::vector<Value> encoded;
    for (float value : values)
      encoded.push_back(Storage<Type>::encode(value));
    check(rt::MemcpyAsync(data_, encoded.data(), size_ * sizeof(Value), rt::kMemcpyHostToDevice, stream_.value));
    stream_.wait();
  }
  std::vector<Value> get() const {
    std::vector<Value> values(size_);
    check(rt::MemcpyAsync(values.data(), data_, size_ * sizeof(Value), rt::kMemcpyDeviceToHost, stream_.value));
    stream_.wait();
    return values;
  }
  void expect(const std::vector<float> &golden, float atol) const {
    const auto values = get();
    require(values.size() == golden.size(), "wrong golden size");
    for (std::size_t i = 0; i < values.size(); ++i) {
      const float got = Storage<Type>::decode(values[i]);
      if (!std::isfinite(got) || std::abs(got - golden[i]) > atol)
        throw std::runtime_error("golden mismatch at " + std::to_string(i) + " expected " +
                                 std::to_string(golden[i]) + " got " + std::to_string(got));
    }
  }
  void dump(const std::string &path) const {
    const auto values = get();
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(Value));
    require(bool(stream), "cannot write output bytes");
  }

private:
  const Stream &stream_;
  std::size_t size_;
  void *data_{};
};

template <class Key, class... Arguments>
void call_legacy(const Stream &stream, const Arguments &...args) {
#ifdef METAX_FFN_NATIVE_REFERENCE
  Operator<Key, platform> kernel(args...);
  kernel.set_stream(stream.value);
  kernel(args...);
#else
  const auto config = Key::DefaultConfig(platform);
  require(config.implementation_index() == 0 && Key::CanMake(config, args...), "legacy route must support fixture at slot 0");
  Handle handle;
  handle.set_stream(stream.value);
  Key::Call(handle, config, args...);
#endif
  stream.wait();
}

#ifndef METAX_FFN_NATIVE_REFERENCE
template <class T>
bool same_bits(const std::vector<T> &left, const std::vector<T> &right) {
  return left.size() == right.size() &&
         std::memcmp(left.data(), right.data(), left.size() * sizeof(T)) == 0;
}

template <class Key, class... Arguments>
void execute_legacy_instance(const Stream &stream, const Arguments &...args) {
  auto instance = Key::Make(Key::DefaultConfig(platform), args...);
  require(!instance->capture_safe(), "legacy capture flag changed");
  instance->set_stream(stream.value);
  (*instance)(args...);
  stream.wait();
}
#endif

template <DataType Type>
void fused_residual(Device device, const Stream &stream, bool weighted, const std::string &dump) {
  const std::vector<float> x{1, 2, -1, 3, 61, 62, 1, -2, -1, 0, 63, 64};
  const std::vector<float> residual{1, 0, 3, -1, -61, -62, -3, 0, -1, -2, -63, -64};
  const std::vector<float> weight{1, 0.5f, -2, 2};
  const float epsilon = weighted ? 0.0f : 0.25f;
  auto golden_x = x, golden_residual = residual;
  for (std::size_t offset : {0, 6}) {
    double squares = 0;
    for (std::size_t j = 0; j < 4; ++j) {
      const float sum = x[offset + j] + residual[offset + j];
      golden_residual[offset + j] = sum;
      squares += double(sum) * sum;
    }
    for (std::size_t j = 0; j < 4; ++j)
      golden_x[offset + j] = golden_residual[offset + j] / std::sqrt(squares / 4 + epsilon) *
                             (weighted ? weight[j] : 1);
  }
  Buffer<Type> input(stream, x.size()), r(stream, residual.size()), w(stream, weight.size());
  input.put(x); r.put(residual); w.put(weight);
  const auto it = input.view(device, {2, 4}, {6, 1});
  const auto rtensor = r.view(device, {2, 4}, {6, 1});
  const auto wt = weighted ? std::optional<Tensor>(w.view(device, {4}, {1})) : std::nullopt;
  call_legacy<FusedAddRmsNorm>(stream, it, rtensor, wt, epsilon);
  input.expect(golden_x, Type == DataType::kFloat32 ? 2e-6f : 0.006f);
  r.expect(golden_residual, 0);
  w.expect(weight, 0);
  input.dump(dump + "-normalized.bin");
  r.dump(dump + "-residual.bin");
#ifndef METAX_FFN_NATIVE_REFERENCE
  const auto reference_x = input.get(), reference_r = r.get();
  Context context(device);
  context.stream = stream.value;
  input.put(x); r.put(residual);
  execute_legacy_instance<FusedAddRmsNorm>(stream, it, rtensor, wt, epsilon);
  require(same_bits(input.get(), reference_x) && same_bits(r.get(), reference_r), "legacy fused instance differs");
  input.put(x); r.put(residual);
  functional::fused_add_rms_norm(context, it, rtensor, wt, {epsilon});
  require(same_bits(input.get(), reference_x) && same_bits(r.get(), reference_r), "typed fused residual differs from legacy");
  auto plan = functional::prepare_fused_add_rms_norm(context, it, rtensor, wt, {epsilon});
  require(!plan.capture_safe(), "unexpected capture qualification for fused residual RMS");
  Buffer<Type> rebound_x(stream, x.size()), rebound_r(stream, residual.size());
  rebound_x.put(x); rebound_r.put(residual);
  plan.call(context, {rebound_x.view(device, {2, 4}, {6, 1}), rebound_r.view(device, {2, 4}, {6, 1}), wt});
  require(same_bits(rebound_x.get(), reference_x) && same_bits(rebound_r.get(), reference_r), "rebound fused residual differs");
  const auto rank_one = input.view(device, {4}, {1});
  const auto rank_one_r = r.view(device, {4}, {1});
  require(!sdk::global_registry().can_prepare<contracts::FusedAddRmsNorm>(context, {rank_one, rank_one_r, wt}, {epsilon}),
          "launcher accepted an unsupported rank-one residual");
#endif
}

template <DataType Type>
void packed_silu(Device device, const Stream &stream, const std::string &dump) {
  const std::vector<float> x{-2, 0, 1, 2, -1, 3, 56, 57, 2, -1, 0, 1, 2, -1, 55, 54};
  const std::vector<float> initial(10, -71);
  auto golden = initial;
  for (std::size_t row = 0; row < 2; ++row) {
    for (std::size_t j = 0; j < 3; ++j) {
      const double gate = x[row * 8 + j];
      golden[row * 5 + j] = gate / (1 + std::exp(-gate)) * x[row * 8 + 3 + j];
    }
  }
  Buffer<Type> input(stream, x.size()), output(stream, initial.size());
  input.put(x); output.put(initial);
  const auto it = input.view(device, {2, 6}, {8, 1});
  const auto ot = output.view(device, {2, 3}, {5, 1});
  call_legacy<SiluAndMul>(stream, it, ot);
  input.expect(x, 0);
  output.expect(golden, Type == DataType::kFloat32 ? 2e-6f : 0.008f);
  output.dump(dump + "-activation.bin");
#ifndef METAX_FFN_NATIVE_REFERENCE
  const auto reference = output.get();
  Context context(device);
  context.stream = stream.value;
  output.put(initial);
  execute_legacy_instance<SiluAndMul>(stream, it, ot);
  require(same_bits(output.get(), reference), "legacy SiLU instance differs");
  output.put(initial);
  functional::silu_and_mul(context, it, ot);
  require(same_bits(output.get(), reference), "typed SiLU differs from legacy");
  auto plan = functional::prepare_silu_and_mul(context, it, ot);
  require(!plan.capture_safe(), "unexpected capture qualification for packed SiLU");
  Buffer<Type> rebound(stream, initial.size());
  rebound.put(initial);
  plan.call(context, {it, rebound.view(device, {2, 3}, {5, 1})});
  require(same_bits(rebound.get(), reference), "rebound SiLU differs from legacy");
  const auto invalid = input.view(device, {2, 5}, {8, 1});
  require(!sdk::global_registry().can_prepare<contracts::SiluAndMul>(context, {invalid, ot}, {}),
          "invalid packed width accepted");
#endif
}

#if defined(METAX_FFN_POINTWISE) || defined(METAX_FFN_MUL_SILU)
template <class Op>
double pointwise_value(double input, bool approximate) {
  if constexpr (std::is_same_v<Op, Gelu>) {
    if (approximate)
      return input * (1 + std::tanh(std::sqrt(2.0 / std::acos(-1.0)) *
                                    (input + 0.044715 * input * input * input))) / 2;
    return input * (1 + std::erf(input / std::sqrt(2.0))) / 2;
  } else if constexpr (std::is_same_v<Op, Relu>) {
    return std::max(0.0, input);
#ifdef METAX_FFN_MUL_SILU
  } else if constexpr (std::is_same_v<Op, Silu>) {
    return input / (1 + std::exp(-input));
#endif
  } else {
    return 1 / (1 + std::exp(-input));
  }
}

template <DataType Type, class Op>
void pointwise(Device device, const Stream &stream, const std::string &dump,
               bool approximate = false) {
  const std::vector<float> values{-3, -1, 0, 1.5f, 31, 32,
                                  2, -0.5f, 3, -2, 33, 34};
  const std::vector<float> initial(10, -47);
  auto golden = initial;
  for (std::size_t row = 0; row != 2; ++row)
    for (std::size_t col = 0; col != 4; ++col)
      golden[row * 5 + col] =
          pointwise_value<Op>(values[row * 6 + col], approximate);
  Buffer<Type> input(stream, values.size()), output(stream, initial.size());
  input.put(values);
  output.put(initial);
  const auto x = input.view(device, {2, 4}, {6, 1});
  const auto y = output.view(device, {2, 4}, {5, 1});
  const std::string gelu_mode = approximate ? "tanh" : "none";
  if constexpr (std::is_same_v<Op, Gelu>)
    call_legacy<Op>(stream, x, gelu_mode, y);
  else
    call_legacy<Op>(stream, x, y);
  input.expect(values, 0);
  output.expect(golden, Storage<Type>::reduced_float ? 0.012f : 4e-6f);
  output.dump(dump);
#ifndef METAX_FFN_NATIVE_REFERENCE
  const auto reference = output.get();
  output.put(initial);
  if constexpr (std::is_same_v<Op, Gelu>)
    execute_legacy_instance<Op>(stream, x, gelu_mode, y);
  else
    execute_legacy_instance<Op>(stream, x, y);
  require(same_bits(output.get(), reference), "legacy pointwise instance differs");
  Context context(device);
  context.stream = stream.value;
  auto plan = [&] {
    if constexpr (std::is_same_v<Op, Gelu>)
      return functional::prepare_gelu(context, x, y, {approximate});
    else if constexpr (std::is_same_v<Op, Relu>)
      return functional::prepare_relu(context, x, y);
#ifdef METAX_FFN_MUL_SILU
    else if constexpr (std::is_same_v<Op, Silu>)
      return functional::prepare_silu(context, x, y);
#endif
    else
      return functional::prepare_sigmoid(context, x, y);
  }();
  require(!plan.capture_safe(), "pointwise capture flag changed");
  Buffer<Type> rebound(stream, initial.size());
  rebound.put(initial);
  plan.call(context, {x, rebound.view(device, {2, 4}, {5, 1})});
  require(same_bits(rebound.get(), reference), "rebound typed pointwise result differs");
  input.expect(values, 0);
#endif
}
#endif

#ifdef METAX_FFN_MUL_SILU
template <DataType Type>
void broadcast_mul(Device device, const Stream &stream, const std::string &dump) {
  const std::vector<float> values{2, 0, -1, 5, 21, 3, 2, 0, -2, 22};
  const std::vector<float> other{-2, 11, 1, 12, 3, 13, -4};
  const std::vector<float> guards(12, -41);
  auto golden = guards;
  for (std::size_t row = 0; row < 2; ++row)
    for (std::size_t col = 0; col < 4; ++col)
      golden[row * 6 + col] = values[row * 5 + col] * other[col * 2];
  Buffer<Type> input(stream, values.size()), rhs(stream, other.size());
  Buffer<Type> output(stream, guards.size());
  input.put(values);
  rhs.put(other);
  output.put(guards);
  const auto x = input.view(device, {2, 4}, {5, 1});
  const auto z = rhs.view(device, {4}, {2});
  const auto y = output.view(device, {2, 4}, {6, 1});
  call_legacy<Mul>(stream, x, z, y);
  output.expect(golden, 0);
  output.dump(dump);
#ifndef METAX_FFN_NATIVE_REFERENCE
  const auto reference = output.get();
  output.put(guards);
  execute_legacy_instance<Mul>(stream, x, z, y);
  require(same_bits(output.get(), reference), "legacy prepared Mul differs");
  Context context(device);
  context.stream = stream.value;
  auto plan = functional::prepare_mul(context, x, z, y);
  require(!plan.capture_safe(), "Mul capture flag changed");
  Buffer<Type> rebound(stream, guards.size());
  rebound.put(guards);
  plan.call(context, {x, z, rebound.view(device, {2, 4}, {6, 1})});
  require(same_bits(rebound.get(), reference), "rebound typed Mul differs");
  require(!Mul::CanMake(Mul::DefaultConfig(platform), x, 2.0, y),
          "legacy MetaX Mul accepted the unsupported scalar overload");
  require(!sdk::global_registry().can_prepare<contracts::MulScalar>(context, {x, y}, {2.0}),
          "typed MetaX Mul accepted the unsupported scalar overload");
  require(!sdk::global_registry().can_prepare<contracts::Mul>(context, {x, z, x}, {}),
          "typed MetaX Mul accepted aliased output");
#endif
  input.expect(values, 0);
  rhs.expect(other, 0);
}
#endif

#ifdef METAX_VISION_MOE
template <DataType Type>
void grouped_convolution(Device device, const Stream &stream, const std::string &dump) {
  const std::vector<float> x{1, -2, 0, 1, 3, 1, -1, 2, 0, 2, 1, -3,
                              1, 0, -2, 1, 2, -1, 3, 0, -2, 1, 0, 2};
  const std::vector<float> weights{1, -2, 3, 1, -1, 2, 1, -3}, bias{1, -2};
  const std::vector<float> initial(19, -71);
  auto golden = initial;
  for (int channel = 0; channel < 2; ++channel)
    for (int row = 0; row < 3; ++row)
      for (int col = 0; col < 2; ++col) {
        float value = bias[channel];
        for (int kh = 0; kh < 2; ++kh) {
          const int ih = row - 1 + kh * 2;
          if (ih < 0 || ih >= 3)
            continue;
          for (int kw = 0; kw < 2; ++kw)
            value += x[channel * 12 + ih * 4 + col * 2 + kw] *
                     weights[channel * 4 + kh * 2 + kw];
        }
        golden[channel * 9 + row * 3 + col] = value;
      }
  Buffer<Type> input(stream, x.size()), weight(stream, weights.size());
  Buffer<Type> b(stream, bias.size()), output(stream, initial.size());
  input.put(x);
  weight.put(weights);
  b.put(bias);
  output.put(initial);
  const auto it = input.view(device, {1, 2, 3, 4}, {24, 12, 4, 1});
  const auto wt = weight.view(device, {2, 1, 2, 2}, {4, 4, 2, 1});
  const std::optional<Tensor> bt = b.view(device, {2}, {1});
  const auto ot = output.view(device, {1, 2, 3, 2}, {18, 9, 3, 1});
  const std::vector<std::int64_t> stride{1, 2}, pad{1, 0}, dilation{2, 1}, zero{0, 0};
  call_legacy<Convolution>(stream, it, wt, bt, stride, pad, dilation, false, zero, 2, ot);
  output.expect(golden, 0);
  output.dump(dump);
#ifndef METAX_FFN_NATIVE_REFERENCE
  const auto reference = output.get();
  output.put(initial);
  execute_legacy_instance<Convolution>(stream, it, wt, bt, stride, pad, dilation, false, zero, 2, ot);
  require(same_bits(output.get(), reference), "legacy convolution instance differs");
  Context context(device);
  context.stream = stream.value;
  auto plan = functional::prepare_convolution(context, it, wt, bt, ot,
                                              {stride, pad, dilation, 2});
  require(!plan.capture_safe(), "convolution capture flag changed");
  Buffer<Type> rebound(stream, initial.size());
  rebound.put(initial);
  plan.call(context, {it, wt, bt, rebound.view(device, {1, 2, 3, 2}, {18, 9, 3, 1})});
  require(same_bits(rebound.get(), reference), "rebound typed convolution differs");
#endif
  input.expect(x, 0);
  weight.expect(weights, 0);
  b.expect(bias, 0);
}

template <DataType Type>
void routed_topk(Device device, const Stream &stream, const std::string &dump) {
  const std::vector<float> x{1, 3, 3, 0, 2, -2, 1, 0};
  const std::vector<float> bias{0, 0, 0, 0.375f}, padding{0, 1};
  const std::vector<float> initial(6, -77);
  Buffer<Type> input(stream, x.size());
  Buffer<DataType::kFloat32> b(stream, bias.size()), weights(stream, initial.size());
  Buffer<DataType::kBool> padding_buf(stream, padding.size());
  Buffer<DataType::kInt64> indices(stream, initial.size());
  Buffer<DataType::kInt32> tokens(stream, initial.size());
  input.put(x);
  b.put(bias);
  padding_buf.put(padding);
  const auto it = input.view(device, {2, 4}, {4, 1});
  const std::optional<Tensor> bt = b.view(device, {4}, {1});
  const std::optional<Tensor> pt = padding_buf.view(device, {2}, {1});
  const auto wt = weights.view(device, {2, 2}, {2, 1});
  const auto ids = indices.view(device, {2, 2}, {2, 1});
  const auto ts = tokens.view(device, {2, 2}, {2, 1});
  auto reset = [&] {
    weights.put(initial);
    indices.put(initial);
    tokens.put(initial);
  };
  auto expect = [&](double cap, double min_sum) {
    auto expected_weights = initial, expected_ids = initial, expected_tokens = initial;
    for (int row = 0; row < 2; ++row) {
      double probabilities[4];
      double total = 0;
      for (int col = 0; col < 4; ++col) {
        const auto score = x[row * 4 + col];
        probabilities[col] = std::exp(cap == 0 ? score : cap * std::tanh(score / cap));
        total += probabilities[col];
      }
      for (auto &p : probabilities)
        p /= total;
      int order[] = {0, 1, 2, 3};
      std::stable_sort(order, order + 4, [&](int left, int right) {
        return probabilities[left] + bias[left] > probabilities[right] + bias[right];
      });
      const auto sum = std::max(min_sum, probabilities[order[0]] + probabilities[order[1]]);
      for (int rank = 0; rank < 2; ++rank) {
        expected_weights[row * 2 + rank] = probabilities[order[rank]] / sum;
        expected_ids[row * 2 + rank] = padding[row] ? -1 : order[rank];
        expected_tokens[row * 2 + rank] = rank * 2 + row;
      }
    }
    weights.expect(expected_weights, 2e-6f);
    indices.expect(expected_ids, 0);
    tokens.expect(expected_tokens, 0);
  };
  reset();
  call_legacy<TopkSoftmax>(stream, it, bt, pt, true, wt, ids, ts);
  expect(0, 0);
  weights.dump(dump + "-weights.bin");
  indices.dump(dump + "-indices.bin");
  tokens.dump(dump + "-tokens.bin");
#ifndef METAX_FFN_NATIVE_REFERENCE
  const auto old_weights = weights.get();
  const auto old_indices = indices.get();
  const auto old_tokens = tokens.get();
  reset();
  execute_legacy_instance<TopkSoftmax>(stream, it, bt, pt, true, wt, ids, ts);
  require(same_bits(weights.get(), old_weights) && same_bits(indices.get(), old_indices) &&
              same_bits(tokens.get(), old_tokens), "legacy prepared TopkSoftmax differs");
  Context context(device);
  context.stream = stream.value;
  auto plan = functional::prepare_topk_softmax(context, it, bt, pt, wt, ids, ts, {true, 0, 0});
  require(!plan.capture_safe(), "TopkSoftmax capture flag changed");
  Buffer<DataType::kFloat32> rebound(stream, initial.size());
  rebound.put(initial);
  plan.call(context, {it, bt, pt, rebound.view(device, {2, 2}, {2, 1}), ids, ts});
  require(same_bits(rebound.get(), old_weights) && same_bits(indices.get(), old_indices) &&
              same_bits(tokens.get(), old_tokens), "typed TopkSoftmax differs");
  auto config = TopkSoftmaxConfig(1, 1.25f);
  config.set_implementation_index(0);
  require(!TopkSoftmax::CanMake(config, it, bt, pt, true, wt, ids, ts),
          "old MetaX TopkSoftmax accepted a config-aware invocation");
  reset();
  functional::topk_softmax(context, it, bt, pt, wt, ids, ts, {true, 1, 1.25f});
  expect(1, 1.25);
#endif
  input.expect(x, 0);
  b.expect(bias, 0);
  padding_buf.expect(padding, 0);
}
#endif

template <DataType Type>
void run(Device device, const Stream &stream, const std::string &output, const char *type) {
  const std::string base = output + "/" + type;
  fused_residual<Type>(device, stream, true, base + "-weighted");
  fused_residual<Type>(device, stream, false, base + "-unweighted");
  packed_silu<Type>(device, stream, base);
#ifdef METAX_FFN_POINTWISE
  pointwise<Type, Gelu>(device, stream, base + "-gelu-erf.bin");
  pointwise<Type, Gelu>(device, stream, base + "-gelu-tanh.bin", true);
  pointwise<Type, Relu>(device, stream, base + "-relu.bin");
  pointwise<Type, Sigmoid>(device, stream, base + "-sigmoid.bin");
#endif
#ifdef METAX_VISION_MOE
  grouped_convolution<Type>(device, stream, base + "-convolution.bin");
  routed_topk<Type>(device, stream, base + "-topk");
#endif
#ifdef METAX_FFN_MUL_SILU
  broadcast_mul<Type>(device, stream, base + "-mul.bin");
  pointwise<Type, Silu>(device, stream, base + "-silu.bin");
#endif
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "supply the approved physical device index and an output directory");
    const int index = std::stoi(argv[1]);
    const Device device(platform, index);
    infini::rt::DeviceGuard guard(platform, index, true);
    Stream stream;
    run<DataType::kFloat32>(device, stream, argv[2], "fp32");
    run<DataType::kFloat16>(device, stream, argv[2], "fp16");
    run<DataType::kBFloat16>(device, stream, argv[2], "bf16");
#ifdef METAX_FFN_MUL_SILU
    const std::string output = argv[2];
    broadcast_mul<DataType::kInt32>(device, stream, output + "/i32-mul.bin");
    broadcast_mul<DataType::kFloat64>(device, stream, output + "/fp64-mul.bin");
    pointwise<DataType::kFloat64, Silu>(device, stream, output + "/fp64-silu.bin");
    std::cout << "PASS metax Mul and SiLU fixtures=9\n";
#endif
#ifdef METAX_VISION_MOE
    std::cout << "PASS metax vision and MoE fixtures=6 dtypes=fp32,fp16,bf16\n";
#endif
#ifdef METAX_FFN_POINTWISE
    std::cout << "PASS metax ffn fixtures=21 dtypes=fp32,fp16,bf16\n";
#else
    std::cout << "PASS metax ffn fixtures=9 dtypes=fp32,fp16,bf16\n";
#endif
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

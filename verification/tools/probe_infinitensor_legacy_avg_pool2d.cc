// Legacy ABI calls run in one process per case so a fail-stop is observable.
#include <infini/ops.h>
#include <base/avg_pool2d.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <typeinfo>

namespace infini::ops::generated_dispatch {
void CallAvgPool2d(const Handle &, const Config &, Tensor, std::vector<std::int64_t>,
                   std::vector<std::int64_t>, std::vector<std::int64_t>, bool, bool,
                   std::optional<std::int64_t>, Tensor);
std::vector<std::size_t> ActiveImplementationIndicesForAvgPool2d(Device::Type);
} // namespace infini::ops::generated_dispatch

namespace {
using namespace infini::ops;
using Values = std::vector<std::int64_t>;
constexpr std::size_t storage_size = 64;

struct Case {
  Tensor::Shape input_shape{1, 1, 3, 3};
  Tensor::Shape out_shape{1, 1, 2, 2};
  Tensor::Strides out_strides{};
  Values kernel{2, 2}, stride{1, 1}, padding{0, 0};
  bool ceil_mode = false, count_include_pad = true;
  std::optional<std::int64_t> divisor;
  std::optional<std::size_t> impl = 8;
  bool raw_config = false;
  DataType dtype = DataType::kFloat32, output_dtype = DataType::kFloat32;
};

Case make_case(const std::string &name) {
  Case c;
  if (name == "pairs" || name == "fp32")
    return c;
  if (name == "single_kernel")
    c.kernel = {2};
  else if (name == "single_stride")
    c.stride = {1};
  else if (name == "single_padding")
    c.padding = {0};
  else if (name == "single_padding_nonzero") {
    c.padding = {1};
    c.out_shape = {1, 1, 4, 4};
  } else if (name == "non_square") {
    c.kernel = {2, 3};
    c.stride = {1, 2};
    c.padding = {1, 0};
    c.out_shape = {1, 1, 4, 1};
  } else if (name == "empty_stride" || name == "ceil_empty_stride") {
    c.stride.clear();
    c.ceil_mode = name == "ceil_empty_stride";
    if (!c.ceil_mode)
      c.out_shape = {1, 1, 1, 1};
  } else if (name == "include_pad" || name == "exclude_pad") {
    c.padding = {1, 1};
    c.out_shape = {1, 1, 4, 4};
    c.count_include_pad = name == "include_pad";
  } else if (name == "override_two")
    c.divisor = 2;
  else if (name == "override_negative")
    c.divisor = -2;
  else if (name == "override_zero")
    c.divisor = 0;
  else if (name == "kernel_empty")
    c.kernel.clear();
  else if (name == "kernel_zero")
    c.kernel = {0, 2};
  else if (name == "stride_long")
    c.stride = {1, 1, 1};
  else if (name == "stride_zero")
    c.stride = {0, 1};
  else if (name == "padding_empty")
    c.padding.clear();
  else if (name == "padding_too_large")
    c.padding = {2, 2};
  else if (name == "out_shape_small")
    c.out_shape = {1, 1, 1, 1};
  else if (name == "out_shape_large")
    c.out_shape = {1, 1, 3, 3};
  else if (name == "strided_output")
    c.out_strides = {16, 16, 4, 2};
  else if (name == "overlapping_output")
    c.out_strides = {4, 4, 1, 1};
  else if (name == "zero_stride_output")
    c.out_strides = {4, 4, 1, 0};
  else if (name == "rank3") {
    c.input_shape = {1, 3, 3};
    c.out_shape = {1, 2, 2};
  } else if (name == "rank2") {
    c.input_shape = {3, 3};
    c.out_shape = {2, 2};
  } else if (name == "fp64")
    c.dtype = c.output_dtype = DataType::kFloat64;
  else if (name == "fp16")
    c.dtype = c.output_dtype = DataType::kFloat16;
  else if (name == "bf16")
    c.dtype = c.output_dtype = DataType::kBFloat16;
  else if (name == "int64")
    c.dtype = c.output_dtype = DataType::kInt64;
  else if (name == "int64_ceil") {
    c.dtype = c.output_dtype = DataType::kInt64;
    c.stride.clear();
    c.ceil_mode = true;
  } else if (name == "int64_negative_divisor") {
    c.dtype = c.output_dtype = DataType::kInt64;
    c.stride.clear();
    c.ceil_mode = true;
    c.divisor = -2;
  }
  else if (name == "int32")
    c.dtype = c.output_dtype = DataType::kInt32;
  else if (name == "uint8")
    c.dtype = c.output_dtype = DataType::kUInt8;
  else if (name == "mixed_dtype")
    c.output_dtype = DataType::kFloat64;
  else if (name == "default_config")
    c.impl.reset();
  else if (name == "raw_config")
    c.raw_config = true;
  else if (name == "slot_zero")
    c.impl = 0;
  else if (name == "slot_wrong")
    c.impl = 7;
  else
    throw std::invalid_argument("unknown case: " + name);
  return c;
}

struct Input {
  alignas(64) std::array<std::uint64_t, storage_size> words{};
  template <typename T> void put(std::size_t i, T value) {
    std::memcpy(reinterpret_cast<unsigned char *>(words.data()) + i * sizeof(value),
                &value, sizeof(value));
  }
  template <typename T> T get(std::size_t i) const {
    T value{};
    std::memcpy(&value, reinterpret_cast<const unsigned char *>(words.data()) +
                            i * sizeof(value), sizeof(value));
    return value;
  }
};

std::uint16_t reduced(DataType dtype, unsigned value) {
  unsigned exponent = 0;
  for (unsigned shifted = value; shifted > 1; shifted >>= 1)
    ++exponent;
  if (dtype == DataType::kFloat16)
    return static_cast<std::uint16_t>(((exponent + 15) << 10) +
        ((value << (10 - exponent)) - 1024));
  return static_cast<std::uint16_t>(((exponent + 127) << 7) +
      ((value << (7 - exponent)) - 128));
}

void put(Input &buffer, DataType dtype, std::size_t i, unsigned value) {
  switch (dtype) {
    case DataType::kFloat32: return buffer.put(i, static_cast<float>(value));
    case DataType::kFloat64: return buffer.put(i, static_cast<double>(value));
    case DataType::kFloat16:
    case DataType::kBFloat16: return buffer.put(i, reduced(dtype, value));
    case DataType::kInt64: return buffer.put(i, static_cast<std::int64_t>(value));
    case DataType::kInt32: return buffer.put(i, static_cast<std::int32_t>(value));
    case DataType::kUInt8: return buffer.put(i, static_cast<std::uint8_t>(value));
    default: throw std::logic_error("unexpected probe dtype");
  }
}

double get(const Input &buffer, DataType dtype, std::size_t i) {
  switch (dtype) {
    case DataType::kFloat32: return buffer.get<float>(i);
    case DataType::kFloat64: return buffer.get<double>(i);
    case DataType::kFloat16:
    case DataType::kBFloat16: {
      const int fraction_bits = dtype == DataType::kFloat16 ? 10 : 7;
      const int bias = dtype == DataType::kFloat16 ? 15 : 127;
      const unsigned bits = buffer.get<std::uint16_t>(i);
      const int exponent = ((bits & 0x7fff) >> fraction_bits) - bias;
      const int fraction = bits & ((1 << fraction_bits) - 1);
      const double sign = (bits & 0x8000) ? -1.0 : 1.0;
      if (exponent == -bias)
        return sign * std::ldexp(fraction, exponent + 1 - fraction_bits);
      return sign * std::ldexp((1 << fraction_bits) + fraction, exponent - fraction_bits);
    }
    case DataType::kInt64: return static_cast<double>(buffer.get<std::int64_t>(i));
    case DataType::kInt32: return buffer.get<std::int32_t>(i);
    case DataType::kUInt8: return buffer.get<std::uint8_t>(i);
    default: throw std::logic_error("unexpected probe dtype");
  }
}

std::size_t physical_offset(const Tensor &tensor, std::size_t index) {
  std::size_t offset = 0;
  for (std::size_t i = tensor.ndim(); i > 0; --i) {
    offset += index % tensor.size(i - 1) * tensor.stride(i - 1);
    index /= tensor.size(i - 1);
  }
  return offset;
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 2)
    return 64;
  const auto c = make_case(argv[1]);
  constexpr auto device = Device::Type::kCpu;
  Input source, out;
  for (std::size_t i = 0; i < storage_size; ++i) {
    put(source, c.dtype, i, i % 9 + 1);
    put(out, c.output_dtype, i, 96);
  }
  const auto original = source.words;
  const Tensor input{source.words.data(), c.input_shape, c.dtype, Device(device)};
  Tensor output = c.out_strides.empty()
      ? Tensor(out.words.data(), c.out_shape, c.output_dtype, Device(device))
      : Tensor(out.words.data(), c.out_shape, c.output_dtype, Device(device), c.out_strides);
  Config config{};
  if (!c.raw_config && c.impl)
    config.set_implementation_index(*c.impl);
  if (c.impl)
    std::cout << "slot=" << config.implementation_index();
  else
    std::cout << "slot=implicit";
  std::cout << " active=";
  for (auto i : generated_dispatch::ActiveImplementationIndicesForAvgPool2d(device))
    std::cout << i << ' ';
  std::cout << std::endl;
  try {
    if (c.impl)
      generated_dispatch::CallAvgPool2d(Handle{}, config, input, c.kernel, c.stride,
                                        c.padding, c.ceil_mode, c.count_include_pad,
                                        c.divisor, output);
    else
      AvgPool2d::Call(input, c.kernel, c.stride, c.padding, c.ceil_mode,
                      c.count_include_pad, c.divisor, output);
    std::cout << "status=success\n";
  } catch (const std::exception &error) {
    std::string message = error.what();
    message.resize(message.find('\n') == std::string::npos ? message.size() : message.find('\n'));
    std::cout << "status=exception\nexception_type=" << typeid(error).name()
              << "\nmessage=" << message << '\n';
  }
  std::cout << std::setprecision(17) << "source_unchanged=" << (source.words == original)
            << "\nlogical_output=";
  const auto output_size = output.numel();
  std::array<bool, storage_size> logical_offsets{};
  for (std::size_t i = 0; i < output_size; ++i) {
    const auto offset = physical_offset(output, i);
    logical_offsets.at(offset) = true;
    std::cout << (i ? "," : "") << get(out, c.output_dtype, offset);
  }
  std::cout << "\nguard_unchanged=";
  bool guard_unchanged = true;
  for (std::size_t i = 0; i < storage_size; ++i)
    guard_unchanged = guard_unchanged && (logical_offsets[i] || get(out, c.output_dtype, i) == 96);
  std::cout << guard_unchanged << '\n';
}

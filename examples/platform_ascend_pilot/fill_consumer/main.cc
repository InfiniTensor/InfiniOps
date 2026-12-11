#include <infini/ops/contracts/fill.h>
#include <infini/ops/contracts/fill_from_tensor.h>
#ifdef INFINIOPS_TEST_ASCEND_POINTWISE
#include <infini/ops/contracts/cast.h>
#include <infini/ops/contracts/mul.h>
#endif
#ifdef INFINIOPS_TEST_LEGACY_FILL
#include <infini/ops.h>
#endif

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
namespace rt = infini::rt::runtime;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void check(rt::Error status, const char *message) {
  if (status != rt::kSuccess)
    throw std::runtime_error(std::string(message) + ": " + std::to_string(int(status)));
}

struct Stream {
  rt::Stream value{};
  Stream() { check(rt::StreamCreate(&value), "create stream"); }
  ~Stream() { rt::StreamDestroy(value); }
  void wait() const { check(rt::StreamSynchronize(value), "stream synchronize"); }
};

class Buffer {
public:
  Buffer(const Stream &stream, std::size_t size) : stream_(stream), size_(size) {
    check(rt::Malloc(&data_, size_ * sizeof(float)), "allocate device memory");
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() {
    rt::StreamSynchronize(stream_.value);
    rt::Free(data_);
  }

  template <class T> void upload(const std::vector<T> &host) const {
    require(host.size() * sizeof(T) == size_ * sizeof(float), "invalid test upload size");
    check(rt::MemcpyAsync(data_, host.data(), host.size() * sizeof(T),
                          rt::kMemcpyHostToDevice, stream_.value), "upload input");
    stream_.wait();
  }
  template <class T> void compare(const std::vector<T> &expected) const {
    require(expected.size() * sizeof(T) == size_ * sizeof(float), "invalid test download size");
    std::vector<T> host(expected.size());
    check(rt::MemcpyAsync(host.data(), data_, host.size() * sizeof(T),
                          rt::kMemcpyDeviceToHost, stream_.value), "download output");
    stream_.wait();
    require(host == expected, "unexpected Ascend result");
  }
  void put(float value) const { upload(std::vector<float>(size_, value)); }
  void expect(float value) const { compare(std::vector<float>(size_, value)); }
  Tensor view(Device device, const Tensor::Shape &shape, const Tensor::Strides &strides,
              DataType dtype = DataType::kFloat32) const {
    return Tensor(data_, shape, dtype, device, strides);
  }

private:
  const Stream &stream_;
  const std::size_t size_;
  void *data_{};
};

void verify(Device device, const Stream &stream) {
  Context context(device);
  context.stream = stream.value;
  Buffer first_out(stream, 6), second_out(stream, 6);
  Buffer first_value(stream, 1), second_value(stream, 1);
  const auto x = first_out.view(device, {2, 3}, {3, 1});
  const auto y = second_out.view(device, {2, 3}, {3, 1});
  const auto a = first_value.view(device, {1}, {1});
  const auto b = second_value.view(device, {1}, {1});
  auto &registry = sdk::global_registry();
  const std::string prefix = "pilot.ascend.fill.0:";
  require(registry.provider_ids<contracts::Fill>(device.type()) ==
              std::vector<std::string>{prefix + contracts::Fill::hash}, "wrong Scalar Fill provider");
  require(registry.provider_ids<contracts::FillFromTensor>(device.type()) ==
              std::vector<std::string>{prefix + contracts::FillFromTensor::hash},
          "wrong Device Scalar Fill provider");

  first_out.put(-11.f);
  second_out.put(-13.f);
  functional::fill(context, x, {-2.0});
  first_out.expect(-2.f);
  auto scalar = functional::prepare_fill(context, x, {2.5});
  require(!scalar.capture_safe(), "Scalar Fill is not qualified for device capture");
  scalar.call(context, {x});
  first_out.expect(2.5f);
  second_out.expect(-13.f);
  scalar.call(context, {y});
  second_out.expect(2.5f);

  first_value.put(3.25f);
  second_value.put(-4.f);
  auto tensor = functional::prepare_fill_from_tensor(context, a, x);
  require(!tensor.capture_safe(), "Device Scalar Fill is not qualified for device capture");
  tensor.call(context, {a, x});
  first_out.expect(3.25f);
  first_value.put(-1.25f);
  tensor.call(context, {a, x});
  first_out.expect(-1.25f);
  tensor.call(context, {b, y});
  second_out.expect(-4.f);
  tensor.call(context, {b, x});
  tensor.call(context, {a, y});
  first_out.expect(-4.f);
  second_out.expect(-1.25f);
  functional::fill_from_tensor(context, a, x);
  first_out.expect(-1.25f);
  first_value.expect(-1.25f);
  second_value.expect(-4.f);

  const auto empty = first_out.view(device, {0}, {1});
  functional::fill(context, empty, {42.0});
  functional::fill_from_tensor(context, a, empty);
  first_out.expect(-1.25f);

  const auto strided = first_out.view(device, {2, 2}, {3, 1});
  const auto half = first_out.view(device, {2, 3}, {3, 1}, DataType::kFloat16);
  require(!registry.can_prepare<contracts::Fill>(Context(device), {x}, {}),
          "explicit stream requirement changed");
  require(!registry.can_prepare<contracts::Fill>(context, {strided}, {}),
          "unqualified strided output was accepted");
  const auto unsupported = first_out.view(device, {2, 3}, {3, 1}, DataType::kFloat64);
  require(!registry.can_prepare<contracts::Fill>(context, {unsupported}, {}),
          "unqualified dtype was accepted");
  // Historical SDKs only qualified FP32. Current scalar Fill also qualifies
  // FP16: verify that capability with exact values and untouched tail storage.
  const bool half_supported = static_cast<bool>(registry.can_prepare<contracts::Fill>(context, {half}, {}));
  std::cout << "FILL_FP16_SUPPORT " << half_supported << '\n';
  if (half_supported) {
    const std::vector<float> initial(6, -1.25f);
    std::vector<std::uint16_t> expected(12);
    std::memcpy(expected.data(), initial.data(), initial.size() * sizeof(float));
    for (std::size_t i = 0; i < 6; ++i)
      expected[i] = 0x4100; // FP16 2.5.
    functional::fill(context, half, {2.5});
    first_out.compare(expected);
  }

#ifdef INFINIOPS_TEST_LEGACY_FILL
  const auto config = Fill::DefaultConfig(device.type());
  require(config.implementation_index() == 0, "legacy default slot changed");
  require(Fill::CanMake(config, x, 2.5, x) && Fill::CanMake(config, x, b, x),
          "a legacy Fill overload rejected its existing route");
  Handle handle;
  handle.set_stream(stream.value);
  Fill::Call(handle, config, x, 2.5, x);
  first_out.expect(2.5f);
  auto legacy = Fill::Make(config, x, b, x);
  (*legacy)(handle, x, b, x);
  first_out.expect(-4.f);
  (*legacy)(handle, y, a, y);
  second_out.expect(-1.25f);

  auto prepared_scalar = Fill::Make(config, x, 8.0, x);
  (*prepared_scalar)(handle, y, -7.0, y);
  second_out.expect(8.f);

  first_out.put(-17.f);
  Fill::Call(handle, config, strided, 6.0, strided);
  first_out.compare(std::vector<float>{6.f, 6.f, -17.f, 6.f, 6.f, -17.f});
  const auto integers = first_out.view(device, {2, 3}, {3, 1}, DataType::kInt32);
  Fill::Call(handle, config, integers, -5.0, integers);
  first_out.compare(std::vector<std::int32_t>(6, -5));
#endif
}

#ifdef INFINIOPS_TEST_ASCEND_POINTWISE
void verify_pointwise(Device device, const Stream &stream, bool prepared_legacy_only) {
  Context context(device);
  context.stream = stream.value;
  Buffer input(stream, 4), next_input(stream, 4), left_half(stream, 2), right_half(stream, 2);
  Buffer first_out(stream, 4), second_out(stream, 4), row(stream, 2), next_row(stream, 2);
  const auto x = input.view(device, {2, 2}, {2, 1});
  const auto y = next_input.view(device, {2, 2}, {2, 1});
  const auto half = left_half.view(device, {2, 2}, {2, 1}, DataType::kFloat16);
  const auto next_half = right_half.view(device, {2, 2}, {2, 1}, DataType::kFloat16);
  const auto a = first_out.view(device, {2, 2}, {2, 1});
  const auto b = second_out.view(device, {2, 2}, {2, 1});
  const auto w = row.view(device, {2}, {1});
  const auto z = next_row.view(device, {2}, {1});
  const std::vector<float> first{-2.f, -.5f, 1.5f, 4.f}, second{1.f, -1.f, 2.f, -2.f};
  const std::vector<std::uint16_t> first_bits{0xc000, 0xb800, 0x3e00, 0x4400};
  const std::vector<std::uint16_t> second_bits{0x3c00, 0xbc00, 0x4000, 0xc000};
  const std::vector<float> first_product{-6.f, -2.5f, 4.5f, 20.f};
  const std::vector<float> second_product{-1.f, -2.f, -2.f, -4.f};
  input.upload(first);
  next_input.upload(second);
  row.upload(std::vector<float>{3.f, 5.f});
  next_row.upload(std::vector<float>{-1.f, 2.f});

#ifdef INFINIOPS_TEST_LEGACY_FILL
  if (prepared_legacy_only) {
    // Run in a fresh process so the fixed CANN 8.2 runtime does not share
    // executor state with the mixed immediate/prepared comparison.
    Handle handle;
    handle.set_stream(stream.value);
    const auto cast_config = Cast::DefaultConfig(device.type());
    const auto mul_config = Mul::DefaultConfig(device.type());
    auto cast = Cast::Make(cast_config, x, half);
    auto mul = Mul::Make(mul_config, x, w, a);
    require(cast && mul && !cast->capture_safe() && !mul->capture_safe(),
            "legacy Cast or Mul capture policy changed");
    left_half.upload(std::vector<std::uint16_t>(4, 0));
    right_half.upload(std::vector<std::uint16_t>(4, 0));
    first_out.put(-17.f);
    second_out.put(-17.f);
    (*cast)(handle, x, half);
    (*mul)(handle, x, w, a);
    left_half.compare(first_bits);
    first_out.compare(first_product);
    (*cast)(handle, y, next_half);
    (*mul)(handle, y, z, b);
    right_half.compare(second_bits);
    second_out.compare(second_product);
    return;
  }
#else
  require(!prepared_legacy_only, "prepared legacy mode requires the dual-interface SDK");
#endif

  auto &registry = sdk::global_registry();
  require(registry.provider_ids<contracts::Cast>(device.type()) ==
              std::vector<std::string>{std::string("pilot.ascend.cast.0:") + contracts::Cast::hash},
          "wrong Ascend Cast provider");
  require(registry.provider_ids<contracts::Mul>(device.type()) ==
              std::vector<std::string>{std::string("pilot.ascend.mul.0:") + contracts::Mul::hash},
          "wrong Ascend Mul provider");
  require(!registry.can_prepare<contracts::Cast>(context, {x, a}, {}) &&
              !registry.can_prepare<contracts::Mul>(context, {x, w, x}, {}),
          "pointwise provider accepted an unqualified conversion or alias");

  auto cast = functional::prepare_cast(context, x, half);
  auto mul = functional::prepare_mul(context, x, w, a);
  require(!cast.capture_safe() && !mul.capture_safe(), "unqualified pointwise capture");
  cast.call(context, {x, half});
  cast.call(context, {y, next_half});
  left_half.compare(first_bits);
  right_half.compare(second_bits);
  functional::cast(context, next_half, a);
  first_out.compare(second);
  mul.call(context, {x, w, a});
  mul.call(context, {y, z, b});
  first_out.compare(first_product);
  second_out.compare(second_product);
  functional::mul(context, y, z, a);
  first_out.compare(second_product);
  input.compare(first);
  next_input.compare(second);

#ifdef INFINIOPS_TEST_LEGACY_FILL
  Handle handle;
  handle.set_stream(stream.value);
  const auto old_cast = Cast::DefaultConfig(device.type());
  const auto old_mul = Mul::DefaultConfig(device.type());
  require(old_cast.implementation_index() == 0 && old_mul.implementation_index() == 0,
          "legacy Cast or Mul slot changed");
  Cast::Call(handle, old_cast, y, half);
  left_half.compare(second_bits);
  Mul::Call(handle, old_mul, y, z, a);
  first_out.compare(second_product);
#endif
}
#endif
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2 || (argc == 3 && std::string(argv[2]) == "prepared-pointwise"),
            "supply the approved physical Ascend device index and optional prepared-pointwise mode");
    const int index = std::stoi(argv[1]);
    infini::rt::set_runtime_device_type(Device::Type::kAscend);
    check(rt::SetDevice(index), "select Ascend device");
    int actual = -1;
    check(rt::GetDevice(&actual), "read Ascend device");
    require(actual == index, "wrong physical device");
    Stream stream;
    if (argc == 3) {
#ifdef INFINIOPS_TEST_ASCEND_POINTWISE
      verify_pointwise(Device(Device::Type::kAscend, index), stream, true);
      std::cout << "PASS ascend legacy prepared Cast/Mul rebind device=" << index << '\n';
      return 0;
#else
      throw std::runtime_error("prepared legacy mode requires pointwise tests");
#endif
    }
    verify(Device(Device::Type::kAscend, index), stream);
#ifdef INFINIOPS_TEST_ASCEND_POINTWISE
    verify_pointwise(Device(Device::Type::kAscend, index), stream, false);
#endif
    std::cout << "PASS ascend fill device=" << index
              << " scalar+device_scalar+rebind+empty+support_domain+capture_policy"
#ifdef INFINIOPS_TEST_LEGACY_FILL
              << "+legacy_slot_zero+legacy_prepared_scalar+legacy_strided_int_domain"
#endif
#ifdef INFINIOPS_TEST_ASCEND_POINTWISE
              << "+cast_fp16_fp32+mul_broadcast+consecutive_rebind"
#endif
              << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

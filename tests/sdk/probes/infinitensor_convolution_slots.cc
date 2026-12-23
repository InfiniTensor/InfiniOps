#include <infini/ops.h>

#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infini::ops::generated_dispatch {
void CallConvolution(const Handle &, const Config &, Tensor, Tensor, std::optional<Tensor>,
                     std::vector<std::int64_t>, std::vector<std::int64_t>,
                     std::vector<std::int64_t>, bool, std::vector<std::int64_t>,
                     std::int64_t, Tensor);
std::vector<std::size_t> ActiveImplementationIndicesForConvolution(Device::Type);
} // namespace infini::ops::generated_dispatch

namespace {
using namespace infini::ops;
namespace dispatch = generated_dispatch;
namespace rt = infini::rt::runtime;

void check(rt::Error error, const char *operation) {
  if (error != rt::kSuccess)
    throw std::runtime_error(operation);
}

struct Stream {
  Stream() { check(rt::StreamCreate(&value), "StreamCreate"); }
  ~Stream() { rt::StreamDestroy(value); }
  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;
  rt::Stream value{};
};

class Buffer {
public:
  explicit Buffer(const std::vector<float> &values) : size_(values.size() * sizeof(float)) {
    check(rt::Malloc(&data_, size_), "Malloc");
    try {
      check(rt::Memcpy(data_, values.data(), size_, rt::kMemcpyHostToDevice), "upload");
    } catch (...) {
      rt::Free(data_);
      throw;
    }
  }
  ~Buffer() { rt::Free(data_); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;

  Tensor view(Device device, const Tensor::Shape &shape) const {
    return Tensor(data_, shape, DataType::kFloat32, device);
  }
  Tensor view(Device device, const Tensor::Shape &shape, const Tensor::Strides &strides) const {
    return Tensor(data_, shape, DataType::kFloat32, device, strides);
  }

  void verify(const char *label, const std::vector<float> &expected) const {
    std::vector<float> actual(expected.size());
    check(rt::Memcpy(actual.data(), data_, size_, rt::kMemcpyDeviceToHost), "download");
    if (actual != expected)
      throw std::runtime_error(std::string(label) + " values differ from reference");
    std::cout << label;
    for (float value : actual)
      std::cout << ' ' << std::hexfloat << value;
    std::cout << '\n';
  }

private:
  const std::size_t size_;
  void *data_{};
};

void grouped(Device device, const Handle &handle, rt::Stream stream, const Config &config) {
  const std::vector<float> x{1, 2, 3, 4, 2, 4, 6, 8, -1, 2, -3, 4, 1, -2, 3, -4};
  const std::vector<float> w{1, 2, 3, 4, 2, -1, 4, -3, 1, -1, 2, 1, 5, 0, -2, 3};
  const std::vector<float> b{1, 2, -1, -2};
  const std::vector<float> initial(12, 77);
  auto expected = initial;
  for (std::size_t oc = 0; oc < 4; ++oc) {
    for (std::size_t ox = 0; ox < 2; ++ox) {
      float total = b[oc];
      for (std::size_t ic = 0; ic < 2; ++ic)
        for (std::size_t k = 0; k < 2; ++k)
          total += x[((oc / 2) * 2 + ic) * 4 + 2 * ox + k] * w[(oc * 2 + ic) * 2 + k];
      expected[3 * oc + ox] = total;
    }
  }
  const Buffer input(x), weight(w), bias(b), out(initial);
  dispatch::CallConvolution(handle, config, input.view(device, {1, 4, 4}),
                            weight.view(device, {4, 2, 2}), bias.view(device, {4}),
                            {2}, {0}, {1}, false, {0}, 2,
                            out.view(device, {1, 4, 2}, {12, 3, 1}));
  check(rt::StreamSynchronize(stream), "grouped convolution synchronize");
  out.verify("grouped", expected);
  input.verify("unchanged input", x);
}

void transposed(Device device, const Handle &handle, rt::Stream stream, const Config &config) {
  const std::vector<float> x{1, 2, 3, 4, -4, -3, -2, -1};
  const std::vector<float> w{1, 2, -1, 1, 0, -2, 2, -1, 2, 2, -2, 1, 3, 0, 1, 2, 2, 0};
  std::vector<float> expected(24);
  for (int ic = 0; ic < 2; ++ic) {
    for (int ix = 0; ix < 4; ++ix) {
      for (int oc = 0; oc < 3; ++oc) {
        for (int k = 0; k < 3; ++k) {
          const auto ox = 2 * ix - 1 + k;
          if (ox >= 0 && ox < 8)
            expected[8 * oc + ox] += x[4 * ic + ix] * w[(3 * ic + oc) * 3 + k];
        }
      }
    }
  }
  const Buffer input(x), weight(w), out(std::vector<float>(expected.size(), 77));
  dispatch::CallConvolution(handle, config, input.view(device, {1, 2, 4}),
                            weight.view(device, {2, 3, 3}), std::nullopt,
                            {2}, {1}, {1}, true, {1}, 1, out.view(device, {1, 3, 8}));
  check(rt::StreamSynchronize(stream), "transposed convolution synchronize");
  out.verify("transposed", expected);
}

void run(Device device) {
  const std::vector<std::size_t> slots{0, 8};
  if (dispatch::ActiveImplementationIndicesForConvolution(device.type()) != slots)
    throw std::runtime_error("convolution slot catalog differs from the fixed SDK");
  infini::rt::set_runtime_device_type(device.type());
  check(rt::SetDevice(device.index()), "SetDevice");
  const Stream stream;
  Handle handle;
  handle.set_stream(stream.value);
  for (const auto slot : slots) {
    Config config;
    config.set_implementation_index(slot);
    std::cout << "slot=" << slot << '\n';
    grouped(device, handle, stream.value, config);
    if (slot == 8)
      transposed(device, handle, stream.value, config);
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 3)
      throw std::invalid_argument("usage: probe_infinitensor_convolution_slots <nvidia|metax> <ordinal>");
    const std::string platform = argv[1];
    if (platform != "nvidia" && platform != "metax")
      throw std::invalid_argument("expected nvidia or metax");
    const auto type = platform == "nvidia" ? Device::Type::kNvidia : Device::Type::kMetax;
    run(Device(type, std::stoi(argv[2])));
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

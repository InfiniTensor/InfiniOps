#include <infini/ops.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(WITH_MOORE)
#include <musa_runtime_api.h>
#endif

namespace {
using namespace infini::ops;

void Require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <class Op>
void NoCpuProvider() {
  Require(Op::active_implementation_indices(Device::Type::kCpu).empty(),
          "Unexpected CPU provider for a Moore-only operator.");
}

#if defined(WITH_MOORE)
void Check(musaError_t status) {
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
}

class Buffer {
 public:
  explicit Buffer(std::size_t n, float value = 0)
      : Buffer(std::vector<float>(n, value)) {}
  explicit Buffer(const std::vector<float>& values) : size_(values.size()) {
    Check(musaMalloc(&data_, size_ * sizeof(float)));
    const auto status = musaMemcpy(data_, values.data(), size_ * sizeof(float),
                                   musaMemcpyHostToDevice);
    if (status != musaSuccess) {
      musaFree(data_);
      Check(status);
    }
  }
  ~Buffer() { musaFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  Tensor View(const Tensor::Shape& shape) const {
    return {data_, shape, DataType::kFloat32, Device{Device::Type::kMoore, 0}};
  }
  Tensor View(const Tensor::Shape& shape,
              const Tensor::Strides& strides) const {
    return {data_, shape, DataType::kFloat32, Device{Device::Type::kMoore, 0},
            strides};
  }
  std::vector<float> Read() const {
    std::vector<float> result(size_);
    Check(musaMemcpy(result.data(), data_, size_ * sizeof(float),
                     musaMemcpyDeviceToHost));
    return result;
  }

 private:
  std::size_t size_;
  void* data_ = nullptr;
};

template <class Op>
void NativeSlot() {
  const auto indices = Op::active_implementation_indices(Device::Type::kMoore);
  Require(!indices.empty() && indices.front() == 0,
          "Moore native slot zero must be active.");
}

void TestConv(const Handle& handle, const Config& cfg, std::size_t batch,
              std::size_t length, bool has_bias) {
  const std::size_t channels = 32, pool = batch + 1;
  Buffer x(batch * length * channels, 0.5f);
  Buffer weight(channels * 4, -0.125f);
  Buffer bias(channels, 0.25f);
  Buffer fused_state(pool * channels * 3, 0.125f);
  Buffer plain_state(pool * channels * 3, 0.125f);
  Buffer fused(batch * length * channels), plain(batch * length * channels);
  const Tensor::Shape shape{batch, length, channels};
  const Tensor::Shape history_shape{pool, channels, 3};
  const auto w = weight.View({channels, 1, 4});
  const auto optional_bias =
      has_bias ? std::optional<Tensor>{bias.View({channels})} : std::nullopt;
  const auto input = x.View(shape), actual = fused.View(shape);
  const auto state = fused_state.View(history_shape);
  const std::optional<Tensor> none;
  auto expected_state = plain_state.View(history_shape);
  Require(
      CausalConv1dSilu::CanMake(cfg, input, w, optional_bias, state, actual),
      "Valid fused Conv rejected.");
  Require(
      !CausalConv1dSilu::CanMake(cfg, input, w, optional_bias, state, input),
      "Fused Conv accepted overlapping output.");
  CausalConv1dSilu::Call(handle, cfg, input, w, optional_bias, state, actual);
  CausalConv1d::Call(
      handle, cfg, input, w, expected_state, optional_bias, none, none, none,
      plain.View(shape),
      std::optional<Tensor>{plain_state.View({batch, channels, 3})});
  Check(musaStreamSynchronize(static_cast<musaStream_t>(handle.stream())));
  const auto raw = plain.Read();
  const auto result = fused.Read();
  for (std::size_t i = 0; i < raw.size(); ++i) {
    Require(std::abs(result[i] - raw[i] / (1 + std::exp(-raw[i]))) < 2e-6f,
            "Fused Conv differs from unfused Conv followed by SiLU.");
  }
  const auto written = fused_state.Read();
  Require(written == plain_state.Read(), "Conv state writeback mismatch.");
  Require(written.back() == 0.125f, "Conv modified an inactive history row.");
  std::cout << "PASS slot=0 "
            << (length == 1 ? "Metric5TunedDecodeConvSilu"
                            : "Metric5TunedPrefillConvSilu")
            << " B=" << batch << " L=" << length << " bias=" << has_bias
            << '\n';
}

void TestScan(const Handle& handle, const Config& cfg, std::size_t batch,
              std::size_t length) {
  const std::size_t channels = 4096, states = 16, pool = batch + 1;
  const Tensor::Shape data_shape{batch, length, channels};
  const Tensor::Shape bc_shape{batch, length, states};
  const Tensor::Shape state_shape{pool, channels, states};
  Buffer x(batch * length * channels, 0.3f), dt(batch * length * channels, -1);
  Buffer gate(batch * length * channels, 0.25f), d(channels, 0.5f);
  Buffer bias(channels, -0.1f), a_log(channels * states, std::log(1.5f));
  Buffer a_negative(channels * states, -1.5f);
  std::vector<float> b_values(batch * length * states),
      c_values(b_values.size());
  std::vector<float> b_layout(b_values.size()), c_layout(b_values.size());
  for (std::size_t row = 0; row < batch; ++row) {
    for (std::size_t t = 0; t < length; ++t) {
      for (std::size_t n = 0; n < states; ++n) {
        const auto index = (row * length + t) * states + n;
        const auto packed = (row * states + n) * length + t;
        b_values[index] = static_cast<float>(1 + (index % 13)) * 0.005f;
        c_values[index] = static_cast<float>(1 + (index % 7)) * -0.01f;
        b_layout[packed] = b_values[index];
        c_layout[packed] = c_values[index];
      }
    }
  }
  Buffer b(b_values), c(c_values), packed_b(b_layout), packed_c(c_layout);
  Buffer fast_state(pool * channels * states, 0.2f);
  Buffer plain_state(pool * channels * states, 0.2f);
  Buffer fast(batch * length * channels), plain(batch * length * channels);
  const Tensor::Strides strides{static_cast<Tensor::Stride>(length * states), 1,
                                static_cast<Tensor::Stride>(length)};
  const auto bv =
      length == 1 ? b.View(bc_shape) : packed_b.View(bc_shape, strides);
  const auto cv =
      length == 1 ? c.View(bc_shape) : packed_c.View(bc_shape, strides);
  const auto x_view = x.View(data_shape), dt_view = dt.View(data_shape);
  const auto a_view = a_negative.View({channels, states});
  const auto d_view = d.View({channels}), gate_view = gate.View(data_shape);
  const auto bias_view = bias.View({channels}), out = fast.View(data_shape);
  const auto state = fast_state.View(state_shape);
  using Scan = MambaSelectiveScanPrecomputedA;
  Require(Scan::CanMake(cfg, out, x_view, dt_view, bv, cv, a_view, d_view,
                        gate_view, bias_view, state),
          "Valid precomputed scan rejected.");
  if (length != 1) {
    Require(!Scan::CanMake(cfg, out, x_view, dt_view, b.View(bc_shape),
                           c.View(bc_shape), a_view, d_view, gate_view,
                           bias_view, state),
            "Prefill accepted incompatible B/C layout.");
  }
  Scan::Call(handle, cfg, out, x_view, dt_view, bv, cv, a_view, d_view,
             gate_view, bias_view, state);
  MambaSelectiveScan::Call(handle, cfg, plain.View(data_shape), x_view, dt_view,
                           b.View(bc_shape), c.View(bc_shape),
                           a_log.View({channels, states}), d_view, gate_view,
                           bias_view, plain_state.View(state_shape));
  Check(musaStreamSynchronize(static_cast<musaStream_t>(handle.stream())));
  auto compare = [](const auto& expected, const auto& actual) {
    for (std::size_t i = 0; i < expected.size(); ++i)
      Require(std::abs(expected[i] - actual[i]) < 1e-5f,
              "Precomputed scan output or state differs from generic scan.");
  };
  compare(plain.Read(), fast.Read());
  const auto written = fast_state.Read();
  compare(plain_state.Read(), written);
  for (std::size_t i = batch * channels * states; i < written.size(); ++i)
    Require(written[i] == 0.2f, "Scan modified an inactive state row.");
  std::cout << "PASS slot=0 "
            << (length == 1 ? "Metric5DecodeGrid<Moore,float,float,true,false>"
                            : "Metric5V8PrecomputedA<4>")
            << " B=" << batch << " L=" << length << '\n';
}

struct Stream {
  musaStream_t value = nullptr;
  Stream() { Check(musaStreamCreate(&value)); }
  ~Stream() { musaStreamDestroy(value); }
};
#endif
}  // namespace

int main() {
  try {
    NoCpuProvider<CausalConv1dSilu>();
    NoCpuProvider<MambaSelectiveScanPrecomputedA>();
#if defined(WITH_MOORE)
    char pci[32];
    Check(musaDeviceGetPCIBusId(pci, sizeof(pci), 0));
    if (const auto* expected = std::getenv("INFINI_OPS_TEST_MUSA_PCI")) {
      Require(std::string_view(pci).find(expected) != std::string_view::npos,
              "Visible Moore device does not match the expected PCI address.");
    }
    Check(musaSetDevice(0));
    std::cout << "Moore device PCI " << pci << '\n';
    NativeSlot<CausalConv1d>();
    NativeSlot<MambaSelectiveScan>();
    NativeSlot<CausalConv1dSilu>();
    NativeSlot<MambaSelectiveScanPrecomputedA>();
    Config cfg;
    cfg.set_implementation_index(0);
    Stream stream;
    Handle handle;
    handle.set_stream(stream.value);
    TestConv(handle, cfg, 4, 128, true);
    TestConv(handle, cfg, 16, 1, false);
    TestScan(handle, cfg, 1, 128);
    TestScan(handle, cfg, 4, 1);
    TestScan(handle, cfg, 16, 1);
#else
    std::cout
        << "PASS CPU build links C++ declarations without a CPU provider.\n";
#endif
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
}

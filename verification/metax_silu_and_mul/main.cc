#include <infini/ops/build_config.h>
#include <infini/ops/contracts/silu_and_mul.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::SiluAndMul;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void check(mcError_t status) { require(status == mcSuccess, mcGetErrorString(status)); }

struct Stream {
  mcStream_t value{};
  Stream() { check(mcStreamCreateWithFlags(&value, mcStreamNonBlocking)); }
  ~Stream() { mcStreamDestroy(value); }
  Stream(const Stream &) = delete;
};

struct Buffer {
  explicit Buffer(const std::vector<float> &data) : n(data.size()) {
    void *ptr = nullptr;
    check(mcMalloc(&ptr, n * sizeof(float)));
    storage.reset(ptr);
    check(mcMemcpy(ptr, data.data(), n * sizeof(float), mcMemcpyHostToDevice));
  }
  std::vector<float> read() const {
    std::vector<float> out(n);
    check(mcMemcpy(out.data(), storage.get(), n * sizeof(float), mcMemcpyDeviceToHost));
    return out;
  }
  std::size_t n;
  std::unique_ptr<void, decltype(&mcFree)> storage{nullptr, mcFree};
};

void check_support(Device device) {
  const Context context(device);
  const auto &registry = sdk::global_registry();
  const auto supports = [&](DataType dtype, Tensor::Size width) {
    const Tensor input(nullptr, {2 * width}, dtype, device);
    const Tensor out(nullptr, {width}, dtype, device);
    return bool(registry.can_prepare<Contract>(context, {input, out}, {}));
  };
  for (const auto dtype : {DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32}) {
    require(supports(dtype, 4) && supports(dtype, 0), "qualified SiLU dtype or empty shape rejected");
  }
  require(!supports(DataType::kFloat64, 4), "FP64 became available in the modern provider");
  require(!supports(DataType::kFloat32, std::uint64_t{4294967297}),
          "oversized SiLU output accepted");
  std::cout << "PASS METAX SILU support 8\n";
}

void run(Device device, const std::string &mode, bool padded) {
  Stream first, second;
  const std::size_t input_stride = padded ? 5 : 4;
  const std::size_t output_stride = padded ? 3 : 2;
  std::vector<float> a{1, -2, 3, 4, -1, 2, -3, 4};
  std::vector<float> b{2, 1, 5, 6, 0, -3, -2, 3};
  if (padded) {
    a.insert(a.begin() + 4, 75);
    b.insert(b.begin() + 4, 76);
  }
  const std::vector<float> sentinel(2 * output_stride, -37);
  Buffer x(a), y(b), u(sentinel), v(sentinel);
  const auto type = DataType::kFloat32;
  const Tensor::Strides inputs{static_cast<Tensor::Stride>(input_stride), 1};
  const Tensor::Strides outputs{static_cast<Tensor::Stride>(output_stride), 1};
  const Tensor input(x.storage.get(), {2, 4}, type, device, inputs);
  const Tensor other(y.storage.get(), {2, 4}, type, device, inputs);
  Tensor out(u.storage.get(), {2, 2}, type, device, outputs);
  Tensor next(v.storage.get(), {2, 2}, type, device, outputs);
  if (mode == "modern") {
    Context ctx(device), rebound(device);
    ctx.stream = first.value;
    rebound.stream = second.value;
    const auto &registry = sdk::global_registry();
    require(registry.provider_ids<Contract>(device.type()) == std::vector<std::string>{
                std::string("pilot.metax.silu_and_mul.0:") + Contract::hash},
            "unexpected modern provider");
    const Tensor wrong(u.storage.get(), {2, 1}, type, device);
    require(!registry.can_prepare<Contract>(ctx, {input, wrong}, {}), "invalid packed width accepted");
    auto plan = functional::prepare_silu_and_mul(ctx, input, out);
    require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0, "unexpected SiLU plan capability");
    plan.call(ctx, {input, out});
    check(mcStreamSynchronize(first.value));
    plan.call(rebound, {other, next});
    check(mcStreamSynchronize(second.value));
  } else {
#if INFINIOPS_ENABLE_LM_COMPAT
    Handle handle;
    handle.set_stream(first.value);
    const auto settings = SiluAndMul::DefaultConfig(device.type());
    require(settings.implementation_index() == 0 && SiluAndMul::CanMake(settings, input, out),
            "old slot 0 changed");
    if (mode == "legacy-call") {
      SiluAndMul::Call(handle, settings, input, out);
      SiluAndMul::Call(handle, settings, other, next);
    } else {
      require(mode == "legacy-plan", "unknown mode");
      auto plan = SiluAndMul::Make(settings, input, out);
      require(!plan->capture_safe() && plan->workspace_size_in_bytes() == 0, "unexpected old plan capability");
      (*plan)(handle, input, out);
      (*plan)(handle, other, next);
      check(mcStreamSynchronize(first.value));
    }
    check(mcStreamSynchronize(first.value));
#else
    throw std::invalid_argument("legacy case requires the dual-interface SDK");
#endif
  }
  require(x.read() == a && y.read() == b, "input modified");
  const auto verify = [&](const std::vector<float> &values, const std::vector<float> &data) {
    std::cout << "BITS";
    for (std::size_t i = 0; i < values.size(); ++i) {
      const auto row = i / output_stride, column = i % output_stride;
      const auto gate = column < 2 ? data[row * input_stride + column] : 0.0;
      const auto expected = column < 2 ? gate / (1 + std::exp(-gate)) * data[row * input_stride + column + 2] : -37;
      require(std::abs(values[i] - expected) < 3e-6, "SiLU output or padding differs");
      std::uint32_t bits;
      std::memcpy(&bits, &values[i], sizeof(bits));
      std::cout << ' ' << std::hex << bits << std::dec;
    }
    std::cout << '\n';
  };
  verify(u.read(), a);
  verify(v.read(), b);
}
} // namespace

extern "C" int metax_silu_main(int argc, char **argv) {
  try {
    require(argc == 3, "pass device and mode");
    const auto index = std::stoi(argv[1]);
    const Device device(Device::Type::kMetax, index);
    if (std::string(argv[2]) == "support") {
      check_support(device);
      return 0;
    }
    infini::rt::set_runtime_device_type(Device::Type::kMetax);
    check(mcSetDevice(index));
    run(device, argv[2], false);
    run(device, argv[2], true);
    std::cout << "PASS METAX SILU " << argv[2] << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

#ifndef METAX_SILU_PYTHON_HOST
int main(int argc, char **argv) { return metax_silu_main(argc, argv); }
#endif

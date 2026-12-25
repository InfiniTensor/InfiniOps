// Standalone consumer. All tensors are borrowed until the ordered snapshot
// copies complete. Only this test owns and synchronizes the InfiniRT stream.
#include <infini/ops/contracts/bias_activation.h>
#include <infini/rt/device_guard.h>
#include <stdexcept>
#include <string>

namespace {
namespace runtime = infini::rt::runtime;
using namespace infini::ops;

void check(runtime::Error status, const char *name) {
  if (status != runtime::kSuccess)
    throw std::runtime_error(std::string(name) + " failed: " + std::to_string(int(status)));
}

struct Stream {
  runtime::Stream value{};
  explicit Stream(bool create) {
    if (create) {
      check(runtime::StreamCreate(&value), "StreamCreate");
      if (!value) throw std::runtime_error("accelerator returned a null stream");
    }
  }
  Stream(const Stream &) = delete;
  ~Stream() {
    if (value) {
      runtime::StreamSynchronize(value);
      runtime::StreamDestroy(value);
    }
  }
};

void exercise(int index, int mode, int rows, int width, int pitch,
              void *x, void *bias, void *y, void *pre, void *snapshots) {
  constexpr auto type = Device::Type::BENCH_DEVICE;
  infini::rt::DeviceGuard active(type, index, true);
  Device device(type, index);
  Context ctx(device);
  const bool explicit_stream = mode != 0 && type != Device::Type::kCpu;
  Stream stream(explicit_stream);
  ctx.stream = stream.value;
  using Size = Tensor::Shape::value_type;
  const Size n = rows, d = width;
  auto matrix = [&](void *ptr, int stride) {
    return Tensor(ptr, {n, d}, DataType::kBFloat16, device, {stride, 1});
  };
  contracts::BiasActivation::Args args{
      matrix(x, pitch), Tensor(bias, {d}, DataType::kBFloat16, device, {1}),
      matrix(y, width), matrix(pre, width)};
  contracts::BiasActivation::Attrs attrs{2};
  Policy policy{std::string("aten.") + contracts::BiasActivation::key};
  if (mode && type == Device::Type::kCpu) {
    ctx.stream = &mode;
    if (functional::can_prepare_bias_activation(ctx, args, attrs, policy))
      throw std::runtime_error("CPU unexpectedly accepted an external stream");
    return;
  }
  auto plan = functional::prepare_bias_activation_args(ctx, args, attrs, policy);
  std::size_t bytes = n * d * sizeof(std::uint16_t);
  for (int iteration = 0; iteration < 2; ++iteration) {
    if (explicit_stream) {
      check(runtime::MemsetAsync(y, 0, bytes, stream.value), "MemsetAsync");
      check(runtime::MemsetAsync(pre, 0, bytes, stream.value), "MemsetAsync");
    }
    if (iteration == 0) functional::bias_activation_args(ctx, args, attrs, policy);
    else plan.run(ctx, args);
    if (explicit_stream) {
      auto *dst = static_cast<char *>(snapshots) + 2 * iteration * bytes;
      check(runtime::MemcpyAsync(dst, y, bytes, runtime::kMemcpyDeviceToDevice, stream.value),
            "snapshot activation");
      check(runtime::MemcpyAsync(dst + bytes, pre, bytes, runtime::kMemcpyDeviceToDevice, stream.value),
            "snapshot sum");
    }
  }
  if (explicit_stream) check(runtime::StreamSynchronize(stream.value), "StreamSynchronize");
}
} // namespace

extern "C" const char *check_stream(int index, int mode, int rows, int width, int pitch,
                                    void *x, void *bias, void *y, void *pre, void *snapshots) {
  static thread_local std::string reason;
  try {
    exercise(index, mode, rows, width, pitch, x, bias, y, pre, snapshots);
    return nullptr;
  } catch (const std::exception &e) {
    reason = e.what();
    return reason.c_str();
  }
}

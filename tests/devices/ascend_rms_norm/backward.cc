#include <infini/ops/contracts/rms_norm_backward.h>

#include <limits>
#include <stdexcept>
#include <string>

// Keep torch_npu initialized in the calling Python process. All storage and
// the optional stream belong to that process and outlive this invocation.
extern "C" const char *check_ascend_rms_backward(
    void **data, int device, void *stream, std::size_t rows, std::size_t width,
    std::ptrdiff_t pitch, int mode) {
  using namespace infini::ops;
  using C = contracts::RmsNormBackward;
  try {
    infini::rt::set_runtime_device_type(Device::Type::kAscend);
    Device dev(Device::Type::kAscend, device);
    Context ctx(dev);
    ctx.stream = stream;
    constexpr auto bf = DataType::kBFloat16;
    C::Args a{Tensor(data[0], {rows, width}, bf, dev, {pitch, 1}),
              Tensor(data[1], {rows, width}, bf, dev),
              Tensor(data[2], {width}, bf, dev),
              Tensor(data[3], {rows}, DataType::kFloat32, dev),
              Tensor(data[4], {rows, width}, bf, dev), std::nullopt};
    if (data[5]) a.dw.emplace(data[5], Tensor::Shape{width}, bf, dev);
    const C::Attrs attrs{1.e-6f, mode};
    const Policy rows_policy{"aten.ascend.rms_norm_backward.rows"};
    auto normal = functional::prepare_rms_norm_backward_args(ctx, a, attrs);
    if (normal.provider_id() != std::string("aten.") + C::key)
      throw std::runtime_error("unexpected default RMSNorm backward provider");
    using functional::can_prepare_rms_norm_backward;
    if (can_prepare_rms_norm_backward(ctx, a, {0.f, mode}, rows_policy) ||
        can_prepare_rms_norm_backward(ctx, a, {std::numeric_limits<float>::quiet_NaN(), mode}, rows_policy) ||
        can_prepare_rms_norm_backward(ctx, a, {attrs.eps, 2}, rows_policy) ||
        can_prepare_rms_norm_backward(ctx, {a.dy, a.x, a.w, a.w, a.dx, a.dw}, attrs, rows_policy))
      throw std::runtime_error("accepted invalid backward metadata");
    auto plan = functional::prepare_rms_norm_backward_args(ctx, a, attrs, rows_policy);
    if (plan.provider_id() != rows_policy.provider_id)
      throw std::runtime_error("wrong explicit RMSNorm backward provider");
    plan.call(ctx, a);
    return nullptr;
  } catch (const std::exception &e) {
    static thread_local std::string error;
    error = e.what();
    return error.c_str();
  }
}

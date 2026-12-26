#include <infini/ops/contracts/qk_rms_rope_backward.h>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Op = contracts::QkRmsRopeBackward;
using Plan = functional::QkRmsRopeBackwardPlan;

// Borrow torch_npu storage. The caller keeps both sets of tensors alive
// through completion, including when switching streams on the same Plan.
Op::Args arguments(void **p, const Device &dev, const std::size_t *shape) {
  const auto t = shape[0], hq = shape[1], hk = shape[2], d = shape[3], r = shape[4];
  constexpr auto bf = DataType::kBFloat16;
  auto rows = [&](int i, std::size_t h, std::size_t pitch) {
    return Tensor(p[i], {t, h, d}, bf, dev,
                  {std::ptrdiff_t(h * pitch), std::ptrdiff_t(pitch), 1});
  };
  auto weight = [&](int i) { return Tensor(p[i], {d}, bf, dev); };
  Op::Args a{rows(0, hq, shape[6]), rows(1, hk, d), rows(2, hq, shape[5]),
             rows(3, hk, d), weight(4), weight(5), Tensor(p[6], {t, r}, bf, dev),
             Tensor(p[7], {t, r}, bf, dev), Tensor(p[8], {t, hq}, DataType::kFloat32, dev),
             Tensor(p[9], {t, hk}, DataType::kFloat32, dev), rows(10, hq, d),
             rows(11, hk, d), std::nullopt, std::nullopt};
  if (p[12]) a.dwq.emplace(weight(12));
  if (p[13]) a.dwk.emplace(weight(13));
  return a;
}
} // namespace

// A null handle prepares without writing. Later calls rebind the storage.
extern "C" const char *qk_check(void **handle, void **p, const std::size_t *shape,
                                int device, void *stream, float eps, int mode, int rotary) {
  try {
    infini::rt::set_runtime_device_type(Device::Type::kAscend);
    Context ctx(Device(Device::Type::kAscend, device));
    ctx.stream = stream;
    auto a = arguments(p, ctx.device, shape);
    if (*handle) {
      static_cast<Plan *>(*handle)->call(ctx, a);
    } else {
      auto plan = functional::prepare_qk_rms_rope_backward_args(ctx, a, {eps, mode, rotary});
      if (plan.provider_id() != std::string("aten.") + Op::key)
        throw std::runtime_error("unexpected QK RMS RoPE backward provider");
      *handle = new Plan(std::move(plan));
    }
    return nullptr;
  } catch (const std::exception &e) {
    static thread_local std::string error;
    error = e.what();
    return error.c_str();
  }
}

extern "C" void qk_release(void *handle) { delete static_cast<Plan *>(handle); }

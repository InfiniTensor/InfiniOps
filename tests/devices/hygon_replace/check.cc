// Standalone next consumer. Caller retains all tensors and both streams.
#include <infini/ops/contracts/embedding_replace_backward.h>
#include <infini/rt/device_guard.h>
#include <chrono>

using namespace infini::ops;
using Op = contracts::EmbeddingReplaceBackward;

extern "C" const char *replace_call(int t, int h, int v, int m, int pitch, int pad, float scale,
                                    void *stream, void *other, void **data, void **rebind,
                                    double *us) {
  static thread_local std::string message;
  try {
    constexpr auto type = Device::Type::kHygon;
    infini::rt::DeviceGuard active(type, 0, true);
    Device device(type, 0);
    Context ctx(device);
    ctx.stream = stream;
    using Size = Tensor::Shape::value_type;
    auto matrix = [&](void *p, int n) {
      return Tensor(p, {Size(n), Size(h)}, DataType::kBFloat16, device, {pitch, 1});
    };
    auto args = [&](void **p) {
      Op::Args a{matrix(p[0], t), Tensor(p[1], {Size(t)}, DataType::kInt64, device, {1}),
                 Tensor(p[2], {Size(m)}, DataType::kInt32, device, {1}), {}, {}};
      if (p[3]) a.dtable.emplace(matrix(p[3], v));
      if (p[4]) a.dupdates.emplace(matrix(p[4], m));
      return a;
    };
    auto a = args(data);
    Op::Attrs attrs{pad, scale};
    Policy policy{std::string("aten.") + Op::key};
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    if (rebind) {
      auto plan = functional::prepare_embedding_replace_backward_args(ctx, a, attrs, policy);
      ctx.stream = other;
      plan.run(ctx, args(rebind));
    } else {
      functional::embedding_replace_backward_args(ctx, a, attrs, policy);
    }
    namespace rt = infini::rt::runtime;
    if (rt::StreamSynchronize(static_cast<rt::Stream>(ctx.stream)) != rt::kSuccess)
      throw std::runtime_error("stream synchronization failed");
    *us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    return nullptr;
  } catch (const std::exception &e) {
    message = e.what();
    return message.c_str();
  }
}

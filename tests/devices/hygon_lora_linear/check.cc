// External next SDK consumer. Both streams and all storage are borrowed.
#include <infini/ops/contracts/lora_linear.h>
#include <infini/rt/device_guard.h>
#include <string>

using namespace infini::ops;
using Op = contracts::LoraLinear;

extern "C" const char *check_lora(int tokens, int features, int hidden, float scale,
                                  void *first, void *second, void **initial, void **rebound) {
  static thread_local std::string message;
  try {
    constexpr auto type = Device::Type::kHygon;
    infini::rt::DeviceGuard active(type, 0, true);
    Device device(type, 0);
    Context ctx(device);
    auto args = [&](void **p) {
      auto matrix = [&](int i, std::size_t rows, std::size_t cols) {
        return Tensor(p[i], {rows, cols}, DataType::kBFloat16, device);
      };
      return Op::Args{matrix(0, tokens, features), matrix(1, hidden, features),
                      matrix(2, 8, features), matrix(3, hidden, 8),
                      matrix(4, tokens, hidden), matrix(5, tokens, 8)};
    };
    ctx.stream = first;
    Policy policy{std::string("aten.") + Op::key};
    auto plan = functional::prepare_lora_linear_args(ctx, args(initial), {scale}, policy);
    if (plan.provider_id() != policy.provider_id || plan.workspace_size_in_bytes() != 0)
      return "unexpected provider or workspace";
    plan.run(ctx, args(initial));
    namespace rt = infini::rt::runtime;
    auto finish = [&] {
      if (rt::StreamSynchronize(static_cast<rt::Stream>(ctx.stream)) != rt::kSuccess)
        throw std::runtime_error("stream synchronization failed");
    };
    finish();
    ctx.stream = second;
    plan.run(ctx, args(rebound));
    finish();
    return nullptr;
  } catch (const std::exception &e) {
    message = e.what();
    return message.c_str();
  }
}

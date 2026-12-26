#include <infini/ops/contracts/lora_linear_backward.h>
#include <cstdio>
#include <algorithm>
extern "C" int hipStreamSynchronize(void *);

// Called from a process with the Hygon torch runtime initialized. Rebind
// all tensors and the borrowed HIP stream on a single strict next plan.
extern "C" __attribute__((visibility("default"))) int check_backward(int rows, int rank, int with_dx, void **buffers,
                              void **streams) {
  using namespace infini::ops;
  using C = contracts::LoraLinearBackward;
  try {
    const Device device(Device::Type::kHygon, 0);
    Context ctx(device);
    auto bind = [&](void **p) {
      auto tensor = [&](int i, std::size_t m, std::size_t n) {
        return Tensor(p[i], {m, n}, DataType::kBFloat16, device);
      };
      constexpr int f = 12288, h = 4096;
      C::Args a{tensor(0, rows, h), tensor(1, rows, f), tensor(2, h, f),
                tensor(3, rank, f), tensor(4, h, rank), tensor(5, rows, rank),
                {}, tensor(7, rank, f), tensor(8, h, rank)};
      if (with_dx) a.dx.emplace(tensor(6, rows, f));
      return a;
    };
    ctx.stream = streams[0];
    auto first = bind(buffers);
    auto plan = functional::prepare_lora_linear_backward_args(ctx, first, {2.f});
    std::printf("%s T=%d R=%d dx=%d\n", plan.provider_id().c_str(), rows, rank, with_dx);
    for (int i = 0; i < 2; ++i) {
      ctx.stream = streams[i];
      auto a = bind(buffers + 9 * i);
      void *bad[9];
      std::copy_n(buffers + 9 * i, 9, bad);
      bad[7] = bad[3];
      if (plan.run_if_supported(ctx, bind(bad), {2.f})) return 2;
      bad[7] = buffers[9 * i + 7];
      bad[8] = bad[7];
      if (plan.run_if_supported(ctx, bind(bad), {2.f})) return 3;
      plan.call(ctx, a);
      if (hipStreamSynchronize(ctx.stream) != 0) return 4;
    }
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "LoRA backward failed: %s\n", error.what());
    return 1;
  }
}

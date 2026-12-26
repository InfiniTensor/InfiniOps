// This consumer deliberately does not include or prepare the forward contract.
// Exact integer inputs keep the test independent of the CNNL reduction order.
#include "device.h"
#include <infini/ops/contracts/convolution_backward.h>

#include <iostream>
#include <optional>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Backward = contracts::ConvolutionBackward;
using Values = std::vector<float>;
constexpr auto fp32 = DataType::kFloat32;

void exercise(Device device) {
  constexpr int N = 2, I = 3, O = 6, H = 9, W = 8, K = 5, Y = H - K + 1, X = W - K + 1;
  Values x(N * I * H * W), w(O * I * K * K), g(N * O * Y * X);
  Values dx(x.size()), dw(w.size()), db(O);
  for (Values *v : {&x, &w, &g})
    for (std::size_t i = 0; i < v->size(); ++i)
      (*v)[i] = float(int((i * 3 + i / 11) % 17) - 8);

  for (int n = 0; n < N; ++n)
    for (int o = 0; o < O; ++o)
      for (int y = 0; y < Y; ++y)
        for (int t = 0; t < X; ++t) {
          const auto grad = g[((n * O + o) * Y + y) * X + t];
          db[o] += grad;
          for (int i = 0; i < I; ++i)
            for (int r = 0; r < K; ++r)
              for (int s = 0; s < K; ++s) {
                const int a = ((n * I + i) * H + y + r) * W + t + s;
                const int b = ((o * I + i) * K + r) * K + s;
                dx[a] += grad * w[b];
                dw[b] += grad * x[a];
              }
        }

  Buffer input(x.size() * sizeof(float)), weight(w.size() * sizeof(float)), grad(g.size() * sizeof(float));
  Buffer gx(input.bytes), gw(weight.bytes), gb(db.size() * sizeof(float));
  input.put(x);
  weight.put(w);
  grad.put(g);
  Queue queue;
  Context ctx(device);
  ctx.stream = queue.value;
  const auto &registry = sdk::global_registry();
  const Policy provider{std::string("cambricon.cnnl.convolution_backward:") + Backward::hash};
  const Backward::Attrs attrs{{1, 1}, {0, 0}, {1, 1}, 1, false};
  Values untouched_x(x.size(), -777.f), untouched_w(w.size(), -777.f), untouched_b(O, -777.f);
  for (unsigned mask = 1; mask <= 7; ++mask) {
    gx.put(untouched_x);
    gw.put(untouched_w);
    gb.put(untouched_b);
    Backward::Args args{Tensor(grad.data, {N, O, Y, X}, fp32, device),
                        Tensor(input.data, {N, I, H, W}, fp32, device),
                        Tensor(weight.data, {O, I, K, K}, fp32, device),
                        std::nullopt, std::nullopt, std::nullopt};
    if (mask & 1) args.grad_input.emplace(gx.data, Tensor::Shape{N, I, H, W}, fp32, device);
    if (mask & 2) args.grad_weight.emplace(gw.data, Tensor::Shape{O, I, K, K}, fp32, device);
    if (mask & 4) args.grad_bias.emplace(gb.data, Tensor::Shape{O}, fp32, device);
    auto plan = registry.prepare<Backward>(ctx, args, attrs, provider);
    require(plan.provider_id() == provider.provider_id, "wrong backward route");
    Buffer scratch(plan.workspace_size_in_bytes());
    Context call(ctx);
    call.workspace = scratch.data;
    call.workspace_size_in_bytes = scratch.bytes;
    plan.run(call, args);
    check(cnrtQueueSync(queue.value));
    require(gx.get<float>() == (mask & 1 ? dx : untouched_x), "input gradient");
    require(gw.get<float>() == (mask & 2 ? dw : untouched_w), "weight gradient");
    require(gb.get<float>() == (mask & 4 ? db : untouched_b), "bias gradient");
    std::cout << "independent backward mask=" << mask << " ok\n";
  }
}
} // namespace

int main() try {
  using namespace infini::ops;
  cambricon_test::use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  exercise(Device(Device::Type::kCambricon, 0));
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}

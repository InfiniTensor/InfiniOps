// Regression for the split next path used by InternVL on MLU590-M9D.
// Build with cambricon/bang/{activations,mul}, cambricon/cnnl/pointwise_ops
// and the activation/gated_activation_backward public contract.
#include "device.h"
#include <infini/ops/contracts/gated_activation_backward.h>
#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/silu.h>
#include <infini/ops/contracts/silu_backward.h>
#include <cnnl.h>
#include <algorithm>
#include <cstring>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Op = contracts::GatedActivationBackward;
using Word = std::uint16_t;
const Device device(Device::Type::kCambricon, 0);

// Raw BF16 words. Derivative and activation are both sensitive to the
// rounding boundary. Expected results pin the deployed split implementation.
struct Case {
  Word gate, dy, up, dgate, dup;
};
constexpr Case cases[] = {
    // No intermediate rounding would give 0x3e19 and 0x3ebd respectively.
    {0x3f00, 0xbe9f, 0xbf26, 0x3e18, 0xbdc6},
    {0x3f80, 0x3f01, 0x3f80, 0x3eef, 0x3ebc},
    // Multiplying by dy*up before completing the derivative gives 0x8033.
    {0xc23f, 0x1f80, 0x3f80, 0x8032, 0x8034},
    // FP32 vector exp followed by RN division differs from CNNL here.
    {0xc25b, 0xb96d, 0x2c16, 0x016c, 0x14cd},
    {0xc18c, 0x4235, 0x40ca, 0xb8f8, 0xb7a7},
    {0xc192, 0x5f48, 0xb005, 0x44b3, 0xd435},
    {0xc0fe, 0x2806, 0xbd77, 0x21a3, 0xa3c3},
    {0xc1c5, 0x2e7c, 0xf58d, 0x550f, 0x9f07},
    // dy and up can share read-only storage.
    {0xc192, 0x3ca3, 0x3ca3, 0xaeb3, 0xb194},
    {0xc109, 0x2689, 0x2689, 0x88da, 0xa1e5},
};

void exercise(std::size_t rows, std::size_t width) {
  const auto n = rows * width;
  std::vector<Word> x(n + 128), y(x.size()), z(x.size()), guard(x.size(), 0xa551);
  Buffer gate(x.size() * 2), dy(gate.bytes), up(gate.bytes), dg(gate.bytes), du(gate.bytes);
  Buffer activation(gate.bytes), da(gate.bytes);
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  const auto &reg = sdk::global_registry();
  auto view = [&](Buffer &b, int offset) {
    return Tensor(static_cast<Word *>(b.data) + offset, {rows, width}, DataType::kBFloat16, device);
  };
  auto silu = reg.prepare<contracts::Silu>(ctx, {view(gate, 64), view(activation, 64)}, {});
  auto mul = reg.prepare<contracts::Mul>(ctx, {view(dy, 64), view(up, 64), view(da, 64)}, {});
  auto backward = reg.prepare<contracts::SiluBackward>(
      ctx, {view(da, 64), view(gate, 64), view(dg, 64)}, {});
  require(backward.provider_id() == std::string("cambricon.cnnl.silu_backward:") +
                                       contracts::SiluBackward::hash, "expected CNNL SiLU backward");
  Buffer ws(std::max({silu.workspace_size_in_bytes(), mul.workspace_size_in_bytes(),
                      backward.workspace_size_in_bytes()}));
  ctx.workspace = ws.data;
  ctx.workspace_size_in_bytes = ws.bytes;
  for (int step = 0; step < 3; ++step) {
    auto queue = step == 1 ? second.value : first.value;
    ctx.stream = queue;
    const int offset = step == 1 ? 1 : 64;
    auto expected_g = guard, expected_u = guard;
    for (std::size_t i = 0; i < n; ++i) {
      const auto &c = cases[step == 2 ? 8 + i % 2 : i % std::size(cases)];
      auto j = i + offset;
      x[j] = c.gate;
      y[j] = c.dy;
      z[j] = c.up;
      expected_g[j] = c.dgate;
      expected_u[j] = c.dup;
    }
    gate.put(x);
    dy.put(y);
    up.put(z);
    dg.put(guard);
    du.put(guard);
    auto d = view(dy, offset), g = view(gate, offset), u = view(step == 2 ? dy : up, offset);
    auto out_g = view(dg, offset), out_u = view(du, offset);
    auto act = view(activation, offset), grad = view(da, offset);
    require(bool(Op::validate(ctx, {d, g, u, out_g, out_u}, {}, true)), "invalid control");
    for (auto bad : {d, g, u, view(gate, offset + 1), out_u, view(du, offset + 1)})
      require(!Op::validate(ctx, {d, g, u, bad, out_u}, {}, true), "accepted output overlap");
    silu.run(ctx, {g, act});
    mul.run(ctx, {d, act, out_u});
    mul.run(ctx, {d, u, grad});
    backward.run(ctx, {grad, g, out_g});
    check(cnrtQueueSync(queue));
    require(gate.get<Word>() == x && dy.get<Word>() == y && up.get<Word>() == z,
            "modified input");
    require(dg.get<Word>() == expected_g, "dgate or padding mismatch");
    require(du.get<Word>() == expected_u, "dup or padding mismatch");
    std::cout << rows << "x" << width << " binding=" << step << " passed" << std::endl;
  }
}
} // namespace

int main() {
  use_isolated_card();
  int major, minor, patch;
  cnnlGetLibVersion(&major, &minor, &patch);
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  require(major == 2 && minor == 2 && patch == 14 && !std::strcmp(prop.name, "MLU590-M9D"),
          "requires CNNL 2.2.14 on MLU590-M9D");
  for (auto width : {4095, 4096, 4097, 12288})
    exercise(1, width);
  exercise(330, 12288);
}

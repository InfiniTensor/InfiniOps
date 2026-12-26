// Installed next SDK with bang/{gated_activation,activations,activation_ops,mul}
// and cnnl/pointwise_ops. Compare to the actual dense split plans on device.
#include "device.h"
#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>
#include <infini/ops/contracts/gelu.h>
#include <infini/ops/contracts/gelu_backward.h>
#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/silu.h>
#include <infini/ops/contracts/silu_backward.h>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>
#include <type_traits>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using F = contracts::GatedActivation;
using B = contracts::GatedActivationBackward;
using Word = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
const Device device(Device::Type::kCambricon, 0);
const Policy fwd{"cambricon.bang.gated_activation"};
const Policy bwd{"cambricon.bang.gated_activation_backward"};

void identify() {
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (int i = 0; i < 16; ++i)
    std::snprintf(uuid + 2 * i, 3, "%02x", static_cast<unsigned char>(prop.uuid.uuid[i]));
  std::cout << "visible=1 logical=0 device=" << prop.name << " uuid=" << uuid << std::endl;
  const auto *expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID");
  require(!expected || !std::strcmp(uuid, expected), "device UUID mismatch");
}

Word rounded(float x) {
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

template<class Call> void reject(Call call) {
  try { call(); } catch (const std::invalid_argument &) { return; }
  throw std::runtime_error("invalid binding accepted");
}

void equal_words(const char *name, const std::vector<Word> &got, const std::vector<Word> &expected) {
  require(got.size() == expected.size(), "buffer size changed");
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i] != expected[i]) {
      std::cerr << name << " index=" << i << std::hex << " got=" << got[i]
                << " expected=" << expected[i] << std::dec << std::endl;
      throw std::runtime_error("BF16 or guard mismatch");
    }
  }
}

template<bool gelu>
void exercise(std::size_t rows, std::size_t width, bool packed, bool stress) {
  using Act = std::conditional_t<gelu, contracts::Gelu, contracts::Silu>;
  using Grad = std::conditional_t<gelu, contracts::GeluBackward, contracts::SiluBackward>;
  typename Act::Attrs av{};
  typename Grad::Attrs bv{};
  if constexpr (gelu) av.tanh_approximation = bv.tanh_approximation = true;
  const auto n = rows * width;
  const auto pitch = packed ? width * 2 : width;
  const auto span = rows * pitch + 128;
  std::vector<Word> x(n), u(n), d(n), guard(span, 0xa551);
  Buffer gate(span * 2), up(span * 2), dy(span * 2), y(span * 2), dg(span * 2), du(span * 2);
  Buffer rx(n * 2), ru(n * 2), rd(n * 2), activation(n * 2), da(n * 2);
  Buffer ry(n * 2), rg(n * 2), rup(n * 2);
  auto dense = [&](Buffer &buf) { return Tensor(buf.data, {rows, width}, bf, device); };
  auto view = [&](Buffer &buf, std::size_t pos) {
    return Tensor(static_cast<Word *>(buf.data) + pos, {rows, width}, bf, device,
                  {static_cast<std::ptrdiff_t>(pitch), 1});
  };
  const auto g0 = dense(rx), u0 = dense(ru), d0 = dense(rd), a = dense(activation);
  const auto grad = dense(da), y0 = dense(ry), dg0 = dense(rg), du0 = dense(rup);
  const auto &reg = sdk::global_registry();
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  auto f = reg.prepare<F>(ctx, {view(gate, 64), view(up, 64), view(y, 64)}, {gelu}, fwd);
  auto b = reg.prepare<B>(ctx, {view(dy, 64), view(gate, 64), view(up, 64),
                                view(dg, 64), view(du, 64)}, {gelu}, bwd);
  require(f.provider_id() == fwd.provider_id && b.provider_id() == bwd.provider_id &&
          !f.workspace_size_in_bytes() && !b.workspace_size_in_bytes(), "unexpected gate plan");
  auto act = reg.prepare<Act>(ctx, {g0, a}, av);
  auto mul = reg.prepare<contracts::Mul>(ctx, {a, u0, y0}, {});
  auto back = reg.prepare<Grad>(ctx, {grad, g0, dg0}, bv);
  Buffer ws(std::max({act.workspace_size_in_bytes(), mul.workspace_size_in_bytes(),
                      back.workspace_size_in_bytes()}));
  ctx.workspace = ws.data;
  ctx.workspace_size_in_bytes = ws.bytes;
  std::mt19937 rng(2306);
  std::normal_distribution<float> normal;
  check(cnrtQueueSync(first.value));
  check(cnrtQueueSync(second.value));
  for (int step = 0; step < 2; ++step) {
    std::cout << "act=" << gelu << " " << rows << "x" << width << " packed=" << packed
              << " stress=" << stress << " binding=" << step << std::endl;
    auto queue = step ? second.value : first.value;
    ctx.stream = queue;
    const auto offset = step ? 1u : 64u;
    const auto other = packed ? offset + width : offset;
    auto gate_data = guard, up_data = guard, dy_data = guard;
    for (std::size_t i = 0; i < n; ++i) {
      x[i] = stress ? Word(i) : rounded(normal(rng));
      u[i] = stress && step ? Word(rng()) : rounded(normal(rng));
      d[i] = stress && step ? Word(rng()) : rounded(normal(rng));
      // Pin the two SiLU rounding boundaries and the order of the final
      // derivative multiply independently of random coverage.
      if (!gelu && !stress && i < 3) {
        constexpr Word cases[][3] = {{0x3f00, 0xbf26, 0xbe9f},
                                     {0x3f80, 0x3f80, 0x3f01},
                                     {0xc23f, 0x3f80, 0x1f80}};
        x[i] = cases[i][0];
        u[i] = cases[i][1];
        d[i] = cases[i][2];
      }
      const auto j = i / width * pitch + i % width;
      gate_data[offset + j] = x[i];
      (packed ? gate_data : up_data)[other + j] = u[i];
      dy_data[offset + j] = d[i];
    }
    gate.put(gate_data);
    up.put(up_data);
    dy.put(dy_data);
    y.put(guard);
    dg.put(guard);
    du.put(guard);
    rx.put(x);
    ru.put(u);
    rd.put(d);
    const auto g = view(gate, offset), v = view(packed ? gate : up, other);
    const auto delta = view(dy, offset), result = view(y, offset);
    const auto out_g = view(dg, offset), out_u = view(packed ? dg : du, other);
    const F::Args forward{g, v, result};
    const B::Args backward{delta, g, v, out_g, out_u};
    const Tensor missing(nullptr, g.shape(), bf, device, g.strides());
    require(bool(reg.can_prepare<B>(ctx, {missing, g, v, missing, missing}, {gelu}, bwd)),
            "metadata-only probe failed");
    require(!reg.can_prepare<F>(ctx, forward, {2}, fwd) &&
            !reg.can_prepare<B>(ctx, backward, {-1}, bwd), "invalid activation accepted");
    const Tensor empty(nullptr, {0, width}, bf, device);
    require(!reg.can_prepare<F>(ctx, {empty, empty, empty}, {}, fwd), "zero size accepted");
    require(!reg.can_prepare<B>(ctx, {empty, empty, empty, empty, empty}, {}, bwd),
            "empty backward accepted");
    const Tensor wrong_type(nullptr, {rows, width}, DataType::kFloat32, device);
    const Tensor columns(nullptr, {rows, width}, bf, device,
                         {static_cast<std::ptrdiff_t>(2 * width), 2});
    require(!reg.can_prepare<F>(ctx, {wrong_type, v, result}, {}, fwd) &&
            !reg.can_prepare<F>(ctx, {columns, v, result}, {}, fwd) &&
            !reg.can_prepare<B>(ctx, {columns, g, v, out_g, out_u}, {}, bwd),
            "unsupported dtype or layout accepted");
    auto wrong_device = Context(Device(Device::Type::kCpu));
    wrong_device.stream = queue;
    reject([&] { f.run(wrong_device, forward); });
    reject([&] { b.run(wrong_device, backward); });
    auto no_stream = ctx;
    no_stream.stream = nullptr;
    reject([&] { f.run(no_stream, forward); });
    reject([&] { b.run(no_stream, backward); });
    reject([&] { f.run(ctx, {missing, v, result}); });
    reject([&] { b.run(ctx, {delta, g, v, missing, out_u}); });
    reject([&] { f.run(ctx, {g, v, missing}); });
    reject([&] { b.run(ctx, {missing, g, v, out_g, out_u}); });
    reject([&] { f.run(ctx, forward, {!gelu}); });
    reject([&] { b.run(ctx, backward, {!gelu}); });
    reject([&] { f.run(ctx, {g, v, g}); });
    reject([&] { b.run(ctx, {delta, g, v, out_u, out_u}); });
    if (width > 1) reject([&] { b.run(ctx, {delta, g, v, view(gate, offset + 1), out_u}); });
    act.run(ctx, {g0, a});
    mul.run(ctx, {a, u0, y0});
    mul.run(ctx, {d0, a, du0});
    mul.run(ctx, {d0, u0, grad});
    back.run(ctx, {grad, g0, dg0});
    f.run(ctx, forward);
    b.run(ctx, backward);
    check(cnrtQueueSync(queue));
    equal_words("gate", gate.get<Word>(), gate_data);
    equal_words("up", up.get<Word>(), up_data);
    equal_words("dy", dy.get<Word>(), dy_data);
    auto expected_y = guard, expected_g = guard, expected_u = guard;
    auto ref = ry.get<Word>(), ref_g = rg.get<Word>(), ref_u = rup.get<Word>();
    for (std::size_t i = 0; i < n; ++i) {
      const auto j = i / width * pitch + i % width;
      expected_y[offset + j] = ref[i];
      expected_g[offset + j] = ref_g[i];
      (packed ? expected_g : expected_u)[other + j] = ref_u[i];
    }
    if (!gelu && !stress && n >= 3)
      require(ref_g[0] == 0x3e18 && ref_u[1] == 0x3ebc && ref_g[2] == 0x8032,
              "split reference rounding changed");
    equal_words("y", y.get<Word>(), expected_y);
    equal_words("dgate", dg.get<Word>(), expected_g);
    equal_words("dup", du.get<Word>(), expected_u);
    std::cout << "PASS" << std::endl;
  }
}
} // namespace

int main() {
  identify();
  exercise<true>(316, 10240, false, false);
  exercise<false>(330, 12288, false, false);
  exercise<true>(316, 10240, true, false);
  exercise<false>(330, 12288, true, false);
  for (bool packed : {false, true}) {
    for (std::size_t width : {1, 63, 65, 6145, 8193, 12289}) {
      exercise<true>(3, width, packed, false);
      exercise<false>(3, width, packed, false);
    }
    exercise<true>(67, 1025, packed, true);
    exercise<false>(67, 1025, packed, true);
  }
  // Below, at and above row-batching boundaries. Include incomplete row
  // groups and non-vector widths with all BF16 encodings in gate.
  for (std::size_t width : {1, 63, 64, 65, 127, 256, 513, 1023, 1024, 1025, 2048, 3071, 3072, 3073}) {
    exercise<false>(1031, width, true, true);
    exercise<true>(1031, width, true, true);
  }
  return 0;
}

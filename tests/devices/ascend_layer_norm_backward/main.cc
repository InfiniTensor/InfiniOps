#include <infini/ops/contracts/layer_norm_backward.h>
#include "../ascend_common/device_fixture.h"

#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using B = contracts::LayerNormBackward;
using Word = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
constexpr auto fp = DataType::kFloat32;
constexpr size_t rows = 1025, cols = 1024, count = rows * cols;
constexpr Word guard = 0x5a5a;

Word bits(float x) { return infini::rt::BFloat16::FromFloat(x).bits; }

void exercise(const sdk::Registry &registry, Device device, int mask, const Policy &policy) {
  Stream first, second;
  B::Attrs attrs{bool(mask & 1), bool(mask & 2), bool(mask & 4)};
  auto run = [&](rt::Stream stream, size_t offset, auto &&execute) {
    // Four-column sign patterns give exact zero sums of dy and dy*z.
    // The last row cancels one positive row, so the parameter sum is 1023.
    float saved = offset ? 0.5f : 1.f;
    float center = offset ? 0.25f : 0.f;
    std::vector<Word> x(count + 32, guard), dy(x), dx(x), expected(dx);
    std::vector<Word> w(cols + 32, guard), blank(w), dw(w), db(w);
    std::vector<float> m(rows + 32, -9), s(m);
    for (size_t i = 0; i < rows; ++i) {
      m[offset + i] = center;
      s[offset + i] = saved;
      for (size_t j = 0; j < cols; ++j) {
        const float a = j & 1 ? -1.f : 1.f;
        const float b = j & 2 ? -1.f : 1.f;
        const float g = (i == rows - 1 ? -b : b);
        const size_t k = offset + i * cols + j;
        x[k] = bits(a);
        dy[k] = bits(g);
        if (mask & 1) expected[k] = bits(g * saved);
        if (!i) {
          w[offset + j] = bits(1);
          if (mask & 2) dw[offset + j] = bits(1023 * b * (a - center) * saved);
          if (mask & 4) db[offset + j] = bits(1023 * b);
        }
      }
    }
    Buffer<Word> input(stream, x), grad(stream, dy), weight(stream, w);
    Buffer<Word> gx(stream, dx), gw(stream, blank), gb(stream, blank);
    Buffer<float> mean(stream, m), inv(stream, s);
    auto view = [&](auto &buf, Tensor::Shape shape, DataType type) {
      auto t = buf.view(device, shape, type);
      t.data() = static_cast<char *>(t.data()) + offset * (type == fp ? 4 : 2);
      return t;
    };
    B::Args a{view(grad, {1, rows, cols}, bf), view(input, {1, rows, cols}, bf),
              view(mean, {1, rows, 1}, fp), view(inv, {1, rows, 1}, fp),
              view(weight, {cols}, bf), {}, {}, {}};
    if (mask & 1) a.grad_input.emplace(view(gx, {1, rows, cols}, bf));
    if (mask & 2) a.grad_weight.emplace(view(gw, {cols}, bf));
    if (mask & 4) a.grad_bias.emplace(view(gb, {cols}, bf));
    Context c(device);
    c.stream = stream;
    execute(c, a);
    check(rt::StreamSynchronize(stream), "finish LayerNorm backward");
    input.compare(x);
    grad.compare(dy);
    weight.compare(w);
    mean.compare(m);
    inv.compare(s);
    gx.compare(expected);
    gw.compare(dw);
    gb.compare(db);
  };
  run(first.value, 0, [&](Context c, const B::Args &a) {
    auto plan = registry.prepare<B>(c, a, attrs, policy);
    if (!policy.provider_id.empty())
      require(plan.provider_id() == policy.provider_id, "unexpected LayerNorm provider");
    std::cout << plan.provider_id() << " mask=" << mask << " workspace="
              << plan.workspace_size_in_bytes() << std::endl;
    auto submit = [&](Context ctx, const B::Args &args) {
      ctx.workspace_size_in_bytes = plan.workspace_size_in_bytes();
      Buffer<unsigned char> scratch(static_cast<rt::Stream>(ctx.stream),
                                    std::vector<unsigned char>(ctx.workspace_size_in_bytes + 2));
      ctx.workspace = scratch.view(device, {1}, bf).data();
      if (mask == 7) {
        auto reject = [&](B::Args bad) {
          try { plan.run(ctx, bad); } catch (const std::invalid_argument &) { return; }
          throw std::runtime_error("illegal output rebind accepted");
        };
        auto alias = args;
        alias.grad_input->data() = static_cast<char *>(alias.input.data()) + 2;
        reject(alias);
        auto duplicate = args;
        duplicate.grad_bias->data() = duplicate.grad_weight->data();
        reject(duplicate);
        auto missing = args;
        missing.grad_weight.reset();
        reject(missing);
      }
      plan.run(ctx, args);
      check(rt::StreamSynchronize(static_cast<rt::Stream>(ctx.stream)), "drain before rebinding");
    };
    submit(c, a);
    run(second.value, 1, submit);
    submit(c, a);
  });
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2 || argc == 3, "pass visible device ordinal and optional provider ID");
  Policy policy{argc == 3 ? argv[2] : ""};
  auto device = select_device(std::stoi(argv[1]));
  for (int mask : {7, 1, 6, 2, 4, 3, 5, 0})
    exercise(sdk::global_registry(), device, mask, policy);
  std::cout << "PASS LayerNorm backward masks and ordered stream rebind\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}

#include "reference.h"

namespace {
using namespace softmax_test;

// Compare two bindings of one plan. Shift only the destination by one float
// to force the vendor implementation without changing either input.
void vision_rebind(const sdk::Registry &reg, Context ctx, size_t heads,
                   unsigned &launches, mcStream_t &last_stream) {
  constexpr size_t width = 4096, chunk = 64 * width;
  const size_t count = heads * width * width;
  Rows<float> rows(64, width, true);
  const uint32_t first = 0xffc01234, second = 0x7fc05678;
  for (size_t i = 0; i < 8; ++i) {
    auto *g = rows.grad.data() + (i + 8) * width;
    std::memcpy(g, &first, sizeof(first));
    std::memcpy(g + (4u << i), &second, sizeof(second));
  }
  void *raw = nullptr;
  const auto stride = count + 8;
  check(mcMalloc(&raw, 3 * stride * sizeof(float)));
  std::unique_ptr<void, decltype(&mcFree)> storage(raw, mcFree);
  auto *grad = static_cast<float *>(raw) + 4;
  auto *prob = grad + stride;
  auto *out = prob + stride;
  check(mcMemset(raw, 0xa5, 3 * stride * sizeof(float)));
  for (size_t i = 0; i < count; i += chunk) {
    check(mcMemcpy(grad + i, rows.grad.data(), chunk * sizeof(float), mcMemcpyHostToDevice));
    check(mcMemcpy(prob + i, rows.saved.data(), chunk * sizeof(float), mcMemcpyHostToDevice));
  }
  auto view = [&](float *p) { return Tensor(p, {1, heads, width, width}, DataType::kFloat32, ctx.device); };
  auto args = [&](float *p) { return Op::Args{view(grad), view(prob), view(p)}; };
  auto plan = reg.prepare<Op>(ctx, args(out), {-1});
  require(!plan.capture_safe() && !plan.workspace_size_in_bytes(), "vision plan policy");
  Stream other;
  auto initial = ctx.stream;
  std::vector<float> expected(chunk), actual(chunk);
  for (unsigned pass : {0, 1, 2}) {
    auto *result = out + (pass == 0);
    ctx.stream = pass == 1 ? other.value : initial;
    check(mcMemset(out - 4, 0xa5, stride * sizeof(float)));
    check(mcDeviceSynchronize());
    launches = 0;
    require(!plan.run_if_supported(ctx, args(prob + 1), {-1}), "vision overlap");
    require(!launches, "launched after overlap");
    plan.call(ctx, args(result));
    check(mcStreamQuery(static_cast<mcStream_t>(ctx.stream)));
    require(launches == unsigned(pass != 0) && (!launches || last_stream == ctx.stream),
            "vision dispatch after stream or pointer change");
    for (size_t i = 0; i < count; i += chunk) {
      auto read = [&](const float *p) {
        check(mcMemcpy(actual.data(), p + i, chunk * sizeof(float), mcMemcpyDeviceToHost));
      };
      read(grad);
      require(!memcmp(actual.data(), rows.grad.data(), chunk * sizeof(float)), "vision gradient input");
      read(prob);
      require(!memcmp(actual.data(), rows.saved.data(), chunk * sizeof(float)), "vision saved output");
      read(result);
      if (!i) {
        rows.verify(actual.data());
        if (!pass) expected = actual;
      }
      require(!memcmp(actual.data(), expected.data(), chunk * sizeof(float)), "vision backward bits");
    }
    for (auto p : {grad, prob, result}) {
      for (auto guard : {p - 1, p + count}) {
        uint32_t value = 0;
        check(mcMemcpy(&value, guard, sizeof(value), mcMemcpyDeviceToHost));
        require(value == 0xa5a5a5a5, "vision guard");
      }
    }
  }
  std::cout << "vision rebind heads=" << heads << " passed" << std::endl;
}
} // namespace

void check_vision(const infini::ops::sdk::Registry &reg, infini::ops::Context ctx,
                  unsigned &launches, mcStream_t &last_stream) {
  for (size_t heads : {8, 16}) vision_rebind(reg, ctx, heads, launches, last_stream);
}

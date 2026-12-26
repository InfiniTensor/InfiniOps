#include "reference.h"

namespace {
struct Observation {
  mcStream_t stream{};
  unsigned waits{};
  bool fail{};
};
Observation *active = nullptr;
} // namespace

// Complete the real work before reporting a simulated asynchronous error.
// Only direct calls in the local provider are wrapped, never mcDNN internals.
extern "C" mcError_t __real_mcStreamSynchronize(mcStream_t);
extern "C" mcError_t __wrap_mcStreamSynchronize(mcStream_t stream) {
  const auto result = __real_mcStreamSynchronize(stream);
  if (active && result == mcSuccess) {
    active->stream = stream;
    ++active->waits;
    if (active->fail) return mcErrorInvalidValue;
  }
  return result;
}

void check_completion(const infini::ops::sdk::Registry &reg, infini::ops::Context ctx) {
  using namespace softmax_test;
  constexpr size_t width = 4096, count = 16 * width;
  Stream other;
  const auto first = ctx.stream;
  ctx.acquire_workspace = [](size_t) -> WorkspaceLease {
    throw std::logic_error("unexpected backward workspace request");
  };
  Rows<float> sample(16, width, true);
  for (bool rows : {false, true}) {
    const auto name = std::string(rows ? "metax.maca.softmax_backward.rows:"
                                      : "metax.mcdnn.softmax_backward:") + Op::hash;
    const Policy policy = rows ? Policy{name} : Policy{};
    ctx.stream = first;
    const auto view = [&](void *p) {
      return Tensor(p, {1, 16, 1, width}, DataType::kFloat32, ctx.device);
    };
    const auto args = [&](Buffer &g, Buffer &y, Buffer &x, size_t offset) {
      const auto bind = [&](Buffer &b) {
        return view(static_cast<float *>(b.storage.get()) + offset);
      };
      return Op::Args{bind(g), bind(y), bind(x)};
    };
    const std::vector<float> blank(count + 2, -17.f);
    Buffer g(blank), y(blank), x(blank);
    auto plan = reg.prepare<Op>(ctx, args(g, y, x, 0), {3}, policy);
    require(plan.provider_id() == name && !plan.capture_safe() &&
            !plan.workspace_size_in_bytes(), "backward plan policy");
    for (size_t pass : {0, 1, 2}) {
      const size_t offset = pass == 1;
      ctx.stream = pass == 1 ? other.value : first;
      auto grad = blank, saved = blank;
      std::copy(sample.grad.begin(), sample.grad.end(), grad.begin() + offset);
      std::copy(sample.saved.begin(), sample.saved.end(), saved.begin() + offset);
      Buffer dy(grad), prob(saved), dx(blank);
      check(mcDeviceSynchronize());
      auto bound = args(dy, prob, dx, offset);
      for (auto *input : {&dy, &prob}) {
        auto *ptr = static_cast<float *>(input->storage.get());
        for (auto delta : {0, 1})
          require(!plan.run_if_supported(ctx, {bound.grad_output, bound.output, view(ptr + delta)}, {3}),
                  "accepted output alias");
      }
      auto *unaligned = static_cast<char *>(dx.storage.get()) + 1;
      require(!plan.run_if_supported(ctx, {bound.grad_output, bound.output, view(unaligned)}, {3}),
              "accepted byte offset");
      require(dx.matches(blank), "rejected call wrote output");

      Observation record{};
      record.fail = pass == 0;
      bool threw = false;
      active = &record;
      try {
        plan.call(ctx, bound);
      } catch (const std::runtime_error &) {
        threw = true;
      }
      active = nullptr;
      require(record.waits == 1 && record.stream == ctx.stream, "wrong completion stream");
      require(threw == record.fail, "completion error or recovery");
      check(mcStreamQuery(record.stream));
      require(dy.matches(grad) && prob.matches(saved), "backward changed input");
      const auto result = dx.read();
      require(result.back() == blank.back() && result[offset ? 0 : count] == blank.front(),
              "backward guard overwritten");
      sample.verify(result.data() + offset);
    }
    require(g.matches(blank) && y.matches(blank) && x.matches(blank), "stale binding");
    std::cout << "completion and stream rebind passed " << name << std::endl;
  }
}

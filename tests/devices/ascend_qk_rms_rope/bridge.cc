#include <infini/ops/contracts/qk_rms_rope.h>
#include <infini/ops/contracts/qk_rms_rope_backward.h>
#include <optional>
#include <string>
#include <stdexcept>

namespace {
using namespace infini::ops;
using F = contracts::QkRmsRope;
using B = contracts::QkRmsRopeBackward;
struct Plans {
  functional::QkRmsRopePlan f;
  functional::QkRmsRopeBackwardPlan b;
};
} // namespace

// The caller owns the stream, workspace and all tensor storage.
// op = 0 prepares, 1 and 2 run the two stages, 3 only checks eligibility.
extern "C" const char *qkr(void **handle, void **p, const size_t *shape, void *stream, float eps,
                           int mode, int rotary, int pinned, int op, size_t *bytes) {
  try {
    infini::rt::set_runtime_device_type(Device::Type::kAscend);
    Device dev(Device::Type::kAscend, 0);
    Context ctx(dev);
    ctx.stream = stream;
    ctx.workspace = p[16];
    ctx.workspace_size_in_bytes = *bytes;
    const auto t = shape[0], hq = shape[1], hk = shape[2], d = shape[3], r = shape[4];
    constexpr auto bf = DataType::kBFloat16;
    auto heads = [&](int i, size_t h, size_t pitch) {
      return Tensor(p[i], {t, h, d}, bf, dev, {std::ptrdiff_t(h * pitch), std::ptrdiff_t(pitch), 1});
    };
    auto weight = [&](int i) { return Tensor(p[i], {d}, bf, dev); };
    F::Args a{heads(0, hq, shape[5]), heads(1, hk, shape[6]), weight(2), weight(3),
              Tensor(p[4], {t, r}, bf, dev), Tensor(p[5], {t, r}, bf, dev),
              heads(6, hq, d), heads(7, hk, d), Tensor(p[8], {t, hq}, DataType::kFloat32, dev),
              Tensor(p[9], {t, hk}, DataType::kFloat32, dev)};
    B::Args b{heads(10, hq, d), heads(11, hk, d), a.q, a.k, a.wq, a.wk, a.cos, a.sin,
              a.rq, a.rk, heads(12, hq, d), heads(13, hk, d), std::nullopt, std::nullopt};
    if (p[14]) b.dwq.emplace(weight(14));
    if (p[15]) b.dwk.emplace(weight(15));
    F::Attrs v{eps, mode, rotary};
    B::Attrs u{eps, mode, rotary};
    if (op == 0 || op == 3) {
      Policy pf{}, pb{};
      if (pinned) {
        pf.provider_id = "ascend.ascendc.qk_rms_rope";
        pb.provider_id = "ascend.ascendc.qk_rms_rope_backward";
      }
      if (op == 3) {
        const auto f = functional::can_prepare_qk_rms_rope(ctx, a, v, pf);
        const auto g = functional::can_prepare_qk_rms_rope_backward(ctx, b, u, pb);
        return f && g ? nullptr : "unsupported";
      }
      auto f = functional::prepare_qk_rms_rope_args(ctx, a, v, pf);
      auto g = functional::prepare_qk_rms_rope_backward_args(ctx, b, u, pb);
      if (f.provider_id() != (pinned ? pf.provider_id : std::string("aten.") + F::key) ||
          g.provider_id() != (pinned ? pb.provider_id : std::string("aten.") + B::key) ||
          f.workspace_size_in_bytes()) throw std::runtime_error("unexpected plan identity or scratch");
      *bytes = g.workspace_size_in_bytes();
      *handle = new Plans{std::move(f), std::move(g)};
    } else if (op == 1) {
      static_cast<Plans *>(*handle)->f.run(ctx, a, v);
    } else {
      static_cast<Plans *>(*handle)->b.run(ctx, b, u);
    }
    return nullptr;
  } catch (const std::exception &e) {
    static thread_local std::string message;
    message = e.what();
    return message.c_str();
  }
}

extern "C" void release_qkr(void *handle) { delete static_cast<Plans *>(handle); }

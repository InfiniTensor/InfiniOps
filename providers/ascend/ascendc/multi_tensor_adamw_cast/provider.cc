#include <infini/ops/contracts/multi_tensor_adamw_cast.h>

#include "../../common/lazy_ascendc.h"
#include "../../common/stream_binding.h"
#include "device/batch.h"
#include "aclrtlaunch_infini_adamw_cast.h"
#include "adamw_cast_pin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <thread>

namespace {
using namespace infini::ops;
using Adam = contracts::MultiTensorAdamwCast;
using Binding = ascend::cann91::Binding;
using Launch = decltype(&aclrtlaunch_infini_adamw_cast);
static_assert(sizeof(AdamBatch) < 3072);

Support supports(const Context &ctx, const Adam::Args &a, const Adam::Attrs &v) {
  // Keep the extreme-coefficient cases requiring wide intermediate recovery
  // out of this FP32 provider, before submitting any in-place work.
  auto tiny = [](double x) { return x != 0. && x < 0x1p-126; };
  if (float(v.beta1) >= 1 || float(v.beta2) >= 1 || tiny(v.beta1) || tiny(v.beta2) ||
      tiny(v.lr) || tiny(v.eps) || !std::isfinite(float(v.lr) / float(1. - v.beta1)))
    return Support::No("Ascend AdamW requires representable FP32 coefficients and rate");
  for (std::size_t i = 0; i < a.grad.size(); ++i) {
    if (a.grad[i].numel() > INT32_MAX)
      return Support::No("Ascend AdamW shard exceeds signed 32-bit range");
    for (const auto *t : {&a.grad[i], &a.master[i], &a.m[i], &a.v[i], &a.step[i], &a.param[i]})
      if (t->device() != ctx.device || reinterpret_cast<uintptr_t>(t->data()) % t->element_size())
        return Support::No("Ascend AdamW requires naturally aligned local buffers");
  }
  // The stream ID alone does not establish current-context ownership.
  uint32_t ignored = 0;
  aclmdlRICaptureStatus status{};
  aclmdlRI graph = nullptr;
  if (!Binding::current(ctx).owner ||
      aclrtGetStreamOverflowSwitch(ctx.stream, &ignored) != ACL_SUCCESS ||
      aclmdlRICaptureGetInfo(ctx.stream, &status, &graph) != ACL_SUCCESS ||
      status != ACL_MODEL_RI_CAPTURE_STATUS_NONE)
    return Support::No("Ascend AdamW requires a current non-capturing 910B2C stream");
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Adam> {
public:
  Plan(const Context &ctx, const Adam::Attrs &v)
      : binding_(Binding::require(ctx)),
        launch_(ascend::cann91::resolve<Launch>("libinfiniops_ascend_adamw_cast.so",
            INFINIOPS_ADAMW_CAST_SHA256, "aclrtlaunch_infini_adamw_cast", binding_.stream)) {
    const double negative_lr = -v.lr;
    std::memcpy(&coefficients_.negative_lr, &negative_lr, sizeof(double));
    std::memcpy(&coefficients_.exact_beta1, &v.beta1, sizeof(double));
    std::memcpy(&coefficients_.exact_beta2, &v.beta2, sizeof(double));
    // Match scalar AdamW's double bias corrections rounded at the ACLNN
    // scalar boundary. Device counters select the entry independently.
    for (size_t i = 0; i < std::size(coefficients_.rates); ++i) {
      coefficients_.rates[i] = float(-v.lr / (1. - std::pow(v.beta1, i + 1)));
      coefficients_.scales[i] = float(std::sqrt(1. - std::pow(v.beta2, i + 1)));
    }
  }

  Support binding_support(const Context &ctx) const override {
    const auto current = Binding::current(ctx);
    if (failed_ || std::this_thread::get_id() != worker_ || current.owner != binding_.owner ||
        current.stream != binding_.stream || current.stream_id != binding_.stream_id)
      return Support::No("Ascend AdamW requires its original worker, stream and healthy plan");
    return Support::Yes();
  }

  void execute(const Context &, const Adam::Args &a, const Adam::Attrs &v) override {
    failed_ = true;
    AdamBatch b = coefficients_;
    b.beta1 = float(v.beta1);
    b.beta2 = float(v.beta2);
    b.alpha = float(1. - v.beta1);
    b.gamma = float(1. - v.beta2);
    b.eps = float(v.eps);
    b.decay = float(1. - v.lr * v.wd);
    for (size_t i = 0; i < a.grad.size();) {
      uint32_t tiles = 0, longest = 0;
      b.count = 0;
      for (; i < a.grad.size() && b.count < std::size(b.length); ++i) {
        const auto j = b.count++;
        b.grad[j] = reinterpret_cast<uintptr_t>(a.grad[i].data());
        b.master[j] = reinterpret_cast<uintptr_t>(a.master[i].data());
        b.m[j] = reinterpret_cast<uintptr_t>(a.m[i].data());
        b.v[j] = reinterpret_cast<uintptr_t>(a.v[i].data());
        b.step[j] = reinterpret_cast<uintptr_t>(a.step[i].data());
        b.param[j] = reinterpret_cast<uintptr_t>(a.param[i].data());
        b.length[j] = a.grad[i].numel();
        longest = std::max(longest, b.length[j]);
        tiles += (b.length[j] + kAdamTile - 1) / kAdamTile;
      }
      // For short shards, let the counter owner also update all its
      // tiles. Otherwise order counter writes before readers on stream.
      b.one_block_per_shard = longest <= 4 * kAdamTile;
      if (!b.one_block_per_shard) {
        b.advance_only = 1;
        submit(b, b.count);
      }
      b.advance_only = 0;
      submit(b, b.one_block_per_shard ? b.count : std::min(tiles, 40u));
    }
    failed_ = false;
  }

private:
  void submit(AdamBatch &batch, uint32_t blocks) {
    const auto rc = launch_(blocks, binding_.stream, &batch);
    if (rc != ACL_SUCCESS)
      throw std::runtime_error("Ascend AdamW launch failed: " + std::to_string(rc));
  }

  const std::thread::id worker_ = std::this_thread::get_id();
  const Binding binding_;
  Launch launch_;
  AdamBatch coefficients_{};
  bool failed_ = false;
};

struct ascend_ascendc_multi_tensor_adamw_cast final {
  static void publish(sdk::Registry &registry);
};

void ascend_ascendc_multi_tensor_adamw_cast::publish(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kAscend;
  const auto id = std::string("ascend.ascendc.multi_tensor_adamw_cast:") + Adam::hash;
  registry.add<Adam>({id, Adam::hash, supports,
      [](const Context &ctx, const Adam::Args &, const Adam::Attrs &v) {
        return std::make_unique<Plan>(ctx, v);
      }, device});
  registry.set_default<Adam>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_ascendc_multi_tensor_adamw_cast)

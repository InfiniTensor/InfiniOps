#include "kernel.h"
#include <infini/ops/contracts/scaled_masked_softmax.h>
#include <infini/ops/contracts/scaled_masked_softmax_backward.h>
#include <infini/ops/source_provider.h>
#include <climits>
#include <type_traits>

namespace {
using namespace infini::ops;
using Forward = contracts::ScaledMaskedSoftmax;
using Backward = contracts::ScaledMaskedSoftmaxBackward;
constexpr auto device = Device::Type::kCambricon;

bool dense(const Tensor &x, const Context &ctx) {
  return x.device() == ctx.device && x.IsContiguous() &&
         reinterpret_cast<std::uintptr_t>(x.data()) % x.element_size() == 0;
}

template<class Op>
struct Rows final : sdk::Implementation<Op>, sdk::source::BindingLimited {
  using Args = typename Op::Args;
  using Attrs = typename Op::Attrs;

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    // Contract validation covers shapes, disjoint writes, types and finite scale.
    if (!dense(a.p32, ctx) || a.p32.size(3) > cambricon::masked::capacity ||
        a.p32.numel() > INT_MAX / sizeof(float))
      return Support::No("requires dense FP32 rows of width <= 1024 with int32 byte offsets");
    if constexpr (std::is_same_v<Op, Forward>) {
      if (!dense(a.score, ctx) || !dense(a.mask, ctx) || !dense(a.prob, ctx))
        return Support::No("requires dense aligned score, mask and probability");
    } else if (!dense(a.dprob, ctx) || !dense(a.dscore, ctx)) {
      return Support::No("requires dense aligned gradients");
    }
    unsigned long long id;
    int active = -1, isa = 0, cores = 0, clusters = 0;
    if (ctx.device.type() != device || !ctx.stream ||
        cnrtGetDevice(&active) != cnrtSuccess || active != int(ctx.device.index()) ||
        cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, active) != cnrtSuccess || isa != 592 ||
        cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, active) != cnrtSuccess || cores != 4 ||
        cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, active) != cnrtSuccess || clusters < 8 ||
        cnrtQueueGetId(static_cast<cnrtQueue_t>(ctx.stream), &id) != cnrtSuccess)
      return Support::No("requires MTP592 with eight 4-core clusters and an explicit queue");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    const auto &p = a.p32;
    cambricon::masked::Layout l{int(p.size(1)), int(p.size(2)), int(p.size(3)), 1, 1,
                                int(p.size(0) * p.size(1)), v.scale};
    if constexpr (std::is_same_v<Op, Forward>) {
      l.groups = int(a.mask.size(1));
      l.mask_batches = int(a.mask.size(0));
      cambricon::masked::forward(queue, l, a.score.data(), a.mask.data(),
          const_cast<void *>(a.prob.data()), static_cast<float *>(const_cast<void *>(p.data())));
    } else {
      cambricon::masked::backward(queue, l, a.dprob.data(), static_cast<const float *>(p.data()),
                                  const_cast<void *>(a.dscore.data()));
    }
  }
};

struct cambricon_bang_scaled_masked_softmax {
  static void publish(sdk::Registry &);
};

void cambricon_bang_scaled_masked_softmax::publish(sdk::Registry &r) {
  // Explicit IDs only. Online races could otherwise alternate with a
  // provider that rounds the scale itself to BF16.
  auto f = sdk::source::make_provider<Rows<Forward>>("cambricon.bang.scaled_masked_softmax");
  auto b = sdk::source::make_provider<Rows<Backward>>("cambricon.bang.scaled_masked_softmax_backward");
  f.device = b.device = device;
  r.add_variant<Forward>(std::move(f));
  r.add_variant<Backward>(std::move(b));
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_scaled_masked_softmax)
